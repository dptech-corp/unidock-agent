#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include <catch2/catch_amalgamated.hpp>
#include "cuda/common.cuh"
#include "cpu/host_topo.h"
#include "format/dms_reader.h"
#include "metric_probe.h"

void pose_step_gpu(FlexPose& pose, const FlexTopo& topo, const FlexPoseGradient& step, Real alpha);

namespace {

using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;

struct Geometry {
    FlexTopo topo{};
    FlexPose pose{};
};

struct Chain : Geometry {
    std::vector<int> types, axes, indices, mobile, ranges;
    std::vector<Real> xyz, angles;
    Real limits[2] = {-3,3};

    explicit Chain(int k, int count = 0) {
        const int n = count ? count : k+8;
        topo.natom = n;
        topo.ntorsion = k;
        // Nested, asymmetric mobile sets. The first few rotors move most of the chain.
        for (int i=0; i<n; ++i){
            xyz.push_back(Real(2.7*std::sin(0.7*i) + 0.13*i));
            xyz.push_back(Real(1.4*std::cos(0.4*i) + 0.23*i));
            xyz.push_back(Real(2.1*std::sin(1.5*i)));
        }
        for (int j=0; j<k; ++j){
            axes.insert(axes.end(), {j, j+1});
            indices.push_back(int(mobile.size()));
            for (int i=j+2; i<n; ++i) mobile.push_back(i);
            indices.push_back(int(mobile.size())-1);
        }
        types.assign(n, VN_TYPE_C_H);
        ranges.resize(2*k);
        angles.resize(k);
        topo.vn_types = types.data();
        topo.axis_atoms = axes.data();
        topo.rotated_inds = indices.data();
        topo.rotated_atoms = mobile.data();
        topo.range_inds = ranges.data();
        topo.range_list = limits;
        pose.coords = xyz.data();
        pose.dihedrals = angles.data();
        center();
    }

    void center() {
        for (int c=0; c<3; ++c){
            double sum = 0;
            for (int i=0; i<topo.natom; ++i) sum += xyz[3*i+c];
            pose.center[c] = Real(sum/topo.natom);
        }
    }
};

// Rows are DOFs, columns are Cartesian components. Explicitly form the dense
// Jacobian rather than using the kernel's moment formulas.
Matrix jacobian(const Geometry& f){
    const int k = f.topo.ntorsion;
    Matrix j(6+k, Vec(3*f.topo.natom));
    auto velocity = [&](int row, int atom, const Vec& axis, const Real* pivot){
        for (int i=0; i<3; ++i){
            int a = (i+1)%3, b = (i+2)%3;
            j[row][3*atom+i] = axis[a]*(double(f.pose.coords[3*atom+b])-pivot[b])
                             - axis[b]*(double(f.pose.coords[3*atom+a])-pivot[a]);
        }
    };
    for (int i=0; i<f.topo.natom; ++i){
        for (int c=0; c<3; ++c){
            j[c][3*i+c] = 1;
            Vec axis(3);
            axis[c] = 1;
            velocity(c+3, i, axis, f.pose.center);
        }
    }
    for (int t=0; t<k; ++t){
        const Real* a = &f.pose.coords[3*f.topo.axis_atoms[2*t]];
        const Real* b = &f.pose.coords[3*f.topo.axis_atoms[2*t+1]];
        Vec axis(3);
        for (int c=0; c<3; ++c) axis[c] = double(b[c])-a[c];
        const double norm = std::hypot(axis[0],axis[1],axis[2]);
        if (norm <= std::numeric_limits<Real>::epsilon()) axis = {1,0,0};
        else for (double& v : axis) v /= norm;
        for (int i=f.topo.rotated_inds[2*t]; i<=f.topo.rotated_inds[2*t+1]; ++i)
            velocity(6+t, f.topo.rotated_atoms[i], axis, b);
    }
    return j;
}

double dot(const Vec& x, const Vec& y){
    return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
}

// Dense FP64 Cholesky and solve against each unit vector.
Matrix inverse(Matrix m){
    const int d = int(m.size());
    Matrix inv(d,Vec(d));
    for (int i=0; i<d; ++i){
        for (int j=0; j<=i; ++j){
            double v = m[i][j];
            for (int k=0; k<j; ++k) v -= m[i][k]*m[j][k];
            if (i == j) REQUIRE(v > 0);
            m[i][j] = i == j ? std::sqrt(v) : v/m[j][j];
        }
    }
    for (int j=0; j<d; ++j){
        inv[j][j] = 1;
        for (int i=0; i<d; ++i){
            for (int k=0; k<i; ++k) inv[i][j] -= m[i][k]*inv[k][j];
            inv[i][j] /= m[i][i];
        }
        for (int i=d-1; i>=0; --i){
            for (int k=i+1; k<d; ++k) inv[i][j] -= m[k][i]*inv[k][j];
            inv[i][j] /= m[i][i];
        }
    }
    return inv;
}

Matrix reference(const Geometry& f, int mode, double lambda){
    const auto j = jacobian(f);
    const int d = int(j.size());
    Matrix m(d, Vec(d));
    for (int a=0; a<d; ++a){
        for (int b=a; b<d; ++b){
            const double gram = dot(j[a],j[b])/f.topo.natom;
            if (a == b) m[a][b] = std::max(1., gram);
            else if (b<6 || (a<3 && (mode==2 || mode==4)) || (a>=3 && a<6 && mode>=3))
                m[a][b] = m[b][a] = lambda*gram;
        }
    }
    // Off-diagonal torsion entries in the implied metric are Cᵀ B⁻¹ C.
    // Invert the resulting full matrix independently of the CUDA block inverse.
    Matrix b(6,Vec(6));
    for (int i=0; i<6; ++i) std::copy_n(m[i].begin(),6,b[i].begin());
    const auto bi = inverse(b);
    for (int i=6; i<d; ++i){
        for (int k=i+1; k<d; ++k){
            for (int a=0; a<6; ++a)
                for (int c=0; c<6; ++c)
                    m[i][k] += m[i][a]*bi[a][c]*m[c][k];
            m[k][i] = m[i][k];
        }
    }
    const auto h = inverse(m);
    double residual = 0;
    for (int a=0; a<d; ++a){
        double row = 0;
        for (int b0=0; b0<d; ++b0) row += std::abs(dot(m[a], h[b0]) - (a==b0));
        residual = std::max(residual,row);
    }
    REQUIRE(residual < 1e-10);
    return h;
}

void compare(const std::vector<Real>& actual, const Vec& expected){
    REQUIRE(actual.size() == expected.size());
    double worst = 0;
    size_t index = 0;
    for (size_t i=0; i<actual.size(); ++i){
        const double scaled = std::abs(actual[i]-expected[i])/(1e-5 + 1e-4*std::abs(expected[i]));
        if (!(scaled <= worst)){
            worst = scaled;
            index = i;
            if (!std::isfinite(scaled)) break;
        }
    }
    CAPTURE(index, actual[index], expected[index]);
    REQUIRE(worst <= 1);
}

Vec packed(const Matrix& h){
    Vec result;
    for (size_t j=0; j<h.size(); ++j)
        for (size_t i=0; i<=j; ++i) result.push_back(h[i][j]);
    return result;
}

void check_step(const Geometry& f, int mode, int flags, Real lambda){
    auto h = reference(f, mode, lambda);
    const int d = int(h.size());
    Vec g(d), y(d), p(d), s(d), hy(d), g_next(d), p_next(d);
    const Real alpha = 0.25;
    for (int i=0; i<d; ++i) g[i] = Real(std::cos(0.7*i)+0.4*std::sin(1.2*i));
    for (int i=0; i<d; ++i){
        p[i] = -dot(h[i],g);
        s[i] = alpha*p[i];
        y[i] = Real(s[i]*(1.2+0.18*(i%5)));
        g_next[i] = g[i]+y[i];
    }
    REQUIRE(dot(g,p) < 0);
    const auto probe = probe_metric_gpu(f.pose, f.topo, mode, lambda, flags,
                                        {g.begin(),g.end()}, {y.begin(),y.end()}, alpha);
    REQUIRE(probe.valid_lanes == TILE_SIZE);
    compare(probe.initial, packed(h));
    compare(probe.direction, p);

    for (int i=0; i<d; ++i) hy[i] = dot(h[i],y);
    const double sy = dot(s,y), gamma = sy/dot(hy,y);
    for (auto& row : h) for (double& value : row) value *= gamma;
    compare(probe.scaled, packed(h));

    // Inverse BFGS in product form, independent of the kernel's rank-two formula.
    Matrix left = h, updated = h;
    for (int i=0; i<d; ++i)
        for (int j=0; j<d; ++j)
            left[i][j] -= s[i]*dot(y,h[j])/sy;
    for (int i=0; i<d; ++i){
        for (int j=0; j<d; ++j)
            updated[i][j] = left[i][j] + (s[i]-dot(left[i],y))*s[j]/sy;
        p_next[i] = -dot(updated[i], g_next);
    }
    compare(probe.updated, packed(updated));
    compare(probe.next_direction, p_next);
    Vec secant(d);
    int idx = 0;
    for (int j=0; j<d; ++j){
        for (int i=0; i<=j; ++i){
            const Real value = probe.updated[idx++];
            secant[i] += value*y[j];
            if (i != j) secant[j] += value*y[i];
        }
    }
    compare({secant.begin(), secant.end()}, s);
}

} // namespace

TEST_CASE("Coupled BFGS matches a dense FP64 solve and secant update", "[dof_metric]"){
    const int mode = GENERATE(1,2,3,4);
    const int k = GENERATE(0,1,13,31,32,33,36);
    Chain f(k);
    for (int flags : {0, BFGS_STATE_V_SHARED, BFGS_STATE_H_SHARED,
                      BFGS_STATE_V_SHARED | BFGS_STATE_H_SHARED}){
        CAPTURE(mode,k,flags);
        check_step(f,mode,flags,0.5f);
        if (mode == 4) check_step(f,mode,flags,0.95f);
    }
}

TEST_CASE("Coupled BFGS covers degenerate geometry and rejected pairs", "[dof_metric]"){
    const int mode = GENERATE(1,2,3,4);
    check_step(Chain(0,1),mode,0,0.5f);
    Chain f(2);
    std::copy_n(f.xyz.begin(), 3, f.xyz.begin()+3);
    f.center();
    check_step(f,mode,0,0.25f);
    check_step(f,mode,0,0.75f);
    std::vector<Real> g(8,1);
    for (Real scale : {0.f,1.f}){
        const auto p = probe_metric_gpu(f.pose,f.topo,mode,0.5f,0,g,std::vector<Real>(8,scale),0.5f);
        REQUIRE(p.valid_lanes == TILE_SIZE);
        REQUIRE(p.initial == p.scaled);
        REQUIRE(p.initial == p.updated);
    }
    // Positive curvature but a tiny yᵀHy must leave the initial scaling alone.
    const Real small = std::sqrt(std::numeric_limits<Real>::epsilon())/32;
    const auto tiny = probe_metric_gpu(f.pose,f.topo,mode,0.5f,0,g,std::vector<Real>(8,-small),0.5f);
    REQUIRE(tiny.valid_lanes == TILE_SIZE);
    REQUIRE(tiny.initial == tiny.scaled);
    f.xyz[0] = std::numeric_limits<Real>::quiet_NaN();
    const auto bad = probe_metric_gpu(f.pose,f.topo,mode,0.5f,0,g,g,0.5f);
    REQUIRE(bad.valid_lanes == 0);
}

TEST_CASE("Cartesian Jacobian follows CUDA incremental pose steps", "[dof_metric]"){
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    DockParam params;
    params.box.x_lo = params.box.y_lo = params.box.z_lo = -40;
    params.box.x_hi = params.box.y_hi = params.box.z_hi = 40;
    init_constants(params,atp);
    Chain f(13);
    const auto j = jacobian(f);
    const int d = int(j.size());
    for (int col=0; col<=d; ++col){
        CAPTURE(col);
        Vec analytic(f.xyz.size());
        FlexPoseGradient step{};
        std::vector<Real> torsions(f.topo.ntorsion);
        step.dihedrals_g = torsions.data();
        for (int i=0; i<d; ++i){
            const Real coeff = col == d ? Real(0.15*std::cos(i*0.92)) : Real(i==col);
            grad_index_write(&step,i,coeff);
            for (size_t c=0; c<analytic.size(); ++c) analytic[c] += coeff*j[i][c];
        }
        auto trial = [&](Real h){
            auto xyz = f.xyz, angles = f.angles;
            FlexPose pose = f.pose;
            pose.coords = xyz.data();
            pose.dihedrals = angles.data();
            pose_step_gpu(pose, f.topo, step, h);
            return xyz;
        };
        const Real h = 0.005f;
        const auto plus = trial(h), minus = trial(-h);
        double error = 0;
        for (size_t i=0; i<analytic.size(); ++i){
            const double diff = std::abs((plus[i]-minus[i])/(2*h)-analytic[i]);
            REQUIRE(std::isfinite(diff));
            error = std::max(error,diff);
        }
        REQUIRE(error < 1e-3);
    }
}

TEST_CASE("Coupled BFGS uses the current DMS pose and mobile sets", "[dof_metric]"){
    const std::string path = std::string(TEST_DATA_DIR) + "ff_minimize/tyk2/ligand_ejm42_enriched.dms";
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    UDFlexMol ligand;
    FFMinData ff;
    read_ligand_dms_full(path,ligand,ff,atp,false);
    HostFlexTopo host;
    build_host_flex_topo(ligand,host);
    Geometry f;
    f.topo = host.topo;
    REQUIRE(f.topo.ntorsion > 0);
    f.pose.coords = ligand.coords.data();
    f.pose.dihedrals = ligand.dihedrals.data();
    std::copy_n(ligand.center,3,f.pose.center);
    DockParam params;
    params.box.x_lo = params.box.y_lo = params.box.z_lo = -500;
    params.box.x_hi = params.box.y_hi = params.box.z_hi = 500;
    init_constants(params,atp);
    FlexPoseGradient step{};
    std::vector<Real> twist(f.topo.ntorsion,0.07f);
    step.dihedrals_g = twist.data();
    step.orientation_g[1] = -0.28f;
    step.center_g[0] = 0.15f;
    pose_step_gpu(f.pose,f.topo,step,1);
    for (int mode=1; mode<=4; ++mode){
        CAPTURE(mode);
        check_step(f,mode,BFGS_STATE_H_SHARED | BFGS_STATE_V_SHARED,0.5f);
    }
}
