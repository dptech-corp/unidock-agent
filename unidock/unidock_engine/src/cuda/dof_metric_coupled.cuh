#pragma once
// Included by bfgs.cuh after the packed matrix-vector and vector dot products.
#include <limits>
#ifndef UD2_MC_DOF_METRIC
#define UD2_MC_DOF_METRIC (UD2_MC_DOF_SCALE ? dof_metric::D3TR : dof_metric::A)
#endif
#ifndef UD2_MC_DOF_COUPLING
#define UD2_MC_DOF_COUPLING 0.95
#endif

namespace dof_metric {
enum Metric { A = 0, D1, D3T, D3R, D3TR };
constexpr Real coupling = Real(UD2_MC_DOF_COUPLING);
static_assert(coupling >= 0 && coupling < 1, "Coupling must be representable in [0,1)");
constexpr Real pivot_tol = 64 * std::numeric_limits<Real>::epsilon();

// Invert a symmetric rotation block by LDL^T. Check each pivot relative to
// its original diagonal. The caller supplies identical entries on all lanes.
struct RotationBlock {
    Real xx, xy, xz, yy, yz, zz;

    __device__ __forceinline__ bool invert(){
        if (!(xx >= 1 && yy >= 1 && zz >= 1 && isfinite(xx+yy+zz))) return false;
        const Real a = xy/xx, b = xz/xx;
        const Real d = yy - a*xy;
        if (!(d > pivot_tol*yy)) return false;
        const Real e = yz - b*xy, c = e/d;
        const Real f = zz - b*xz - c*e;
        if (!(f > pivot_tol*zz && isfinite(f))) return false;
        // L^-1 has lower triangle (-a, a*c-b, -c) and unit diagonal.
        const Real k = a*c-b;
        zz = 1/f;
        yz = -c*zz;
        xz = k*zz;
        yy = 1/d - c*yz;
        xy = -a/d + k*yz;
        xx = 1/xx + a*a/d + k*xz;
        return isfinite(xx+yy+zz);
    }
};

// H starts at identity. Use its cross entries for P = B^-1 C until the
// rigid block is complete. No per-trajectory workspace beyond packed H.
// On failure every lane returns false and the caller must reset all of H.
template<int Mode, class Tile>
__device__ __forceinline__ bool initialize_coupled(const Tile& tile, const FlexPose* x,
                                                    const FlexTopo& t, Real* h, Real lambda){
    static_assert(Mode >= D1 && Mode <= D3TR, "Expected a coupled metric");
    constexpr bool translate = Mode == D3T || Mode == D3TR;
    constexpr bool rotate = Mode == D3R || Mode == D3TR;
    const int lane = tile.thread_rank();
    if (t.natom <= 0 || !(lambda >= 0 && lambda < 1)) return false;
    const Real inv_n = Real(1)/t.natom;
    Real moments[6] = {};
    for (int i=lane; i<t.natom; i+=tile.num_threads()){
        const Real a = x->coords[3*i] - x->center[0];
        const Real b = x->coords[3*i+1] - x->center[1];
        const Real c = x->coords[3*i+2] - x->center[2];
        moments[0] += a*a; moments[1] += b*b; moments[2] += c*c;
        moments[3] += a*b; moments[4] += a*c; moments[5] += b*c;
    }
#pragma unroll
    for (int i=0; i<6; ++i)
        moments[i] = cg::reduce(cg_tile(tile),moments[i],cg::plus<Real>()) * inv_n;

    // Since the pivot is the all-atom centroid, B = diag(I, R).
    RotationBlock r{fmax(Real(1), moments[1]+moments[2]), -lambda*moments[3], -lambda*moments[4],
                    fmax(Real(1), moments[0]+moments[2]), -lambda*moments[5],
                    fmax(Real(1), moments[0]+moments[1])};
    if (!r.invert()) return false;
    if (lane == 0){
        h[tri_mat_index(3,3)] = r.xx; h[tri_mat_index(3,4)] = r.xy;
        h[tri_mat_index(3,5)] = r.xz; h[tri_mat_index(4,4)] = r.yy;
        h[tri_mat_index(4,5)] = r.yz; h[tri_mat_index(5,5)] = r.zz;
    }

    bool invalid = false;
    for (int j=lane; j<t.ntorsion; j+=tile.num_threads()){
        Real u[3], sum=0, v_sum[3]={}, torque[3]={};
        axis(x,t,j,u);
        const Real* pivot = x->coords + 3*t.axis_atoms[2*j+1];
        for (int k=t.rotated_inds[2*j]; k<=t.rotated_inds[2*j+1]; ++k){
            const Real* pos = x->coords + 3*t.rotated_atoms[k];
            Real v[3];
            velocity(u,pos,pivot,v);
            sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
            if constexpr (translate){
                for (int i=0; i<3; ++i) v_sum[i] += v[i];
            }
            if constexpr (rotate){
                // G_r,phi = mean((pos - center) x v).
                Real cross[3];
                velocity(v,pos,x->center,cross);
                for (int i=0; i<3; ++i) torque[i] -= cross[i];
            }
        }
        const int col = dof_g+j;
        const int base = tri_mat_index(0,col);
        const Real diag = fmax(Real(1), sum*inv_n);
        Real s = diag;
        if constexpr (translate){
            for (int i=0; i<3; ++i){
                const Real p = (lambda*inv_n)*v_sum[i];
                h[base+i] = p;
                s -= p*p;
            }
        }
        if constexpr (rotate){
            const Real a = (lambda*inv_n)*torque[0], b = (lambda*inv_n)*torque[1], c = (lambda*inv_n)*torque[2];
            const Real px = r.xx*a + r.xy*b + r.xz*c;
            const Real py = r.xy*a + r.yy*b + r.yz*c;
            const Real pz = r.xz*a + r.yz*b + r.zz*c;
            h[base+3] = px; h[base+4] = py; h[base+5] = pz;
            s -= a*px + b*py + c*pz;
        }
        // Diagonalize the Schur complement, not the raw torsion block.
        const bool ok = isfinite(sum) && isfinite(s) && s > pivot_tol*diag;
        invalid |= !ok;
        h[base+col] = ok ? Real(1)/s : Real(1);
    }
    tile.sync();
    if (cg_tile(tile).any(invalid)) return false;
    if constexpr (Mode != D1){
        // Each lane owns one rigid entry. All reads of P must finish before
        // transforming it in place into -P S^-1.
        constexpr int first = translate ? 0 : 3;
        constexpr int width = Mode == D3TR ? 6 : 3;
        if (lane < width*(width+1)/2){
            int i = lane, j = 0;
            while (i>j){ i -= j+1; ++j; }
            i += first; j += first;
            Real val = h[tri_mat_index(i,j)];
            for (int k=0; k<t.ntorsion; ++k){
                const int col = dof_g+k, base = tri_mat_index(0,col);
                val += h[base+i]*h[base+j]*h[base+col];
            }
            h[tri_mat_index(i,j)] = val;
        }
        tile.sync();
        for (int k=lane; k<t.ntorsion; k+=tile.num_threads()){
            const int col = dof_g+k, base = tri_mat_index(0,col);
            const Real scale = -h[base+col];
            for (int i=first; i<first+width; ++i) h[base+i] *= scale;
        }
        tile.sync();
    }
    return true;
}

template<class Tile>
__device__ __forceinline__ void rescale_coupled(const Tile& tile, Real* h, const Real* y,
                                                int dim, Real sy, Real* minus_hy){
    if (!(sy >= EPSILON_cu && isfinite(sy))) return;
    minus_mat_vec_product_warp(tile,minus_hy,h,y,dim);
    const Real denom = -g_dot_product_warp(tile,y,minus_hy,dim);
    if (!(denom > EPSILON_cu && isfinite(denom))) return;
    const Real gamma = sy/denom;
    if (!(gamma > 0 && isfinite(gamma))) return;
    for (int i=tile.thread_rank(); i<dim*(dim+1)/2; i+=tile.num_threads())
        h[i] *= gamma;
    tile.sync();
}

} // namespace dof_metric
