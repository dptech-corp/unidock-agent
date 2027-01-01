//
// PositionBiasTerm (ext/bias/bias_term.h) against the code it replaced: the two row potentials against verbatim
// copies of the former Vina::eval_ef_pos / eval_ef_zalign, and accumulate_as against the former per-atom loop of
// cpu/score_cpu.cpp "4. Compute position-bias", evaluated inline here. Equality is exact (same expressions, same
// order), not approximate.
//

#include <catch2/catch_amalgamated.hpp>
#include <cmath>
#include <vector>

#include "ext/bias/bias_term.h"
#include "score/vina.h"
#include "constants/constants.h"

namespace {

// ---- the former Vina members, copied unchanged from score/vina.h at reorg step 4 (9fdc0a5) ----
Real old_eval_ef_pos(Real* r_, Real V_set, Real r2, Real* out_f){
    Real rr = r_[0] * r_[0] + r_[1] * r_[1] + r_[2] * r_[2];
    Real e_bias = V_set * std::exp(- rr / r2);

    out_f[0] += e_bias * 2 * r_[0] / r2;
    out_f[1] += e_bias * 2 * r_[1] / r2;
    out_f[2] += e_bias * 2 * r_[2] / r2;

    return e_bias;
}

Real old_eval_ef_zalign(Real* r_, Real a_qt, int vn_type, Real* out_f){
    const Real s_a = 3.;
    const Real c_a = 1.;
    Real k_a = (vn_type == VN_TYPE_H ? Real(0.1) : Real(30.));

    Real r = cal_norm(r_);

    Real e_item = std::exp(s_a * (c_a - r));
    Real e_bias = a_qt * k_a / (1 + e_item);
    Real f = - e_bias * e_item / (1 + e_item) * s_a;

    out_f[0] += f * r_[0] / r;
    out_f[1] += f * r_[1] / r;
    out_f[2] += f * r_[2] / r;

    return e_bias;
}

// ---- the former loop of cpu/score_cpu.cpp, with the old member functions ----
void old_bias_loop(BiasType bias_type, Real bias_k, const int* inds_bias, const Real* params_bias, int natom,
                   const Real* pose_coords, const int* flex_types, Real& energy, Real* aux_f){
    if (bias_type != BT_NO) {
        for (int i = 0; i < natom; i++) {
            int i1 = inds_bias[i * 2];
            int i2 = inds_bias[i * 2 + 1];
            if (i1 >= i2) continue;

            Real f_bias[3] = {0., 0., 0.};
            const Real ax = pose_coords[i * 3];
            const Real ay = pose_coords[i * 3 + 1];
            const Real az = pose_coords[i * 3 + 2];

            for (int j = i1; j < i2; j += 5) {
                Real r_[3] = {
                    params_bias[j]     - ax,
                    params_bias[j + 1] - ay,
                    params_bias[j + 2] - az
                };

                if (bias_type == BT_POS) {
                    energy += old_eval_ef_pos(r_, params_bias[j + 3] * bias_k, params_bias[j + 4], f_bias);
                } else if (bias_type == BT_ALIGN) {
                    energy += old_eval_ef_zalign(r_, params_bias[j + 3] * bias_k, flex_types[i], f_bias);
                }
            }

            aux_f[i * 3]     += f_bias[0];
            aux_f[i * 3 + 1] += f_bias[1];
            aux_f[i * 3 + 2] += f_bias[2];
        }
    }
}

// Flatten rows the way DockTask::alloc_device does (task_cpu.cpp / task.cu)
void flatten(const std::vector<Bias>& rows, int natom, std::vector<int>& inds, std::vector<Real>& params){
    inds.assign(natom * 2, 0);
    params.clear();
    int last_i = -1;
    for (const auto& b : rows){
        if (b.i != last_i) inds[b.i * 2] = (int)params.size();
        for (int k = 0; k < 5; k++) params.push_back(static_cast<Real>(b.param[k]));
        inds[b.i * 2 + 1] = (int)params.size();
        last_i = b.i;
    }
}

Bias row(int i, float x, float y, float z, float v_set, float w){
    Bias b;
    b.i = i;
    b.param[0] = x; b.param[1] = y; b.param[2] = z; b.param[3] = v_set; b.param[4] = w;
    return b;
}

} // namespace


TEST_CASE("PositionBiasTerm::eval_pos / eval_zalign are the former Vina potentials, bit for bit", "[ext][bias_term]"){
    const Real vectors[][3] = {{0.3, -0.7, 1.1}, {-1.0, 0.0, 0.0}, {0.05, 0.02, -0.01}, {2.5, 1.5, -3.0}, {0.0, 0.0, 1.0}};
    const Real depths[] = {Real(1.0), Real(0.3), Real(2.5 * 0.05)};
    for (const auto& v : vectors){
        for (Real a : depths){
            for (Real w : {Real(2.0), Real(0.5)}){
                Real r_new[3] = {v[0], v[1], v[2]}, r_old[3] = {v[0], v[1], v[2]};
                Real f_new[3] = {0.1, -0.2, 0.3}, f_old[3] = {0.1, -0.2, 0.3};   // accumulation onto a prior force
                const Real e_new = PositionBiasTerm::eval_pos(r_new, a, w, f_new);
                const Real e_old = old_eval_ef_pos(r_old, a, w, f_old);
                REQUIRE(e_new == e_old);
                for (int d = 0; d < 3; d++) REQUIRE(f_new[d] == f_old[d]);
            }
            for (int vn_type : {VN_TYPE_C_H, VN_TYPE_N_A, VN_TYPE_H}){
                Real r_new[3] = {v[0], v[1], v[2]}, r_old[3] = {v[0], v[1], v[2]};
                Real f_new[3] = {0.1, -0.2, 0.3}, f_old[3] = {0.1, -0.2, 0.3};
                const Real e_new = PositionBiasTerm::eval_zalign(r_new, a, vn_type, f_new);
                const Real e_old = old_eval_ef_zalign(r_old, a, vn_type, f_old);
                REQUIRE(e_new == e_old);
                for (int d = 0; d < 3; d++) REQUIRE(f_new[d] == f_old[d]);
            }
        }
    }
}


TEST_CASE("TermSet::accumulate (the CPU path): one atom, one row, both types, equals the former loop", "[ext][bias_term]"){
    const std::vector<Real> coords = {1.0, -0.5, 2.0};
    const std::vector<int> types = {VN_TYPE_C_H};
    const std::vector<Bias> rows = {row(0, 1.6f, 0.3f, 1.1f, 0.8f, 2.0f)};
    std::vector<int> inds; std::vector<Real> params;
    flatten(rows, 1, inds, params);

    for (BiasType bt : {BT_POS, BT_ALIGN}){
        for (Real k : {Real(0.05), Real(0.3)}){
            TermSet terms;                                                 // as DockTask::alloc_device fills it
            terms.bias.inds = inds.data(); terms.bias.params = params.data();
            terms.settings.bias_type = bt; terms.settings.bias_k = k;

            Real e_new = Real(-3.25), e_old = Real(-3.25);                 // the pair energy already accumulated
            std::vector<Real> f_new = {0.5, 0.25, -1.0}, f_old = {0.5, 0.25, -1.0};
            terms.accumulate(1, coords.data(), types.data(), e_new, f_new.data());
            old_bias_loop(bt, k, inds.data(), params.data(), 1, coords.data(), types.data(), e_old, f_old.data());

            INFO("type " << bt << " k " << k);
            REQUIRE(e_new == e_old);
            REQUIRE(e_new != Real(-3.25));                                 // the row contributed
            for (int d = 0; d < 3; d++) REQUIRE(f_new[d] == f_old[d]);

            // the energy is the row potential, the force its derivative, as evaluated inline
            Real r_[3] = {params[0] - coords[0], params[1] - coords[1], params[2] - coords[2]};
            Real f_row[3] = {0., 0., 0.};
            const Real e_row = bt == BT_POS ? old_eval_ef_pos(r_, params[3] * k, params[4], f_row)
                                             : old_eval_ef_zalign(r_, params[3] * k, types[0], f_row);
            REQUIRE(e_new == Real(-3.25) + e_row);
            REQUIRE(f_new[0] == Real(0.5) + f_row[0]);
            REQUIRE(f_new[1] == Real(0.25) + f_row[1]);
            REQUIRE(f_new[2] == Real(-1.0) + f_row[2]);
        }
    }
}


TEST_CASE("PositionBiasTerm::accumulate_as: several atoms, gaps, many rows, lanes; equals the former loop", "[ext][bias_term]"){
    // 5 atoms: two rows on atom 0, none on 1, one on 2 (hydrogen), three on 4, none on 3
    const std::vector<Real> coords = {0, 0, 0,  3.2, 0.4, 0,  0.3, 3.1, 0.5,  -2.0, 1.0, 1.5,  1.0, -2.5, 3.0};
    const std::vector<int> types = {VN_TYPE_C_H, VN_TYPE_C_H, VN_TYPE_H, VN_TYPE_N_A, VN_TYPE_O_A};
    const std::vector<Bias> rows = {
        row(0, 0.6f, 0.8f, 0.0f, 1.0f, 2.0f), row(0, 0.0f, 0.948f, -1.264f, 2.5f, 2.0f),
        row(2, 1.3f, 2.6f, 1.4f, 4.0f, 2.0f),
        row(4, 1.7f, -2.9f, 3.9f, 3.0f, 2.0f), row(4, 0.5f, -2.0f, 3.6f, 1.5f, 1.0f), row(4, 1.0f, -3.5f, 2.0f, 0.7f, 2.0f),
    };
    std::vector<int> inds; std::vector<Real> params;
    flatten(rows, 5, inds, params);
    REQUIRE(inds[1 * 2] == 0); REQUIRE(inds[1 * 2 + 1] == 0);   // gap atoms
    REQUIRE(inds[3 * 2] == 0); REQUIRE(inds[3 * 2 + 1] == 0);

    for (BiasType bt : {BT_POS, BT_ALIGN}){
        const Real k = Real(0.3);
        TermSet terms;
        terms.bias.inds = inds.data(); terms.bias.params = params.data();
        terms.settings.bias_type = bt; terms.settings.bias_k = k;
        const PositionBiasTerm& term = terms.bias;

        // serial (the CPU path: TermSet::accumulate under the set's own settings)
        Real e_new = Real(2.0), e_old = Real(2.0);
        std::vector<Real> f_new(15, Real(0.125)), f_old(15, Real(0.125));
        terms.accumulate(5, coords.data(), types.data(), e_new, f_new.data());
        old_bias_loop(bt, k, inds.data(), params.data(), 5, coords.data(), types.data(), e_old, f_old.data());
        INFO("type " << bt);
        REQUIRE(e_new == e_old);
        for (int d = 0; d < 15; d++) REQUIRE(f_new[d] == f_old[d]);
        for (int a : {1, 3}) for (int d = 0; d < 3; d++) REQUIRE(f_new[a * 3 + d] == Real(0.125));   // untouched

        // strided (the kernel's lane / stride form): each lane's energy is its own atoms' rows, in atom order,
        // so the per-lane sums are the serial sum's partial sums; the forces are the same values
        for (int stride : {2, 3}){
            std::vector<Real> f_lanes(15, Real(0.125));
            Real e_lanes_total_check = Real(2.0);
            for (int lane = 0; lane < stride; lane++){
                Real e_lane = 0;
                term.accumulate_as(bt, k, lane, stride, 5, coords.data(), types.data(), e_lane, f_lanes.data());
                // the lane's rows, re-added serially onto the running total in the lane's atom order
                for (int i = lane; i < 5; i += stride){
                    for (int j = inds[i * 2]; j < inds[i * 2 + 1]; j += 5){
                        Real r_[3] = {params[j] - coords[i * 3], params[j + 1] - coords[i * 3 + 1], params[j + 2] - coords[i * 3 + 2]};
                        Real f_dummy[3] = {0., 0., 0.};
                        e_lanes_total_check += bt == BT_POS ? old_eval_ef_pos(r_, params[j + 3] * k, params[j + 4], f_dummy)
                                                            : old_eval_ef_zalign(r_, params[j + 3] * k, types[i], f_dummy);
                    }
                }
            }
            for (int d = 0; d < 15; d++) REQUIRE(f_lanes[d] == f_old[d]);
            REQUIRE(e_lanes_total_check == Catch::Approx(e_old).epsilon(1e-6));
        }
    }
}


TEST_CASE("TermSet: the dispatch both kernels call; every term off adds nothing even with rows present", "[ext][bias_term][terms]"){
    PositionBiasTerm fresh;
    REQUIRE(fresh.inds == nullptr);
    REQUIRE(fresh.params == nullptr);
    TermSettings defaults;
    REQUIRE(defaults.bias_type == BT_NO);

    const std::vector<Real> coords = {1.0, -0.5, 2.0};
    const std::vector<int> types = {VN_TYPE_C_H};
    std::vector<int> inds; std::vector<Real> params;
    flatten({row(0, 1.6f, 0.3f, 1.1f, 0.8f, 2.0f)}, 1, inds, params);
    TermSet terms;
    terms.bias.inds = inds.data(); terms.bias.params = params.data();

    // every term off (the default settings): inactive, and nothing added although rows are present
    REQUIRE_FALSE(terms.active());
    Real e = Real(1.5);
    std::vector<Real> f = {0.1, 0.2, 0.3};
    terms.accumulate(1, coords.data(), types.data(), e, f.data());
    REQUIRE(e == Real(1.5));
    REQUIRE(f[0] == Real(0.1)); REQUIRE(f[1] == Real(0.2)); REQUIRE(f[2] == Real(0.3));

    // settings on: active, and the set's accumulate_as (the kernel form) is the term's own accumulate_as with the
    // same settings; accumulate (the CPU form) reads the set's own copy of the settings
    for (int bt : {BT_POS, BT_ALIGN}){
        TermSettings s; s.bias_type = bt; s.bias_k = Real(0.3);
        REQUIRE(terms.active_as(s));
        Real e_set = Real(1.5), e_term = Real(1.5);
        std::vector<Real> f_set = {0.1, 0.2, 0.3}, f_term = {0.1, 0.2, 0.3};
        terms.accumulate_as(s, 0, 1, 1, coords.data(), types.data(), e_set, f_set.data());
        terms.bias.accumulate_as(bt, Real(0.3), 0, 1, 1, coords.data(), types.data(), e_term, f_term.data());
        REQUIRE(e_set == e_term);
        REQUIRE(e_set != Real(1.5));
        for (int d = 0; d < 3; d++) REQUIRE(f_set[d] == f_term[d]);

        terms.settings = s;
        REQUIRE(terms.active());
        Real e_own = Real(1.5);
        std::vector<Real> f_own = {0.1, 0.2, 0.3};
        terms.accumulate(1, coords.data(), types.data(), e_own, f_own.data());
        REQUIRE(e_own == e_set);
        for (int d = 0; d < 3; d++) REQUIRE(f_own[d] == f_set[d]);
    }

    // settings on but no rows for this ligand (inds nullptr): inactive, so the kernel skips the call and its sync
    TermSet no_rows;
    no_rows.settings.bias_type = BT_ALIGN;
    REQUIRE_FALSE(no_rows.active());

    // term_settings_of: the DockParam fields the parser sets
    DockParam dp;
    dp.bias_type = BT_POS; dp.bias_k = Real(0.07);
    const TermSettings from_dp = term_settings_of(dp);
    REQUIRE(from_dp.bias_type == BT_POS);
    REQUIRE(from_dp.bias_k == Real(0.07));
    REQUIRE(term_settings_of(DockParam{}).bias_type == BT_NO);

    // FlexParamVina carries the set, every term off by default
    FlexParamVina fp{};
    REQUIRE(fp.terms.settings.bias_type == BT_NO);
    REQUIRE(fp.terms.bias.inds == nullptr);
    REQUIRE_FALSE(fp.terms.active());
}

TEST_CASE("One fixed donor selects a single reward with symmetric tie gradients", "[bias_term][receptor_hbond]"){
    using Catch::Matchers::WithinAbs;
    DockParam dp;
    dp.bias_type = BT_RECEPTOR_HBOND;
    dp.hbond_dh[3] = 1;
    dp.bias_k = Real(0.05);
    UDFlexMol m;
    m.natom = 2;
    m.vina_types = {VN_TYPE_O_A, VN_TYPE_O_A};
    m.hbond_acceptors = {0,1};
    HostTermSet host(m, term_settings_of(dp));
    Real x[6] = {3,0,0, 3,0,0};
    REQUIRE_THAT(host.energy(x), WithinAbs(-6, 1e-6));
    for (Real g : host.scratch_f) REQUIRE(g == 0);
    x[0] = 0; x[3] = 1;
    REQUIRE(host.energy(x) == 0);
    for (Real g : host.scratch_f) REQUIRE(g == 0);

    x[0] = x[3] = Real(2.45);  // both radial ramps are at their midpoints
    REQUIRE_THAT(host.energy(x), WithinAbs(-1.5, 1e-5));
    REQUIRE_THAT(host.scratch_f[0], WithinAbs(-9, 2e-5));
    REQUIRE_THAT(host.scratch_f[3], WithinAbs(-9, 2e-5));
    x[3] = 6;
    REQUIRE_THAT(host.energy(x), WithinAbs(-1.5, 1e-5));
    REQUIRE_THAT(host.scratch_f[0], WithinAbs(-18, 4e-5));
    REQUIRE(host.scratch_f[3] == 0);

    x[0] = Real(2.1); x[1] = Real(1.48); x[2] = Real(0.34);
    const Real e = host.energy(x);
    const auto gradient = host.scratch_f;
    REQUIRE(e < 0);
    std::reverse(m.hbond_acceptors.begin(),m.hbond_acceptors.end());
    REQUIRE(host.energy(x) == e);
    REQUIRE(host.scratch_f == gradient);
    // Rotate 90 degrees about z, then translate all three points.
    for (Real* pair : {dp.hbond_dh, x}) {
        for (int i : {0,3}) {
            const Real old = pair[i];
            pair[i] = 7 - pair[i+1];
            pair[i+1] = old - 2;
            pair[i+2] += 4;
        }
    }
    host.terms.settings = term_settings_of(dp);
    REQUIRE_THAT(host.energy(x), WithinAbs(e, 2e-5));
    REQUIRE_THAT(host.scratch_f[0], WithinAbs(-gradient[1], 3e-5));
    REQUIRE_THAT(host.scratch_f[1], WithinAbs(gradient[0], 3e-5));
    REQUIRE_THAT(host.scratch_f[2], WithinAbs(gradient[2], 3e-5));
    dp.bias_stages.refinement_bias_k = Real(0.015);
    host.terms.settings = refinement_term_settings(dp);
    REQUIRE_THAT(host.energy(x), WithinAbs(0.3*e, 2e-5));
    dp.bias_stages.refinement = false;
    host.terms.settings = refinement_term_settings(dp);
    REQUIRE(host.energy(x) == 0);
}

TEST_CASE("Multiple receptor H compete and reverse Cartesian gradients include the moving axis",
          "[bias_term][receptor_hbond]"){
    using Catch::Matchers::WithinAbs;
    DockParam dp;
    dp.bias_type = BT_RECEPTOR_HBOND;
    dp.bias_k = Real(0.05);
    dp.hbond_nh = 2;
    dp.hbond_dh[3] = 1;
    dp.hbond_dh[7] = 1;
    UDFlexMol m;
    m.natom = 2;
    m.vina_types = {VN_TYPE_O_A, VN_TYPE_O_A};
    m.hbond_acceptors = {1,0};
    HostTermSet forward(m, term_settings_of(dp));
    Real a[6] = {2.45,0,0, 0,2.45,0};
    REQUIRE_THAT(forward.energy(a), WithinAbs(-1.5, 2e-5));
    REQUIRE_THAT(forward.scratch_f[0], WithinAbs(-9, 5e-5));
    REQUIRE_THAT(forward.scratch_f[4], WithinAbs(-9, 5e-5));
    a[4] = 3;
    REQUIRE_THAT(forward.energy(a), WithinAbs(-6, 1e-6));
    std::swap_ranges(dp.hbond_dh+3,dp.hbond_dh+6,dp.hbond_dh+6);
    forward.terms.settings = term_settings_of(dp);
    std::reverse(m.hbond_acceptors.begin(),m.hbond_acceptors.end());
    REQUIRE_THAT(forward.energy(a), WithinAbs(-6, 1e-6));

    dp.hbond_nh = 0;
    dp.hbond_dh[0] = 2.98; dp.hbond_dh[1] = 1.34; dp.hbond_dh[2] = 0.3;
    m.hbond_acceptors.clear();
    for (bool cone : {false,true}) {
        CAPTURE(cone);
        m.hbond_donor_pairs = {0,cone ? -2 : 1};
        Real x[6] = {0,0,0, cone ? Real(-1.35) : Real(1),Real(0.2),Real(0.1)};
        HostTermSet rev(m,term_settings_of(dp));
        const Real e = rev.energy(x);
        REQUIRE(e < 0);
        REQUIRE(e > -6);
        const auto grad = rev.scratch_f;
        for (int j=0; j<6; ++j) {
            const Real x0=x[j], h=Real(0.001);
            x[j]=x0+h;
            const Real plus=rev.energy(x);
            x[j]=x0-h;
            const Real minus=rev.energy(x);
            x[j]=x0;
            CHECK_THAT(grad[j],WithinAbs((plus-minus)/(2*h),0.006));
        }
    }
}

TEST_CASE("Multiple receptor sites aggregate per-site optima and honor stages",
          "[bias_term][receptor_hbond]") {
    using Catch::Matchers::WithinAbs;
    DockParam dp;
    dp.bias_type = BT_RECEPTOR_HBOND;
    dp.bias_k = Real(.05);
    dp.bias_stages.refinement_bias_k = Real(.015);
    UDFlexMol m;
    m.natom=3;
    m.vina_types={VN_TYPE_O_DA,VN_TYPE_H,VN_TYPE_O_A};
    m.hbond_acceptors={0,2};
    m.hbond_donor_pairs={0,1};
    ReceptorHBondSite forward, reverse;
    forward.nh=2; forward.dh[3]=1; forward.dh[7]=1;
    reverse.dh[0]=3; reverse.dh[1]=3;
    dp.hbond_sites={{"D",""},{"","A"}};
    dp.hbond_resolved={forward,reverse};
    Real coords[]={3,0,0, 3,1,0, 0,3,0};
    for (bool maximum : {false,true}) {
        dp.hbond_max=maximum;
        HostTermSet host(m,term_settings_of(dp));
        REQUIRE_THAT(host.energy(coords),WithinAbs(maximum ? -6 : -12,1e-5));
        host.terms.settings=refinement_term_settings(dp);
        REQUIRE_THAT(host.energy(coords),WithinAbs(maximum ? -1.8 : -3.6,1e-5));
        host.terms.settings=term_settings_of(dp,false);
        REQUIRE(host.energy(coords)==0);
    }
    dp.hbond_max=false;
    m.hbond_acceptors.clear();
    REQUIRE(HostTermSet(m,term_settings_of(dp)).energy(coords)==-6);
    m.hbond_donor_pairs.clear();
    REQUIRE(HostTermSet(m,term_settings_of(dp)).energy(coords)==0);
    m.hbond_acceptors={0,2};
    dp.hbond_sites.resize(MAX_HBOND_SITES);
    dp.hbond_resolved.assign(MAX_HBOND_SITES,forward);
    for (int i=0; i<MAX_HBOND_SITES; ++i)
        dp.hbond_resolved[i].dh[2]=dp.hbond_resolved[i].dh[5]=Real(.01)*i;
    REQUIRE(HostTermSet(m,term_settings_of(dp)).energy(coords)==-6*MAX_HBOND_SITES);
    dp.hbond_max=true;
    REQUIRE(HostTermSet(m,term_settings_of(dp)).energy(coords)==-6);
    dp.hbond_sites.emplace_back("other","");
    dp.hbond_resolved.push_back(forward);
    REQUIRE_THROWS(term_settings_of(dp));
}

TEST_CASE("Cation-pi Cartesian gradients, both faces, best ring, ties and degeneracy",
          "[bias_term][receptor_cation_pi]") {
    using Catch::Matchers::WithinAbs;
    for (int n : {5,6}) {
        UDFlexMol m;
        m.natom=2*n;
        m.vina_types.assign(m.natom,VN_TYPE_C_H);
        std::vector<Real> xyz;
        for (int r=0;r<2;++r) {
            RingBiasRow row;
            row.n=n;
            for (int i=0;i<n;++i) {
                row.atoms[i]=r*n+i;
                const double a=6.283185307179586*i/n;
                xyz.push_back(Real(cos(a)+r*8));
                xyz.push_back(Real(sin(a)));
                xyz.push_back(0);
            }
            m.cation_rings.push_back(row);
        }
        DockParam dp;
        dp.bias_type=BT_RECEPTOR_CATION_PI;
        dp.bias_k=Real(.05);
        dp.bias_stages.refinement_bias_k=Real(.015);
        dp.cation_sites={"X:12:ARG","X:24:LYS"};
        CationSite a{{0,0,Real(4.3)}}, b{{8,0,Real(-4.3)}};
        dp.cation_resolved={a,b};
        HostTermSet host(m,term_settings_of(dp));
        REQUIRE_THAT(host.energy(xyz.data()), WithinAbs(-12,2e-5));
        host.terms.settings=refinement_term_settings(dp);
        REQUIRE_THAT(host.energy(xyz.data()), WithinAbs(-3.6,2e-5));
        host.terms.settings=term_settings_of(dp,false);
        REQUIRE(host.energy(xyz.data())==0);
        dp.cation_max=true;
        host.terms.settings=term_settings_of(dp);
        REQUIRE_THAT(host.energy(xyz.data()), WithinAbs(-6,2e-5));
        dp.cation_resolved[0]=CationSite{{Real(.8),Real(-.7),Real(3.7)}};
        dp.cation_resolved[1]=CationSite{{Real(7.6),Real(.4),Real(-4.9)}};
        xyz[2]=Real(0.12);
        double worst=0;
        for (bool maximum : {false,true}) {
            dp.cation_max=maximum;
            host.terms.settings=term_settings_of(dp);
            const Real e=host.energy(xyz.data());
            const auto forces=host.scratch_f;
            for (size_t j=0;j<xyz.size();++j) {
                const Real x=xyz[j],h=Real(.002);
                xyz[j]=x+h; const Real plus=host.energy(xyz.data());
                xyz[j]=x-h; const Real minus=host.energy(xyz.data());
                xyz[j]=x;
                worst=std::max(worst,std::abs(double((plus-minus)/(2*h)-forces[j])));
            }
            auto& rows=m.cation_rings;
            std::reverse(rows.begin(),rows.end());
            for (auto& row : rows) std::reverse(row.atoms,row.atoms+n);
            REQUIRE_THAT(host.energy(xyz.data()),WithinAbs(e,2e-5));
        }
        printf("[cation_pi] ring size %d Cartesian max FD error %.8g\n",n,worst);
        CHECK(worst<0.004);
        std::fill(xyz.begin(),xyz.end(),0);
        REQUIRE(host.energy(xyz.data())==0);
        for (auto f : host.scratch_f) REQUIRE(f==0);
        m.cation_rings.clear();
        REQUIRE(HostTermSet(m,term_settings_of(dp)).energy(xyz.data())==0);
    }
}

TEST_CASE("Aromatic stacking weight, symmetry, contact competition and Cartesian derivatives",
          "[bias_term][receptor_pi_pi]") {
    using Catch::Matchers::WithinAbs;
    for (int n : {5,6}) {
        UDFlexMol m;
        m.natom=n;
        m.vina_types.assign(n,VN_TYPE_C_H);
        RingBiasRow row{};
        row.n=n;
        std::vector<Real> xyz;
        for (int i=0;i<n;++i) {
            row.atoms[i]=i;
            const double a=6.283185307179586*i/n;
            xyz.insert(xyz.end(),{Real(cos(a)),Real(sin(a)),Real(0)});
        }
        m.cation_rings={row};
        DockParam dp;
        dp.bias_type=BT_RECEPTOR_PI_PI;
        dp.bias_k=Real(.025);
        dp.aromatic_sites={{"A:10:PHE",PI_AUTO}};
        AromaticSite site;
        site.count=1;
        auto evaluate=[&](AromaticFrame r,PiGeometry mode=PI_AUTO) {
            site.frames[0]=r;
            site.geometry=mode;
            dp.aromatic_resolved={site};
            return HostTermSet(m,term_settings_of(dp)).energy(xyz.data());
        };
        const AromaticFrame peak{{1,0,Real(sqrt(3.95*3.95-1))},{0,0,-1}};
        const AromaticFrame t{{0,0,5},{1,0,0}};
        REQUIRE_THAT(evaluate(peak),WithinAbs(-3,2e-5));
        REQUIRE_THAT(evaluate(peak,PI_T_SHAPED),WithinAbs(0,2e-5));
        REQUIRE_THAT(evaluate(t),WithinAbs(-3,2e-5));
        REQUIRE_THAT(evaluate(t,PI_PARALLEL),WithinAbs(0,2e-5));
        REQUIRE_THAT(evaluate({{5,0,0},{1,0,0}}),WithinAbs(-3,2e-5));
        REQUIRE(evaluate({{0,0,0},{1,0,0}})==0);
        REQUIRE(evaluate({{4,0,0},{0,0,1}})>Real(-.001));
        site.count=2;
        site.frames[1]=t;
        REQUIRE_THAT(evaluate(peak),WithinAbs(-3,2e-5));
        dp.aromatic_sites.emplace_back("A:20:TRP",PI_AUTO);
        dp.aromatic_resolved.push_back(site);
        REQUIRE_THAT(HostTermSet(m,term_settings_of(dp)).energy(xyz.data()),WithinAbs(-6,2e-5));
        dp.aromatic_max=true;
        REQUIRE_THAT(HostTermSet(m,term_settings_of(dp)).energy(xyz.data()),WithinAbs(-3,2e-5));
        dp.aromatic_sites.resize(1);
        site.count=1;
        xyz[2]=Real(.09);
        double worst=0;
        for (AromaticFrame r : {
                AromaticFrame{{Real(.83),Real(.24),Real(3.56)},{Real(.28),0,Real(.96)}},
                AromaticFrame{{Real(.7),Real(.4),Real(4.6)},{Real(.96),0,Real(.28)}},
                AromaticFrame{{Real(4.5),Real(.4),Real(.7)},{Real(.96),0,Real(.28)}},
                AromaticFrame{{Real(.4),Real(.3),Real(2.76)},{0,0,1}}}) {
            for (auto mode : {PI_AUTO,PI_PARALLEL,PI_T_SHAPED}) {
                const Real expected=evaluate(r,mode);
                HostTermSet host(m,term_settings_of(dp));
                host.energy(xyz.data());
                const auto g=host.scratch_f;
                for (size_t j=0;j<xyz.size();++j) {
                    const Real old=xyz[j],h=Real(.002);
                    xyz[j]=old+h; const Real plus=host.energy(xyz.data());
                    xyz[j]=old-h; const Real minus=host.energy(xyz.data());
                    xyz[j]=old;
                    const double error=std::abs(double((plus-minus)/(2*h)-g[j]));
                    REQUIRE(std::isfinite(error));
                    worst=std::max(worst,error);
                }
                auto flipped=r;
                for (auto& v:flipped.n) v=-v;
                REQUIRE_THAT(evaluate(flipped,mode),WithinAbs(expected,2e-5));
                auto& ids=m.cation_rings[0].atoms;
                std::reverse(ids,ids+n);
                REQUIRE_THAT(evaluate(r,mode),WithinAbs(expected,2e-5));
            }
        }
        printf("[receptor_pi_pi] ring size %d max Cartesian FD error %.8g\n",n,worst);
        CHECK(worst<.002);
        std::fill(xyz.begin(),xyz.end(),0);
        HostTermSet collapsed(m,term_settings_of(dp));
        REQUIRE(collapsed.energy(xyz.data())==0);
        for (Real f : collapsed.scratch_f) REQUIRE(f==0);
    }
}
