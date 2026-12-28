//
// Unit tests for CPU Monte Carlo search (mc_single_pose_cpu)
// Tests: energy decrease, determinism, mc_steps=0, timeout
//

#include <catch2/catch_amalgamated.hpp>
#include "cpu/mc_cpu.h"
#include "search/center_sampling.h"
#include "cpu/common_cpu.h"
#include "cpu/score_cpu.h"
#include "cpu/spatial_grid.h"
#include "constants/constants.h"
#include "score/vina.h"
#include <climits>
#include <cmath>
#include <vector>
#include <chrono>

using Catch::Approx;

// ========== Helpers (same pattern as test_angular_hbond.cpp) ==========

static void init_test_atp() {
    init_default_atom_type_props(g_cpu_constants.atp);
    int n = sizeof(VN_VDW_RADII) / sizeof(VN_VDW_RADII[0]);
    for (int i = 0; i < n; i++) g_cpu_constants.vdw_radii[i] = VN_VDW_RADII[i];
    for (int i = n; i < MAX_VN_TYPES; i++) g_cpu_constants.vdw_radii[i] = Real(0);
}

static void set_large_box() {
    g_cpu_constants.BOX_X_LO = -50; g_cpu_constants.BOX_X_HI = 50;
    g_cpu_constants.BOX_Y_LO = -50; g_cpu_constants.BOX_Y_HI = 50;
    g_cpu_constants.BOX_Z_LO = -50; g_cpu_constants.BOX_Z_HI = 50;
}

static FixMol make_receptor_grid(std::vector<Real>& rec_coords,
                                  Real rx, Real ry, Real rz, int rec_type) {
    rec_coords = {rx, ry, rz};
    std::vector<int> rec_types_vec = {rec_type};

    free_spatial_grid(g_cpu_constants.receptor_grid);
    build_spatial_grid(g_cpu_constants.receptor_grid,
                       rec_coords.data(), rec_types_vec.data(),
                       1, g_cpu_constants.atp,
                       g_cpu_constants.vdw_radii);

    FixMol fix;
    fix.natom = 1;
    fix.coords = rec_coords.data();
    return fix;
}

struct MinimalFlexParam {
    FlexParamVina param;
    std::vector<int> atom_types_vec;
    std::vector<int> inds_bias_vec;

    void build(const std::vector<int>& vn_types, const Real* coords) {
        int natom = (int)vn_types.size();
        atom_types_vec = vn_types;
        inds_bias_vec.assign(natom * 2, 0);

        param.npair_intra = 0;
        param.pairs_intra = nullptr;
        param.r1_plus_r2_intra = nullptr;
        param.npair_inter = 0;
        param.pairs_inter = nullptr;
        param.r1_plus_r2_inter = nullptr;
        param.atom_types = atom_types_vec.data();
        param.terms.bias.inds = inds_bias_vec.data();
        param.terms.bias.params = nullptr;

        param.bonded_h_topo = {};
        build_bonded_h_topo(param.bonded_h_topo, coords, vn_types.data(), natom);
    }

    ~MinimalFlexParam() {
        free_bonded_h_topo(param.bonded_h_topo);
    }
};


// ========== Fixture builder for 2-atom rigid ligand ==========
// N_D at ligand_pos, bonded H at ligand_pos - (1,0,0)
// Receptor: O_A at rec_pos
struct MCTestFixture {
    // Ligand
    std::vector<Real> lig_coords;
    std::vector<int>  lig_vn_types;
    FlexPose          pose;
    FlexTopo          topo;
    MinimalFlexParam  flex_param;

    // Receptor
    std::vector<Real> rec_coords;
    std::vector<int>  rec_types;
    FixMol            fix_mol;
    FixParamVina      fix_param;

    void build(Real lig_x, Real lig_y, Real lig_z,
               Real rec_x, Real rec_y, Real rec_z) {
        init_test_atp();
        set_large_box();
        g_cpu_constants.USE_ANGULAR_HBOND = false;
        g_cpu_constants.USE_POST_BFGS_HBOND_CORR = false;
        g_cpu_constants.USE_TORSION_PENALTY = false;
        g_cpu_constants.FLAG_CONSTRAINT_DOCK = false;

        // 2-atom ligand: N_D + bonded H
        lig_coords = {lig_x, lig_y, lig_z,
                      lig_x - Real(1.0), lig_y, lig_z};
        lig_vn_types = {VN_TYPE_N_D, VN_TYPE_H};

        // Receptor: O_A
        fix_mol = make_receptor_grid(rec_coords, rec_x, rec_y, rec_z, VN_TYPE_O_A);
        rec_types = {VN_TYPE_O_A};
        fix_param.atom_types = rec_types.data();

        // FlexTopo: ntorsion=0
        topo.natom = 2;
        topo.ntorsion = 0;
        topo.vn_types = lig_vn_types.data();
        topo.axis_atoms = nullptr;
        topo.range_inds = nullptr;
        topo.range_list = nullptr;
        topo.rotated_inds = nullptr;
        topo.rotated_atoms = nullptr;

        // FlexParamVina
        flex_param.build(lig_vn_types, lig_coords.data());

        // FlexPose
        pose.coords = lig_coords.data();
        pose.dihedrals = nullptr;
        pose.center[0] = lig_x;
        pose.center[1] = lig_y;
        pose.center[2] = lig_z;
        pose.rot_vec[0] = pose.rot_vec[1] = pose.rot_vec[2] = 0;
        pose.energy = 999;
    }

    ~MCTestFixture() {
        free_spatial_grid(g_cpu_constants.receptor_grid);
    }
};


TEST_CASE("CPU random stream offsets wrap at 32 bits", "[mc][cpu][seed]") {
    // Compute the reference in 64 bits to exercise both addition and multiplication.
    for (int seed : {9996, INT_MAX, INT_MIN, -1}) {
        for (int slot : {0, 1, 2147483, 2147484, 4294967, 4294968, INT_MAX}) {
            CAPTURE(seed, slot);
            const auto expected = static_cast<std::uint32_t>(seed + std::int64_t(slot) * 1000);
            REQUIRE(cpu_stream_seed(seed, slot) == expected);
        }
    }
    ThreadLocalRandom threads(INT_MAX, 2);
    CPURandom expected(static_cast<std::uint32_t>(INT_MAX) + 1000000u);
    REQUIRE(threads.get(1).uniform() == expected.uniform());
}

TEST_CASE("mc_cpu samples a full orientation spiral for each ligand", "[mc][cpu]") {
    MCTestFixture f{};
    f.build(0, 0, 0, 0, 0, 0);
    constexpr int chains = 4;
    const int seed = GENERATE(123, INT_MAX);
    // Rigid, centered unit bonds in four different starting directions.
    Real inputs[][6] = {
        {0.5, 0, 0, -0.5, 0, 0}, {0, 0.5, 0, 0, -0.5, 0},
        {0, 0, 0.5, 0, 0, -0.5}, {-0.5, 0, 0, 0.5, 0, 0},
    };
    const std::vector<std::vector<int>> batches = {
        {0}, {0, 1, 2, 3}, {3, 2, 1, 0}, {0, 1}, {2, 3},
    };
    for (const auto& batch : batches) {
        const int nflex = static_cast<int>(batch.size());
        std::vector<FlexTopo> topologies(nflex, f.topo);
        std::vector<FlexParamVina> params(nflex, f.flex_param.param);
        std::vector<FlexPose> poses(nflex * chains, f.pose);
        std::vector<Real> coords(nflex * chains * 6);
        for (int slot = 0; slot < nflex * chains; ++slot) {
            poses[slot].coords = coords.data() + slot * 6;
            FlexPose input = f.pose;
            input.coords = inputs[batch[slot / chains]];
            duplicate_pose_cpu(&poses[slot], &input, dof_x, 2);
        }

        // Zero steps exposes initialization without mutation or minimization.
        mc_cpu(poses.data(), topologies.data(), f.fix_mol, params.data(), f.fix_param,
               0, 0, nflex, chains, seed, true);
        for (int slot = 0; slot < nflex * chains; ++slot) {
            const int ligand = batch[slot / chains], chain = slot % chains;
            CAPTURE(nflex, ligand, chain, slot);
            // Replay the single-ligand initializer using the slot's original seed.
            CPURandom rng(static_cast<std::uint32_t>(seed) + slot * 1000u);
            FlexPose input = f.pose, expected{};
            input.coords = inputs[ligand];
            Real reference[6];
            expected.coords = reference;
            randomize_pose_cpu(&expected, &input, f.topo, rng, chain, chains);
            for (int i = 0; i < 6; ++i) {
                REQUIRE_THAT(poses[slot].coords[i], Catch::Matchers::WithinAbs(reference[i], 1e-6));
            }
            if (ligand == 0) {
                // For a unit x bond, the rotated x component is 2r^2 - 1.
                const Real dx = poses[slot].coords[0] - poses[slot].coords[3];
                REQUIRE_THAT(dx, Catch::Matchers::WithinAbs(2 * (chain + 0.5) / chains - 1, 1e-5));
            }
        }
    }
}


// ===================== TEST 1: energy decreases =====================

TEST_CASE("mc_single_pose energy decreases after search", "[mc][cpu]") {
    MCTestFixture f;
    // Ligand at (5,0,0), receptor at (0,0,0) — suboptimal distance
    f.build(5.0, 0.0, 0.0,  0.0, 0.0, 0.0);

    // Compute initial energy
    std::vector<Real> aux_f(f.topo.natom * 3, 0);
    Real initial_energy = cal_e_f_cpu(&f.pose, f.topo, f.fix_mol,
                                       f.flex_param.param, f.fix_param,
                                       aux_f.data());

    // Run MC search
    CPURandom rng(42);
    MCThreadMemory mem;
    FlexPose out_pose;
    std::vector<Real> out_coords(f.topo.natom * 3);
    out_pose.coords = out_coords.data();
    out_pose.dihedrals = nullptr;
    // Copy initial pose to out_pose
    duplicate_pose_cpu(&out_pose, &f.pose, dof_x + f.topo.ntorsion, f.topo.natom);

    mc_single_pose_cpu(&out_pose, f.topo, f.fix_mol,
                       f.flex_param.param, f.fix_param,
                       rng, /*mc_steps=*/10, /*opt_steps=*/5,
                       /*randomize=*/false, /*pose_id=*/0, /*total_poses=*/1,
                       mem);

    REQUIRE(std::isfinite(out_pose.energy));
    REQUIRE(out_pose.energy < initial_energy);
}


TEST_CASE("Center sampling collapses only axes without interior", "[mc][cpu][initial_pose]") {
    const Real below = std::nextafter(Real(4), Real(3)), above = std::nextafter(Real(4), Real(5));
    for (Real width : {Real(3), below, Real(4), above, Real(5)}) {
        const Real half = width / 2;
        const auto axis = center_sampling::interval(-half, half, 2);
        const Real limit = std::max(Real(0), half - 2);
        REQUIRE(axis.lo == -limit);
        REQUIRE(axis.hi == limit);
        for (unsigned word : {0u, 1u, 999u, UINT_MAX}) {
            const Real x = center_sampling::draw(word, -half, half, 2, 1);
            REQUIRE(x >= -limit);
            REQUIRE(x <= limit);
            if (width > 4) REQUIRE(x == get_real_within_by_int(word, -limit, limit, 2));
        }
    }
}

TEST_CASE("CPU randomization preserves other axes and the generator offset", "[mc][cpu][initial_pose]") {
    auto& c = g_cpu_constants;
    const auto saved = c;
    c.atp.is_hydrogen[VN_TYPE_C_H] = false;
    c.FLAG_CONSTRAINT_DOCK = false;
    c.USE_INNER_BOX = false;
    c.BOX_X_LO = -1.5; c.BOX_X_HI = 1.5;
    c.BOX_Y_LO = -4; c.BOX_Y_HI = 4;
    c.BOX_Z_LO = -5; c.BOX_Z_HI = 5;
    Real coords[] = {-2, 0, 0, 2, 0, 0}, dst[6]{};
    int types[] = {VN_TYPE_C_H, VN_TYPE_C_H};
    FlexTopo topo{};
    topo.natom = 2;
    topo.vn_types = types;
    FlexPose input{}, output{};
    input.coords = coords;
    output.coords = dst;
    CPURandom rng(17), ref(17);
    randomize_pose_cpu(&output, &input, topo, rng, 0, 1);
    c.atp.is_hydrogen[VN_TYPE_C_H] = saved.atp.is_hydrogen[VN_TYPE_C_H];
    c.FLAG_CONSTRAINT_DOCK = saved.FLAG_CONSTRAINT_DOCK;
    c.USE_INNER_BOX = saved.USE_INNER_BOX;
    c.BOX_X_LO = saved.BOX_X_LO; c.BOX_X_HI = saved.BOX_X_HI;
    c.BOX_Y_LO = saved.BOX_Y_LO; c.BOX_Y_HI = saved.BOX_Y_HI;
    c.BOX_Z_LO = saved.BOX_Z_LO; c.BOX_Z_HI = saved.BOX_Z_HI;
    (void)ref.uniform();
    REQUIRE(output.center[0] == 0);
    REQUIRE(output.center[1] == ref.rand_real_within(-2, 2));
    REQUIRE(output.center[2] == ref.rand_real_within(-3, 3));
    REQUIRE(rng.uniform() == ref.uniform());
}

TEST_CASE("Inner targets leave clearance at the box faces", "[mc][cpu][initial_pose]") {
    using center_sampling::inner_target;
    REQUIRE(inner_target(-5, -5, 5) > -5);
    REQUIRE(inner_target(5, -5, 5) < 5);
    REQUIRE(inner_target(2, -5, 5) == 2);
    const Real narrow = std::nextafter(Real(1), Real(2));
    REQUIRE(inner_target(1, 1, narrow) >= 1);
    REQUIRE(inner_target(narrow, 1, narrow) <= narrow);
}

TEST_CASE("CPU inner-box starts place the heavy centroid and preserve the pivot", "[mc][cpu][initial_pose]") {
    const int rotors = GENERATE(0, 1);
    const bool constrained = GENERATE(false, true);
    CAPTURE(rotors, constrained);
    // Rotating the terminal O-H around atoms 1–2 shifts both centroids by different amounts.
    Real coords[] = {0, 1, 0,  0, 0, 0,  1.5, 0, 0,  1.5, 1, 0,  1.5, 2, 0};
    Real dst[15]{}, angle = 0, result = 0, range[] = {0.7, 1.1};
    int types[] = {VN_TYPE_C_H, VN_TYPE_C_H, VN_TYPE_C_P, VN_TYPE_O_D, VN_TYPE_H};
    int axis[] = {1, 2}, indices[] = {0, 1}, mobile[] = {3, 4};
    FlexTopo topo{};
    topo.natom = 5;
    topo.ntorsion = rotors;
    topo.vn_types = types;
    topo.axis_atoms = axis;
    topo.range_inds = indices;
    topo.range_list = range;
    topo.rotated_inds = indices;
    topo.rotated_atoms = mobile;
    FlexPose input{}, output{};
    input.coords = coords;
    input.dihedrals = &angle;
    update_pose_center_cpu(&input, topo.natom);
    output.coords = dst;
    output.dihedrals = &result;

    auto& c = g_cpu_constants;
    const auto saved = c;
    init_default_atom_type_props(c.atp);
    set_large_box();
    c.FLAG_CONSTRAINT_DOCK = constrained;
    c.USE_INNER_BOX = true;
    c.INNER_X_LO = 4;  c.INNER_X_HI = 6;
    c.INNER_Y_LO = -3; c.INNER_Y_HI = -1;
    c.INNER_Z_LO = 1;  c.INNER_Z_HI = 3;
    CPURandom rng(17), ref(17);
    randomize_pose_cpu(&output, &input, topo, rng, 3, 8);
    c.atp = saved.atp;
    c.FLAG_CONSTRAINT_DOCK = saved.FLAG_CONSTRAINT_DOCK;
    c.USE_INNER_BOX = saved.USE_INNER_BOX;
    c.BOX_X_LO = saved.BOX_X_LO; c.BOX_X_HI = saved.BOX_X_HI;
    c.BOX_Y_LO = saved.BOX_Y_LO; c.BOX_Y_HI = saved.BOX_Y_HI;
    c.BOX_Z_LO = saved.BOX_Z_LO; c.BOX_Z_HI = saved.BOX_Z_HI;
    c.INNER_X_LO = saved.INNER_X_LO; c.INNER_X_HI = saved.INNER_X_HI;
    c.INNER_Y_LO = saved.INNER_Y_LO; c.INNER_Y_HI = saved.INNER_Y_HI;
    c.INNER_Z_LO = saved.INNER_Z_LO; c.INNER_Z_HI = saved.INNER_Z_HI;

    if (constrained) {
        for (int i = 0; i < 9; ++i) REQUIRE(dst[i] == coords[i]);
    } else {
        const Real target[] = {ref.rand_real_within(4, 6), ref.rand_real_within(-3, -1),
                               ref.rand_real_within(1, 3)};
        for (int k = 0; k < 3; ++k) {
            const Real heavy = dst[k] + dst[3+k] + dst[6+k] + dst[9+k];
            REQUIRE_THAT(heavy / 4, Catch::Matchers::WithinAbs(target[k], 1e-4));
            REQUIRE_THAT(output.center[k], Catch::Matchers::WithinAbs((heavy + dst[12+k]) / 5, 1e-4));
        }
    }
    if (rotors) {
        (void)ref.randint(0, 0);
        REQUIRE_THAT(result, Catch::Matchers::WithinAbs(ref.rand_real_within(range[0], range[1]), 1e-5));
    }
    REQUIRE(rng.uniform() == ref.uniform());
}

// ===================== TEST 2: deterministic with same seed =====================

TEST_CASE("mc_single_pose deterministic with same seed", "[mc][cpu]") {
    auto run_mc = [](unsigned int seed) -> std::pair<Real, std::vector<Real>> {
        MCTestFixture f;
        f.build(5.0, 0.0, 0.0,  0.0, 0.0, 0.0);

        CPURandom rng(seed);
        MCThreadMemory mem;
        FlexPose out_pose;
        std::vector<Real> out_coords(f.topo.natom * 3);
        out_pose.coords = out_coords.data();
        out_pose.dihedrals = nullptr;
        duplicate_pose_cpu(&out_pose, &f.pose, dof_x + f.topo.ntorsion, f.topo.natom);

        mc_single_pose_cpu(&out_pose, f.topo, f.fix_mol,
                           f.flex_param.param, f.fix_param,
                           rng, /*mc_steps=*/5, /*opt_steps=*/3,
                           /*randomize=*/false, /*pose_id=*/0, /*total_poses=*/1,
                           mem);

        return {out_pose.energy, out_coords};
    };

    auto [e1, coords1] = run_mc(42);
    auto [e2, coords2] = run_mc(42);

    REQUIRE_THAT(e1, Catch::Matchers::WithinAbs(e2, 1e-8));
    for (size_t i = 0; i < coords1.size(); i++) {
        REQUIRE_THAT(coords1[i], Catch::Matchers::WithinAbs(coords2[i], 1e-8));
    }
}


// ===================== TEST 3: mc_steps=0 scores without mutation =====================

TEST_CASE("mc_single_pose mc_steps=0 scores without mutation", "[mc][cpu]") {
    MCTestFixture f;
    f.build(3.0, 0.0, 0.0,  0.0, 0.0, 0.0);

    // Save original coordinates
    std::vector<Real> orig_coords(f.lig_coords.begin(), f.lig_coords.end());

    CPURandom rng(42);
    MCThreadMemory mem;
    FlexPose out_pose;
    std::vector<Real> out_coords(f.topo.natom * 3);
    out_pose.coords = out_coords.data();
    out_pose.dihedrals = nullptr;
    duplicate_pose_cpu(&out_pose, &f.pose, dof_x + f.topo.ntorsion, f.topo.natom);

    mc_single_pose_cpu(&out_pose, f.topo, f.fix_mol,
                       f.flex_param.param, f.fix_param,
                       rng, /*mc_steps=*/0, /*opt_steps=*/5,
                       /*randomize=*/false, /*pose_id=*/0, /*total_poses=*/1,
                       mem);

    REQUIRE(std::isfinite(out_pose.energy));
    // Coordinates should be unchanged
    for (size_t i = 0; i < orig_coords.size(); i++) {
        REQUIRE_THAT(out_coords[i], Catch::Matchers::WithinAbs(orig_coords[i], 1e-6));
    }
}


// ===================== TEST 4: timeout prevents hang =====================

TEST_CASE("mc_single_pose timeout prevents hang", "[mc][cpu]") {
    MCTestFixture f;
    f.build(5.0, 0.0, 0.0,  0.0, 0.0, 0.0);

    CPURandom rng(42);
    MCThreadMemory mem;
    FlexPose out_pose;
    std::vector<Real> out_coords(f.topo.natom * 3);
    out_pose.coords = out_coords.data();
    out_pose.dihedrals = nullptr;
    duplicate_pose_cpu(&out_pose, &f.pose, dof_x + f.topo.ntorsion, f.topo.natom);

    auto t0 = std::chrono::steady_clock::now();

    mc_single_pose_cpu(&out_pose, f.topo, f.fix_mol,
                       f.flex_param.param, f.fix_param,
                       rng, /*mc_steps=*/1000, /*opt_steps=*/10,
                       /*randomize=*/false, /*pose_id=*/0, /*total_poses=*/1,
                       mem);

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    REQUIRE(std::isfinite(out_pose.energy));
    REQUIRE(elapsed < 1.0);
}

TEST_CASE("MC restores its caller's deadline on worker reuse", "[mc][cpu][deadline]") {
    MCTestFixture f{};
    f.build(5, 0, 0, 0, 0, 0);
    CPURandom rng(42);
    MCThreadMemory mem;
    // An expired outer deadline makes a leaked, fresh MC deadline observable
    // immediately without a sleep or a timing threshold.
    const ScopedPoseDeadline outer(-1);
    for (int steps : {1, 0, 1}) {
        REQUIRE(pose_deadline_exceeded());
        mc_single_pose_cpu(&f.pose, f.topo, f.fix_mol, f.flex_param.param, f.fix_param,
                           rng, steps, 1, false, 0, 1, mem);
        REQUIRE(std::isfinite(f.pose.energy));
        REQUIRE(pose_deadline_exceeded());
    }
}
