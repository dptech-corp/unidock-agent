#include <catch2/catch_amalgamated.hpp>
#include "cuda/ff_minimize.h"
#include "cuda/common.cuh"
#include "cpu/bfgs_ff_cpu.h"
#include "cpu/common_cpu.h"
#include "cpu/host_topo.h"
#include "cpu/score_ff_cpu.h"
#include "geometry/rotation.h"

TEST_CASE("CUDA force-field energy, gradients and constrained minimization", "[cuda_ff]") {
    const std::string dir = std::string(TEST_DATA_DIR) + "ff_minimize/tyk2/";
    FFMinData ff;
    UDFlexMol mol;
    AtomTypeProps atom_types{};
    read_ligand_dms_full(dir + "ligand_ejm42_enriched.dms", mol, ff, atom_types, false);
    read_receptor_dms(dir + "protein.dms", ff);
    REQUIRE(ff.loaded);
    REQUIRE(!ff.lig_bonds.empty());
    REQUIRE(!ff.lig_angles.empty());
    REQUIRE(!ff.lig_torsions.empty());
    REQUIRE(!ff.lig_pairs_14.empty());
    REQUIRE(!mol.torsions.empty());

    DockParam config;
    config.box.x_lo = config.box.y_lo = config.box.z_lo = -100;
    config.box.x_hi = config.box.y_hi = config.box.z_hi = 100;
    bool static_root = false;
    bool audit = true, clash = false, compare_step = false, after_refinement = false;
    auto mode = FFMIN_INTERNAL;
    std::vector<int> frozen;
    SECTION("all atom energy and gradient") {}
    SECTION("receptor contacts including hydrogens near the box boundary") {
        after_refinement = true;
        config.box.x_hi = ff.lig_atoms.x[0] - 0.1f;
        ff.lig_pairs_14.clear();
        ff.lig_angles.clear();
        ff.lig_bonds.clear();
        ff.lig_torsions.clear();
        std::fill(ff.pair_type.begin(), ff.pair_type.end(), FF_PAIR_EXCLUDE);
    }
    SECTION("torsions and 1-4 pairs alone") {
        ff.rec_atoms = {};
        ff.lig_bonds.clear();
        ff.lig_angles.clear();
        std::fill(ff.pair_type.begin(), ff.pair_type.end(), FF_PAIR_EXCLUDE);
    }
    SECTION("harmonic terms alone") {
        ff.rec_atoms = {};
        ff.lig_pairs_14.clear();
        ff.lig_torsions.clear();
        std::fill(ff.pair_type.begin(), ff.pair_type.end(), FF_PAIR_EXCLUDE);
    }
    SECTION("ordinary nonbonded intraligand pairs alone") {
        ff.rec_atoms = {};
        ff.lig_pairs_14.clear();
        ff.lig_torsions.clear();
        ff.lig_angles.clear();
        ff.lig_bonds.clear();
    }
    SECTION("one internal BFGS step matches the CPU") {
        audit = false;
        compare_step = true;
    }
    SECTION("one rigid-ligand step matches the CPU after a hydrogen moves") {
        audit = false;
        compare_step = true;
        mol.torsions.clear();
        mol.dihedrals.clear();
        mol.ff_only_torsions.clear();
        mol.ff_only_dihedrals.clear();
        REQUIRE(ff.lig_atoms.anum[32] == 1);
        mol.coords[32 * 3] += Real(.2);
    }
    SECTION("one Cartesian BFGS step matches the CPU") {
        audit = false;
        compare_step = true;
        mode = FFMIN_CARTESIAN;
    }
    SECTION("static root with a force-field-only torsion") {
        audit = false;
        static_root = true;
        // The terminal methyl in ejm42. Only its three hydrogens may move.
        UDTorsion methyl;
        methyl.axis[0] = 19;
        methyl.axis[1] = 30;
        methyl.rotated_atoms = {32, 33, 34};
        mol.torsions.clear();
        mol.dihedrals.clear();
        mol.ff_only_torsions = {methyl};
        mol.ff_only_dihedrals = {0};
        Real axis[3];
        for (int k = 0; k < 3; k++)
            axis[k] = mol.coords[30 * 3 + k] - mol.coords[19 * 3 + k];
        Real norm = cal_norm(axis);
        for (Real& x : axis)
            x /= norm;
        for (int a : methyl.rotated_atoms) {
            REQUIRE(ff.lig_atoms.anum[a] == 1);
            Real delta[3];
            for (int k = 0; k < 3; k++)
                delta[k] = mol.coords[3 * a + k] - mol.coords[30 * 3 + k];
            rotate_vec_by_rodrigues(delta, axis, Real(.7));
            for (int k = 0; k < 3; k++)
                mol.coords[3 * a + k] = mol.coords[30 * 3 + k] + delta[k];
        }
    }
    SECTION("Cartesian frozen atoms") {
        audit = false;
        mode = FFMIN_CARTESIAN;
        frozen = {0, 2, 4};
    }
    SECTION("Cartesian clash rolls back the input pose") {
        audit = false;
        clash = true;
        mode = FFMIN_CARTESIAN;
        mol.coords[0] = ff.rec_atoms.x[0] + Real(.01);
        mol.coords[1] = ff.rec_atoms.y[0];
        mol.coords[2] = ff.rec_atoms.z[0];
    }
    if (compare_step && mode == FFMIN_INTERNAL) {
        // A weak electrostatic field gives the unscaled initial internal Hessian
        // a descending first step. A packed, clashing pose can roll back on both backends.
        for (auto* atoms : {&ff.lig_atoms, &ff.rec_atoms}) {
            std::fill(atoms->epsilon.begin(), atoms->epsilon.end(), Real(0));
            for (auto& q : atoms->charge)
                q *= Real(.1);
        }
        std::fill(ff.pair_type.begin(), ff.pair_type.end(), FF_PAIR_EXCLUDE);
        ff.lig_torsions.clear();
        ff.lig_bonds.clear();
        ff.lig_angles.clear();
        ff.lig_pairs_14.clear();
    }
    config.policy.static_root = static_root;
    init_constants_cpu(config, atom_types);
    init_constants(config, atom_types);
    if (after_refinement) {
        // optimize_cu leaves the Vina device penalty at 100. The FF box slope is 10.
        Real refine_slope = 100;
        REQUIRE(cudaMemcpyToSymbol(&PENALTY_SLOPE, &refine_slope, sizeof(Real), 0,
                                   cudaMemcpyHostToDevice) == cudaSuccess);
    }
    std::vector<Real> xyz = mol.coords, original = xyz;
    std::vector<Real> angles = mol.dihedrals;
    FlexPose pose{};
    pose.coords = xyz.data();
    pose.dihedrals = angles.data();
    std::copy_n(mol.center, 3, pose.center);
    FlexPose cpu_pose = pose;
    auto cpu_xyz = xyz;
    auto cpu_angles = angles;
    cpu_pose.coords = cpu_xyz.data();
    cpu_pose.dihedrals = cpu_angles.data();
    std::vector<FFCudaPose> jobs{{0, &pose}};
    std::vector<std::vector<Real>> gradients;
    minimize_ff_cuda({{&ff, &mol, frozen}}, jobs, mode, audit ? 0 : (compare_step ? 1 : 30), &gradients);

    FlexTopo topo{};
    topo.natom = mol.natom;
    FixMol receptor{};
    FlexPose start = pose;
    start.coords = original.data();
    std::vector<Real> cpu(xyz.size());
    Real before = cal_e_f_ff_cpu(&start, topo, receptor, ff, cpu.data());
    CHECK(std::abs(before - jobs[0].initial_energy) < 0.003 + 0.00005 * std::abs(before));
    REQUIRE(gradients.at(0).size() == cpu.size());
    for (size_t k = 0; k < cpu.size(); k++)
        REQUIRE(std::abs(cpu[k] - gradients[0][k]) < 0.003 + 0.00015 * std::abs(cpu[k]));

    Real after = cal_e_f_ff_cpu(&pose, topo, receptor, ff, cpu.data());
    CHECK(std::abs(after - pose.energy) < 0.004 + 0.00008 * std::abs(after));
    if (compare_step) {
        REQUIRE(mol.ff_only_torsions.empty());
        HostFlexTopo host;
        build_host_flex_topo(mol, host);
        BFGSThreadMemory memory;
        if (mode == FFMIN_CARTESIAN)
            bfgs_ff_cartesian_cpu(&cpu_pose, host.topo, receptor, ff, 1, memory);
        else
            bfgs_ff_cpu(&cpu_pose, host.topo, receptor, ff, 1, memory);
        for (size_t k = 0; k < xyz.size(); k++)
            CHECK(std::abs(xyz[k] - cpu_xyz[k]) < .002);
        CHECK(std::abs(after - cpu_pose.energy) < .02);
    }
    if (audit || clash) {
        CHECK(xyz == original);
        return;
    }
    CHECK(after < before);
    if (static_root) {
        std::vector<bool> mobile(mol.natom, false);
        for (const auto* list : {&mol.torsions, &mol.ff_only_torsions})
            for (const auto& t : *list)
                for (int a : t.rotated_atoms)
                    mobile[a] = true;
        for (int a = 0; a < mol.natom; a++)
            if (!mobile[a])
                frozen.push_back(a);
        REQUIRE_FALSE(frozen.empty());
    }
    for (int a : frozen)
        for (int k = 0; k < 3; k++)
            CHECK(xyz[3 * a + k] == original[3 * a + k]);
}
