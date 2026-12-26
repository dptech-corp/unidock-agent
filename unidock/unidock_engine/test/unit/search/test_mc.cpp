//
// Created by lccdp on 24-9-3.
//

#include <catch2/catch_amalgamated.hpp>
#include "search/mc.h"
#include "cuda/common.cuh"
#include <memory>
#include <new>

namespace {

// One rigid, two-site chain without a receptor. Only the box penalty contributes.
struct RigidChain {
    FixMol receptor{};
    FixParamVina fixed{};
    FlexPose pose{}, aux[STRIDE_POSE]{};
    FlexTopo topo{};
    FlexParamVina param{};
    FlexForce force{};
    FlexPoseHessian hessian{};
    Real coords[1 + STRIDE_POSE][6]{}, forces[6]{}, state[dof_x * (dof_x + 1) / 2 + STRIDE_G * dof_g]{};
    int types[2]{VN_TYPE_C_H, VN_TYPE_C_H}, offsets[3]{};
};

} // namespace

TEST_CASE("A supplied CUDA pose can win independently of accepting step zero", "[mc][cuda][incumbent]") {
    RigidChain* raw = nullptr;
    checkCUDA(cudaMallocManaged(&raw, sizeof(RigidChain)));
    const auto release = [](RigidChain* chain) { chain->~RigidChain(); cudaFree(chain); };
    std::unique_ptr<RigidChain, decltype(release)> f(new (raw) RigidChain{}, release);
    f->pose.coords = f->coords[0];
    for (int i = 0; i < STRIDE_POSE; ++i) f->aux[i].coords = f->coords[i + 1];
    f->topo.natom = 2;
    f->topo.vn_types = f->param.atom_types = f->types;
    f->param.intra_start = f->offsets;
    f->hessian.matrix = f->state;
    f->force.f = f->forces;
    AtomTypeProps props{};
    init_default_atom_type_props(props);
    free_receptor_grid();
    set_kernel_max_natom(2);
    set_kernel_max_ntorsion(0);
    DockParam dp;
    dp.box = {-0.5, 0.5, -2, 2, -2, 2};
    const auto run = [&](Real x, int steps, int local = 0, bool randomize = false) {
        init_constants(dp, props);
        f->pose.center[0] = x;
        f->coords[0][0] = x - Real(0.5);
        f->coords[0][3] = x + Real(0.5);
        // Seed 1 translates towards +x on the first move.
        mc_cu(&f->pose, &f->topo, f->receptor, &f->param, f->fixed,
              f->aux, &f->hessian, &f->force, steps, local, 1, 1, 1, randomize, false, nullptr, false);
    };
    const auto& accepted = f->aux[1];
    SECTION("worse first move still advances the chain") {
        run(0, 1);
        REQUIRE(accepted.energy > 0);
        REQUIRE(accepted.center[0] > 0);
        REQUIRE(f->pose.energy == 0);
        REQUIRE(f->pose.center[0] == 0);
        REQUIRE(f->pose.coords[0] == Real(-0.5));
    }
    SECTION("improving first move wins") {
        run(-0.5, 0);
        const Real initial = f->pose.energy;
        REQUIRE(initial > 0);
        run(-0.5, 1);
        REQUIRE(accepted.energy < initial);
        REQUIRE(f->pose.energy == accepted.energy);
        REQUIRE(f->pose.center[0] == accepted.center[0]);
    }
    SECTION("equal energies keep the earlier incumbent") {
        dp.box = {-2, 2, -2, 2, -2, 2};
        run(0, 1);
        REQUIRE(accepted.energy == 0);
        REQUIRE(accepted.center[0] > 0);
        REQUIRE(f->pose.center[0] == 0);
    }
    SECTION("local optimization also scores the supplied pose") {
        run(0, 1, 1);
        REQUIRE(f->pose.energy == 0);
    }
    SECTION("randomized chains retain their first proposal") {
        dp.box = {-2, 2, -2, 2, -2, 2};
        run(0, 1, 0, true);
        REQUIRE(f->pose.energy == accepted.energy);
        for (int i = 0; i < 6; ++i) REQUIRE(f->pose.coords[i] == accepted.coords[i]);
    }
}


//![test_mc1]
TEST_CASE("test_mc1", "[mc]"){
    int t = 0;
    REQUIRE(t == 0);
}

//![test_mc1]

//![test_mc2]
TEST_CASE("test_mc2", "[mc]"){
    double t = 0;
    REQUIRE(t == 0);
    REQUIRE(0 == Catch::Approx(t).epsilon(1e-6));
}
//![test_mc2]


//![test_mc3]
TEST_CASE("test_mc3", "[mc]"){
    double t = 0;
    REQUIRE(t == 0);
    REQUIRE(0 == Catch::Approx(t).epsilon(1e-6));
}
//![test_mc3]
