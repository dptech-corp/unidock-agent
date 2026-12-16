#include <catch2/catch_amalgamated.hpp>
#include "cpu/bfgs_ff_cpu.h"
#if USE_CUDA
#include "cuda/common.cuh"
#include "cuda/ff_minimize.h"
#else
#include <thread>
#endif

TEST_CASE("Only a change in slope sign can hold a coordinate on a soft box face", "[ff_cartesian]") {
    const FFBoxAxis axis{-2, 2, 10};
    CHECK(axis.gradient(2, -5) == 0);
    CHECK(axis.gradient(-2, 5) == 0);
    CHECK(axis.gradient(2, -12) == -2);
    CHECK(axis.gradient(-2, 12) == 2);
    CHECK(axis.gradient(2, 4) == 4);
    CHECK(axis.gradient(-2, -4) == -4);
    CHECK(axis.gradient(Real(1.9999), -5) == -5);
    CHECK(axis.trial(2, Real(2.01), 0) == 2);
}

TEST_CASE("Cartesian FF resolves a stiff bond with the other endpoint frozen", "[ff_cartesian]") {
    DockParam config;
    config.box.x_lo = config.box.y_lo = config.box.z_lo = -10;
    config.box.x_hi = config.box.y_hi = config.box.z_hi = 10;
    AtomTypeProps types{};

    FFMinData ff;
    ff.loaded = true;
    ff.lig_atoms.natom = 2;
    ff.lig_atoms.sigma = {1, 1};
    ff.lig_atoms.epsilon = {0, 0};
    ff.lig_atoms.charge = {0, 0};
    ff.pair_type = {FF_PAIR_EXCLUDE};
    constexpr Real r0 = 1.5;
    Real extension = Real(.000080);
    Real fc = 800;
    Real sign = 1;
    Real expected = r0;
    int steps = 1;
#if !USE_CUDA
    bool expired_search = false;
    SECTION("a previous Monte Carlo deadline does not skip FF on the same worker") {
        expired_search = true;
        extension = Real(.1);
    }
#endif
    // The initial step is capped at 0.1 A. Ten trials only reach 0.1/512 A.
    SECTION("the first acceptable step is trial eleven") {}
    SECTION("the first acceptable step is smaller still") {
        extension = Real(.000012);
        fc = 6000;
    }
    SECTION("a minimum at either face is stationary from both sides") {
        sign = GENERATE(Real(-1), Real(1));
        config.box.x_hi = expected = Real(1.45);
        config.box.x_lo = -expected;
        extension = GENERATE(Real(-.08), Real(-.02));
        // At r=1.45 the radial derivatives are -5 inside and +5 outside.
        fc = 50;
    }
    SECTION("a soft box permits a minimum beyond its face") {
        config.box.x_hi = Real(1.45);
        extension = Real(-.05);
        fc = 200;
        expected = r0 - Real(10) / (2 * fc);
        steps = 5;
    }
    init_constants_cpu(config, types);
    ff.lig_bonds.push_back({0, 1, r0, fc});
    Real xyz[] = {0, 0, 0, sign * (r0 + extension), 0, 0};
    FlexPose pose{};
    pose.coords = xyz;

#if USE_CUDA
    init_constants(config, types);
    UDFlexMol mol;
    mol.natom = 2;
    std::vector<FFCudaPose> jobs{{0, &pose}};
    minimize_ff_cuda({{&ff, &mol, {0}}}, jobs, FFMIN_CARTESIAN, steps);
#else
    FlexTopo topo{};
    topo.natom = 2;
    BFGSThreadMemory memory;
    const std::vector<bool> fixed{true, false};
    auto minimize = [&] {
        if (expired_search)
            set_pose_deadline(-1);
        bfgs_ff_cartesian_cpu(&pose, topo, FixMol{}, ff, steps, memory, &fixed);
    };
    // Isolate the thread-local search deadline from the rest of the suite.
    std::thread(minimize).join();
#endif
    CHECK(xyz[0] == 0);
    CHECK(xyz[1] == 0);
    CHECK(xyz[2] == 0);
    CHECK(xyz[4] == 0);
    CHECK(xyz[5] == 0);
    if (expected == config.box.x_hi)
        CHECK(xyz[3] == sign * expected);
    else
        CHECK(2 * fc * std::abs(xyz[3] - sign * expected) < Real(.1));
}

TEST_CASE("Cartesian results distinguish frozen bonds, rejected poses and numerical failures", "[ff_cartesian]") {
    DockParam config;
    config.box.x_lo = config.box.y_lo = config.box.z_lo = -10;
    config.box.x_hi = config.box.y_hi = config.box.z_hi = 10;
    AtomTypeProps types{};
    init_constants_cpu(config, types);
    FFMinData ff;
    ff.loaded = true;
    ff.lig_atoms.natom = 3;
    ff.lig_atoms.sigma.assign(3, 1);
    ff.lig_atoms.epsilon.assign(3, 0);
    ff.lig_atoms.charge.assign(3, 0);
    ff.pair_type.assign(3, FF_PAIR_EXCLUDE);
    ff.lig_bonds = {{0, 1, Real(1.5), 100}, {1, 2, Real(1.5), 100}};
    std::vector<int> frozen{0, 1};
    Real xyz[] = {0, 0, 0, 1, 0, 0, Real(2.6), 0, 0};
    CartesianStop expected = CartesianStop::gradient;
    SECTION("an immutable short bond does not block a movable bond") {}
    SECTION("masking all gradient entries cannot hide a nonfinite energy") {
        frozen.push_back(2);
        ff.lig_bonds[0].fc = std::numeric_limits<Real>::quiet_NaN();
        expected = CartesianStop::nonfinite;
    }
    SECTION("an initially invalid movable bond still has a length guard") {
        xyz[6] = Real(1.6);
        expected = CartesianStop::bond_limit;
    }
    SECTION("a shallow drop near a deep nonbonded minimum survives rounding") {
        // At r=2.00003 the slope is about 0.138 kcal/mol/A but the energy
        // drop to the LJ minimum is less than one float ulp at -256.
        ff.lig_bonds.clear();
        ff.pair_type[FFMinData::tri_index(2, 1)] = FF_PAIR_NORMAL;
        ff.lig_atoms.sigma.assign(3, Real(2 / std::pow(2., 1. / 6)));
        ff.lig_atoms.epsilon.assign(3, 256);
        xyz[6] = Real(3.00003);
    }
    const Real initial = xyz[6];
    FlexPose pose{};
    pose.coords = xyz;
    FFMinimizeResult result;
#if USE_CUDA
    init_constants(config, types);
    UDFlexMol mol;
    mol.natom = 3;
    std::vector<FFCudaPose> jobs{{0, &pose}};
    minimize_ff_cuda({{&ff, &mol, frozen}}, jobs, FFMIN_CARTESIAN, 100);
    result = jobs[0].result;
#else
    FlexTopo topo{};
    topo.natom = 3;
    BFGSThreadMemory memory;
    std::vector<bool> fixed(3, false);
    for (int i : frozen) fixed[i] = true;
    result = bfgs_ff_cartesian_cpu(&pose, topo, FixMol{}, ff, 100, memory, &fixed);
#endif
    CHECK(xyz[0] == 0);
    CHECK(xyz[3] == 1);
    REQUIRE(result.stop == expected);
    if (expected == CartesianStop::gradient) {
        CHECK(result.optimized());
        CHECK(result.accepted > 0);
        CHECK(result.gradient_norm < Real(.1));
        CHECK(std::abs(xyz[6] - (ff.lig_bonds.empty() ? Real(3) : Real(2.5))) < Real(.000025));
    } else {
        CHECK_FALSE(result.optimized());
        CHECK(result.accepted == 0);
        CHECK(xyz[6] == initial);
    }
}
