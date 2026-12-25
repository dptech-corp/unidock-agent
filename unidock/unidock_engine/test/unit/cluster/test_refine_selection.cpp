#include <catch2/catch_amalgamated.hpp>
#include <limits>
#include <numeric>
#include "cluster/cluster.h"

TEST_CASE("Only active grid refinement limits the cluster list", "[cluster][refine_top_k]") {
    DockParam p;
    REQUIRE(grid_refinement_limit(p, true) == 32);
    REQUIRE(grid_refinement_limit(p, false) == -1);
    p.refine_steps = 0;
    REQUIRE(grid_refinement_limit(p, true) == 0);
    p.refine_steps = 5;
    p.num_pose = 40;
    REQUIRE(grid_refinement_limit(p, true) == 40);
    p.rescore_pool = 64;
    REQUIRE(grid_refinement_limit(p, true) == 64);
    p.refine_top_k = 0;
    REQUIRE_FALSE(p.refinement_enabled());
    REQUIRE(grid_refinement_limit(p, true) == 0);
    REQUIRE(grid_refinement_limit(p, false) == 0);
    p.refine_top_k = -1;
    REQUIRE(p.refinement_enabled());
    REQUIRE(grid_refinement_limit(p, true) == -1);
    p.refine_steps = 0;
    REQUIRE_FALSE(p.refinement_enabled());
    REQUIRE(grid_refinement_limit(p, true) == 0);
}

TEST_CASE("Grid refinement selects by energy per ligand and restores trajectory order",
          "[cluster][refine_top_k]") {
    const std::vector<Real> energies = {-7, -9, -7, -12, -7, -2, -1, -6, -3, -10};
    std::vector<int> first{0, 1, 2, 4};  // Trajectory 3 did not survive clustering.
    std::vector<int> second{5, 6, 7, 8, 9};
    select_refinement_candidates(first, energies, 2);
    select_refinement_candidates(second, energies, 2);
    REQUIRE(first == std::vector<int>{0, 1});
    REQUIRE(second == std::vector<int>{7, 9});
}

TEST_CASE("Refinement limit preserves short lists and breaks boundary ties by ID",
          "[cluster][refine_top_k]") {
    std::vector<Real> energies(33, -1);
    std::vector<int> ids(33);
    std::iota(ids.begin(), ids.end(), 0);
    const auto original = ids;
    for (const int limit : {-1, 0, 33, 64}) {
        select_refinement_candidates(ids, energies, limit);
        REQUIRE(ids == original);
    }
    energies[0] = std::numeric_limits<Real>::quiet_NaN();
    select_refinement_candidates(ids, energies, 32);
    REQUIRE(ids == std::vector<int>(original.begin() + 1, original.end()));
    ids = original;
    energies[0] = -1;
    select_refinement_candidates(ids, energies, 32);
    REQUIRE(ids == std::vector<int>(original.begin(), original.end() - 1));
}
