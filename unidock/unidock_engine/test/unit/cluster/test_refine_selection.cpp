#include <catch2/catch_amalgamated.hpp>
#include <limits>
#include <numeric>
#include "cluster/cluster.h"
#include "screening/screening.h"

TEST_CASE("Atom selections follow original IDs across grouping and split batches", "[cluster][batch]") {
    DockParam p;
    p.cluster_atom_indices_per_flex = {{0}, {}, {2, 1}};
    p.constrained_atom_indices_per_flex = {{}, {0}, {1}};
    UDFlexMolList ligands(3);
    for (int i = 0; i < 3; ++i) ligands[i].natom = i + 1;
    REQUIRE_NOTHROW(validate_atom_selections(p, ligands));
    const std::vector<int> group{2, 0, 1};
    const auto first = batch_parameters(p, group, 0, 2);
    const auto last = batch_parameters(p, group, 2, 1);
    using Rows = std::vector<std::vector<int>>;
    REQUIRE(first.cluster_atom_indices_per_flex == Rows{{2, 1}, {0}});
    REQUIRE(first.constrained_atom_indices_per_flex == Rows{{1}, {}});
    REQUIRE(last.cluster_atom_indices_per_flex == Rows{{}});
    REQUIRE(last.constrained_atom_indices_per_flex == Rows{{0}});
    p.cluster_atom_indices_per_flex.clear();
    REQUIRE(batch_parameters(p, group, 1, 1).cluster_atom_indices_per_flex.empty());
    REQUIRE(p.constrained_atom_indices_per_flex == Rows{{}, {0}, {1}});
}

TEST_CASE("Invalid atom selections fail before batching", "[cluster][batch]") {
    UDFlexMolList ligands(2);
    ligands[0].natom = 3;
    ligands[1].natom = 1;
    DockParam p;
    REQUIRE_NOTHROW(validate_atom_selections(p, ligands));
    for (auto* rows : {&p.cluster_atom_indices_per_flex, &p.constrained_atom_indices_per_flex}) {
        *rows = {{0}};
        REQUIRE_THROWS_AS(validate_atom_selections(p, ligands), std::invalid_argument);
        *rows = {{}, {-1}};
        REQUIRE_THROWS_AS(validate_atom_selections(p, ligands), std::invalid_argument);
        *rows = {{}, {1}};
        REQUIRE_THROWS_AS(validate_atom_selections(p, ligands), std::invalid_argument);
        rows->clear();
    }
}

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
