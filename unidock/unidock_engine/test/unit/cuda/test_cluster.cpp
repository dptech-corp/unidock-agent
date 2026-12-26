#include <catch2/catch_amalgamated.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <memory>
#include <new>
#include <vector>

#include "cluster/cluster.h"

TEST_CASE("CUDA clustering applies each ligand's atom selection", "[test_cuda][cluster]") {
    struct Batch {
        FlexTopo topo[3];
        FlexPose poses[6];
        Real xyz[6][6];
        Real energies[6];
        int keep[6], output[6];
        int pairs[6] = {0, 1, 0, 1, 0, 1};
    };
    void* memory = nullptr;
    REQUIRE(cudaMallocManaged(&memory, sizeof(Batch)) == cudaSuccess);
    std::unique_ptr<Batch, decltype(&cudaFree)> batch(new (memory) Batch{}, &cudaFree);
    for (auto& topo : batch->topo) topo.natom = 2;
    for (int i = 0; i < 6; ++i) {
        batch->poses[i].coords = batch->xyz[i];
        batch->xyz[i][0] = (i % 2) * 2;
        batch->xyz[i][3] = 3;
        batch->poses[i].energy = -(i % 2);  // The second pose wins if merged.
    }

    using Rows = std::vector<std::vector<int>>;
    const auto check = [&](Real cutoff, const Rows& masks, const Rows& expected) {
        CAPTURE(cutoff, masks);
        std::fill_n(batch->keep, 6, 1);
        Rows ids;
        int count = 0;
        const int total = cluster_cu(batch->output, &count, &ids, batch->poses, batch->topo,
                                     batch->energies, batch->keep, batch->pairs,
                                     3, 2, cutoff, -1, masks);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
        REQUIRE(ids == expected);
        std::vector<int> flat;
        for (const auto& row : expected) flat.insert(flat.end(), row.begin(), row.end());
        REQUIRE(total == static_cast<int>(flat.size()));
        REQUIRE(count == total);
        REQUIRE(std::equal(flat.begin(), flat.end(), batch->output));
    };

    // RMSD is 2 Å for atom 0, zero for atom 1 and sqrt(2) Å for both.
    check(1, {}, {{0, 1}, {2, 3}, {4, 5}});
    check(1, {{1}, {}, {0}}, {{1}, {2, 3}, {4, 5}});
    check(1.5, {{0}, {1}, {}}, {{0, 1}, {3}, {5}});
}
