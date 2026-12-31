#pragma once

// Experimental grid search. Each generation is a batch of independent D3TR
// solves. The solve budget includes the initial evaluation and rejected trials.
namespace population {
constexpr int reducers = 512;
constexpr int elite = 48;
constexpr Real separation = 1.6;
constexpr int diverse = 1, restarts = 3;
struct Parents {
    int count;
    int index[elite];
};

struct Counts {
    unsigned long long evaluations, parents, limited, invalid;
};

// Greedy energy ordering with deterministic ties. One block per ligand.
// RMSD is in the receptor frame with the original heavy-atom correspondence.
__global__ void select_parents(const FlexPose* aux, const FlexTopo* topos, int active,
                               bool separate, Parents* parents, Counts* counts, int width){
    __shared__ Real costs[reducers];
    __shared__ int ids[reducers];
    const int i = threadIdx.x;
    const int base = blockIdx.x * width;
    const auto& topo = topos[blockIdx.x];
    auto& out = parents[blockIdx.x];
    int heavy = 0;
    if (separate)
        for (int a = 0; a < topo.natom; ++a) heavy += !g_atp.is_hydrogen[topo.vn_types[a]];
    // One to four candidates per thread. Do not touch inactive slots.
    unsigned valid = 0;
    for (int j = i; j < active; j += reducers)
        if (isfinite(aux[(base + j) * STRIDE_POSE].energy)) valid |= 1u << (j / reducers);
    int k = 0;
    for (; k < elite; ++k){
        int best = width;
        Real energy = INFINITY;
        for (unsigned mask = valid; mask; mask &= mask - 1){
            const int j = i + (__ffs(mask) - 1) * reducers;
            const Real e = aux[(base + j) * STRIDE_POSE].energy;
            if (e < energy){
                best = j;
                energy = e;
            }
        }
        ids[i] = best;
        costs[i] = energy;
        __syncthreads();
        for (int stride = reducers / 2; stride; stride /= 2){
            if (i < stride){
                const int j = i + stride;
                if (costs[j] < costs[i] || (costs[j] == costs[i] && ids[j] < ids[i])){
                    ids[i] = ids[j];
                    costs[i] = costs[j];
                }
            }
            __syncthreads();
        }
        const int winner = ids[0];
        __syncthreads(); // all threads have read the index before the next reduction
        if (winner == width) break;
        if (!i) out.index[k] = winner;
        if (winner % reducers == i) valid &= ~(1u << (winner / reducers));
        if (!separate) continue;
        const auto& parent = aux[(base + winner) * STRIDE_POSE];
        const Real threshold = separation * separation * heavy;
        for (unsigned mask = valid; mask; mask &= mask - 1){
            const int lane = __ffs(mask) - 1;
            const auto& pose = aux[(base + i + lane * reducers) * STRIDE_POSE];
            Real sq = 0;
            for (int a = 0; a < topo.natom && sq < threshold; ++a){
                if (g_atp.is_hydrogen[topo.vn_types[a]]) continue;
                for (int d = 3 * a; d < 3 * a + 3; ++d){
                    const Real delta = pose.coords[d] - parent.coords[d];
                    sq += delta * delta;
                }
            }
            if (sq < threshold) valid &= ~(1u << lane);
        }
    }
    if (!i){
        out.count = k;
        atomicAdd(&counts->parents, (unsigned long long)k);
    }
}

__device__ void perturb(Real* g, int ntorsion, curandStatePhilox4_32_10_t* rng){
    const bool wide = curand_uniform(rng) < 0.5f;
    const Real angle = wide ? 0.65f : 0.36f;
    for (int j = 0; j < 3; ++j) g[j * STRIDE_G] = (wide ? 1.8f : 0.9f) * curand_normal(rng);
    Real axis[3], norm = 0;
    for (Real& x : axis){
        x = curand_normal(rng);
        norm += x * x;
    }
    const Real scale = angle * curand_normal(rng) * rsqrt(norm + Real(1e-20));
    for (int j = 0; j < 3; ++j) g[(3 + j) * STRIDE_G] = scale * axis[j];
    for (int j = 0; j < ntorsion; ++j){
        g[(dof_g + j) * STRIDE_G] = curand_uniform(rng) < 0.36f ? 2 * angle * curand_normal(rng) : 0;
    }
}

// Aux slots per trajectory: [0] previous generation, [1] immutable input,
// [2] staged start, [3] scratch. Stage the entire generation before writing
// any [0] slot, since many children can read the same parent.
__global__ void stage(const FlexPose* archive, const FlexTopo* topos, FlexPose* aux,
                      FlexPoseHessian* hessians, curandStatePhilox4_32_10_t* states,
                      int seed, const int* rng_slots, const Parents* parents, int round, int active,
                      int width){
    const cg::thread_block_tile<TILE_SIZE> tile(cg::tiled_partition<TILE_SIZE>(cg::this_thread_block()));
    const int lig = blockIdx.x / active, i = blockIdx.x % active;
    const int base = lig * width, slot = base + i;
    const auto& topo = topos[lig];
    const int dim = dof_x + topo.ntorsion;
    auto* p = aux + slot * STRIDE_POSE;
    auto* rng = states + slot;
    if (round == 0) duplicate_pose_warp(tile, p + 1, archive + slot, dim, topo.natom);
    const int n = round && parents ? parents[lig].count : 0;
    const bool copy = n && i >= elite && i < elite + width / 2;
    int parent = -1, orientation = i;
    if (tile.thread_rank() == 0){
        const unsigned int stream = (rng_slots ? rng_slots[lig] : lig) * width + i;
        curand_init(seed, (static_cast<unsigned long long>(round) << 32) | stream, 0, rng);
        if (i < n) parent = parents[lig].index[i];
        else if (copy) parent = parents[lig].index[__umulhi(curand(rng), (unsigned int)n)];
        else if (round) orientation = curand(rng) % width;
    }
    parent = tile.shfl(parent, 0);
    // This kernel only needs vector scratch, always in global memory.
    Real* v = hessians[slot].matrix + dim * (dim + 1) / 2;
    if (parent < 0){
        randomize_pose_warp<false>(tile, p + 2, v + BV_G, v + BV_Y, p + 1, topo, width, rng, orientation);
    } else {
        duplicate_pose_warp(tile, p + 2, aux + (base + parent) * STRIDE_POSE, dim, topo.natom);
        if (copy){
            if (tile.thread_rank() == 0) perturb(v + BV_G, topo.ntorsion, rng);
            tile.sync();
            apply_grad_update_pose_warp<false>(tile, p + 2, v + BV_G, topo, 1., v + BV_Y);
        }
    }
}

__global__ void __launch_bounds__(TILE_SIZE, UD2_MC_MIN_BLOCKS)
solve(FlexPose* archive, const FlexTopo* topos, const FixMol& fix_mol,
      const FlexParamVina* params, const FixParamVina& fix_param, FlexPose* aux,
      FlexPoseHessian* hessians, FlexForce* forces, int flags, int active, int round,
      int steps, int limit, Counts* counts, int width, int batch){
    const cg::thread_block_tile<TILE_SIZE> tile(cg::tiled_partition<TILE_SIZE>(cg::this_thread_block()));
    const int lig = blockIdx.x / active, i = blockIdx.x % active;
    const int base = lig * width, slot = base + i;
    const auto& topo = topos[lig];
    const int dim = dof_x + topo.ntorsion;
    auto* p = aux + slot * STRIDE_POSE;
    duplicate_pose_warp(tile, p, p + 2, dim, topo.natom);
    Real *h, *v;
    bfgs_state_ptrs(tile, hessians[slot].matrix, topo.natom, topo.ntorsion, flags, &h, &v);
    int remaining = limit;
    bfgs_warp<true, false, false, true>(tile, p, topo, fix_mol, params[lig], fix_param, p + 2, p + 3,
                                        v, h, forces + slot, steps, CURL_V_CU, &remaining);
    if (tile.thread_rank() == 0){
        atomicAdd(&counts->evaluations, (unsigned long long)(limit - remaining));
        if (!remaining) atomicAdd(&counts->limited, 1ULL);
        if (!isfinite(p->energy)) atomicAdd(&counts->invalid, 1ULL);
    }
    // Rotate the challengers across the full-width archive. No write
    // conflicts and no change to the downstream analytic rescoring pool size.
    const int offset = round ? (round - 1) * batch : 0;
    auto* best = archive + base + (offset + i) % width;
    if (!round || p->energy < best->energy || !isfinite(best->energy)){
        duplicate_pose_warp(tile, best, p, dim, topo.natom);
    }
}

inline void run(int nflex, FlexPose* archive, const FlexTopo* topos, const FixMol& fix_mol,
                const FlexParamVina* params, const FixParamVina& fix_param, FlexPose* aux,
                FlexPoseHessian* hessians, FlexForce* forces, curandStatePhilox4_32_10_t* states,
                int seed, const int* rng_slots, int rounds, int steps, int mode, int limit, int width){
    if (!DockParam::valid_population_width(width))
        throw std::invalid_argument("Unsupported population width");
    // 48 parent slots plus perturbed copies and fresh starts (336, 624 or 1200 solves).
    const int batch = elite + width / 2 + width / 16;
    Parents* parents = nullptr;
    Counts* counts;
    if (mode != restarts) checkCUDA(cudaMalloc(&parents, sizeof(Parents) * nflex));
    checkCUDA(cudaMalloc(&counts, sizeof(Counts)));
    checkCUDA(cudaMemset(counts, 0, sizeof(Counts)));
    const void* kernel = (const void*)solve;
    const int flags = bfgs_state_flags(kernel, "population", nflex * width, TILE_SIZE);
    const size_t dyn = kernel_state_dyn_shared_bytes(flags);
    set_carveout(kernel, "population", "UD2_CARVE", "occ32", nflex * width, TILE_SIZE, dyn);
    for (int round = 0; round <= rounds; ++round){
        const int active = round ? batch : width;
        stage<<<nflex * active, TILE_SIZE>>>(archive, topos, aux, hessians, states, seed,
                                             rng_slots, parents, round, active, width);
        checkCUDA(cudaGetLastError());
        solve<<<nflex * active, TILE_SIZE, dyn>>>(archive, topos, fix_mol, params, fix_param, aux,
                                                  hessians, forces, flags, active, round, steps, limit, counts, width, batch);
        checkCUDA(cudaGetLastError());
        if (round < rounds && parents){
            select_parents<<<nflex, reducers>>>(aux, topos, active, mode == diverse, parents, counts, width);
            checkCUDA(cudaGetLastError());
        }
    }
    Counts host{};
    checkCUDA(cudaMemcpy(&host, counts, sizeof(host), cudaMemcpyDeviceToHost));
    if (parents) checkCUDA(cudaFree(parents));
    checkCUDA(cudaFree(counts));
    spdlog::info("Population search: mode={} rounds={} solves={} evaluations={} limit={} parents={} limited={} invalid={}",
                 mode, rounds, nflex * (width + rounds * batch), host.evaluations, limit,
                 host.parents, host.limited, host.invalid);
    if (host.invalid) throw std::runtime_error("Nonfinite population search energy");
}
} // namespace population
