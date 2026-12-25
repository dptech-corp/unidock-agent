#include "cuda/bfgs.cuh"

// Use the same tile and GRID/PREFETCH specialization as the screening MC kernel.
// The test builds maps for a nonpolar receptor, so there is no explicit polar pass.
static __global__ void screening_probe_kernel(FlexPose pose, const FlexParamVina* param,
                                               int natom, const int* words, Real* out){
    const AlignedTile tile(cg::tiled_partition<TILE_SIZE>(cg::this_thread_block()));
    FlexTopo topo{};
    topo.natom = natom;
    FlexParamVina p = *param;
    p.intra_screen = words;
    const Real energy = cal_e_f_warp<true, true>(tile, &pose, topo, FixMol{}, p, FixParamVina{}, out + 1);
    if (tile.thread_rank() == 0) out[0] = energy;
}

// Return the energy followed by every Cartesian derivative, before projection onto torsions.
std::vector<Real> screening_probe_gpu(const std::vector<Real>& coords, const FlexParamVina& param,
                                      const int* words){
    const int natom = int(coords.size() / 3);
    FlexPose x{};
    checkCUDA(cudaMalloc(&x.coords, coords.size() * sizeof(Real)));
    checkCUDA(cudaMemcpy(x.coords, coords.data(), coords.size() * sizeof(Real), cudaMemcpyHostToDevice));
    auto* p = alloccp_FlexParamVina_gpu(param, natom);
    int* packed = nullptr;
    if (words){
        const size_t bytes = 2 * param.npair_intra * sizeof(int);
        checkCUDA(cudaMalloc(&packed, bytes));
        checkCUDA(cudaMemcpy(packed, words, bytes, cudaMemcpyHostToDevice));
    }
    std::vector<Real> result(1 + 3 * natom);
    Real* out;
    checkCUDA(cudaMalloc(&out, result.size() * sizeof(Real)));
    set_kernel_max_natom(natom);
    screening_probe_kernel<<<1, TILE_SIZE, kernel_dyn_shared_bytes()>>>(x, p, natom, packed, out);
    checkCUDA(cudaGetLastError());
    checkCUDA(cudaMemcpy(result.data(), out, result.size() * sizeof(Real), cudaMemcpyDeviceToHost));
    checkCUDA(cudaFree(out));
    if (packed) checkCUDA(cudaFree(packed));
    free_FlexParamVina_gpu(p);
    checkCUDA(cudaFree(x.coords));
    return result;
}
