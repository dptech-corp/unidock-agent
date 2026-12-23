#include "cuda/bfgs.cuh"
#include "metric_probe.h"

namespace {

template<class Tile>
__device__ void snapshot(const Tile& tile, Real* output, const Real* input, int n, int stride = 1){
    for (int i = tile.thread_rank(); i < n; i += tile.num_threads())
        output[i] = input[i * stride];
    tile.sync();
}

// Use the production interleaved vectors and H allocation, including mixed shared/global layouts.
__global__ void probe_kernel(const FlexPose* pose, const FlexTopo* topo, int mode, Real lambda,
                             int flags, Real* state, Real* io, Real alpha){
    const auto tile = cg::tiled_partition<TILE_SIZE>(cg::this_thread_block());
    const int d = dof_g + topo->ntorsion, n = d * (d + 1) / 2;
    Real *v, *h;
    bfgs_state_ptrs(tile, state, topo->natom, topo->ntorsion, flags, &h, &v);
    Real *g = v + BV_G, *p = v + BV_P, *y = v + BV_Y, *mhy = v + BV_MHY;
    for (int i = tile.thread_rank(); i < d; i += tile.num_threads()){
        g[i * STRIDE_G] = io[i];
        y[i * STRIDE_G] = io[d+i];
        v[BV_G_NEW + i * STRIDE_G] = io[i] + io[d+i];
    }
    tile.sync();
    init_tri_mat_warp(tile, h, d, 0);
    set_tri_mat_diagonal_warp(tile, h, d, 1);
    bool ok = false;
    switch (mode){
        case 1: ok = dof_metric::initialize_coupled<1>(tile, pose, *topo, h, lambda); break;
        case 2: ok = dof_metric::initialize_coupled<2>(tile, pose, *topo, h, lambda); break;
        case 3: ok = dof_metric::initialize_coupled<3>(tile, pose, *topo, h, lambda); break;
        case 4: ok = dof_metric::initialize_coupled<4>(tile, pose, *topo, h, lambda); break;
    }
    const unsigned valid = tile.ballot(ok);
    if (tile.thread_rank() == 0) io[2*d+3*n] = __popc(valid);
    if (valid != 0xffffffffu) return;

    Real* packed = io + 2*d;
    snapshot(tile, packed, h, n);
    minus_mat_vec_product_warp(tile, p, h, g, d);
    snapshot(tile, io, p, d, STRIDE_G);
    const Real sy = alpha * g_dot_product_warp(tile, y, p, d);
    dof_metric::rescale_coupled(tile, h, y, d, sy, mhy);
    snapshot(tile, packed+n, h, n);
    bfgs_update_hessian_warp(tile, h, d, p, y, mhy, alpha);
    snapshot(tile, packed+2*n, h, n);
    minus_mat_vec_product_warp(tile, p, h, v+BV_G_NEW, d);
    snapshot(tile, io+d, p, d, STRIDE_G);
}

} // namespace

MetricProbe probe_metric_gpu(const FlexPose& pose, const FlexTopo& topo, int mode, Real lambda,
                             int flags, const std::vector<Real>& gradient,
                             const std::vector<Real>& delta, Real alpha){
    const int d = dof_g + topo.ntorsion, n = d * (d + 1) / 2;
    const int dx = dof_x + topo.ntorsion;
    const size_t shared = (topo.natom <= KERNEL_SHARED_FORCE_MAX_ATOMS ? 3*topo.natom : 0)
                        + ((flags & BFGS_STATE_V_SHARED) ? STRIDE_G*d : 0)
                        + ((flags & BFGS_STATE_H_SHARED) ? n : 0);
    std::vector<Real> io(2*d+3*n+1);
    const size_t bytes = io.size() * sizeof(Real);
    std::copy(gradient.begin(), gradient.end(), io.begin());
    std::copy(delta.begin(), delta.end(), io.begin()+d);
    auto* x = alloccp_FlexPose_gpu(pose, topo.natom, topo.ntorsion);
    auto* t = alloccp_FlexTopo_gpu(topo);
    Real *state, *out;
    checkCUDA(cudaMalloc(&state, sizeof(Real)*(dx*(dx+1)/2 + STRIDE_G*d)));
    checkCUDA(cudaMalloc(&out, bytes));
    checkCUDA(cudaMemcpy(out, io.data(), bytes, cudaMemcpyHostToDevice));
    probe_kernel<<<1, TILE_SIZE, shared*sizeof(Real)>>>(x, t, mode, lambda, flags, state, out, alpha);
    checkCUDA(cudaGetLastError());
    checkCUDA(cudaMemcpy(io.data(), out, bytes, cudaMemcpyDeviceToHost));
    checkCUDA(cudaFree(out));
    checkCUDA(cudaFree(state));
    free_FlexTopo_gpu(t);
    free_FlexPose_gpu(x);
    auto a = io.begin(), h = a + 2*d;
    return {int(io.back()), {h, h+n}, {h+n, h+2*n}, {h+2*n, h+3*n}, {a, a+d}, {a+d, h}};
}
