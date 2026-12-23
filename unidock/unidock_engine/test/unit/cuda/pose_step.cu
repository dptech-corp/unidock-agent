#include "cuda/bfgs.cuh"

// Exercise the same update as the BFGS line search, with a prescribed step.
static __global__ void pose_step_kernel(FlexPose* pose, const FlexTopo* topo, const FlexPoseGradient* step, Real alpha){
    auto tile = cg::tiled_partition<TILE_SIZE>(cg::this_thread_block());
    extern __shared__ Real p[];
    for (int i = tile.thread_rank(); i < dof_g + topo->ntorsion; i += tile.num_threads())
        p[i * STRIDE_G] = grad_index_read(step, i);
    tile.sync();
    apply_grad_update_pose_warp(tile, pose, p, *topo, alpha, p + BV_Y);
}

void pose_step_gpu(FlexPose& pose, const FlexTopo& topo, const FlexPoseGradient& step, Real alpha){
    FlexPose* device = alloccp_FlexPose_gpu(pose, topo.natom, topo.ntorsion);
    FlexTopo* topology = alloccp_FlexTopo_gpu(topo);
    FlexPoseGradient* direction = alloccp_FlexPoseGradient_gpu(step, topo.ntorsion);
    const size_t bytes = (dof_g + topo.ntorsion) * STRIDE_G * sizeof(Real);
    pose_step_kernel<<<1, TILE_SIZE, bytes>>>(device, topology, direction, alpha);
    checkCUDA(cudaGetLastError());
    freecp_FlexPose_gpu(device, &pose, topo.natom, topo.ntorsion);
    free_FlexTopo_gpu(topology);
    free_FlexPoseGradient_gpu(direction);
}
