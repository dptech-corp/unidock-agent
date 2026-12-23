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

// Replay the line-search copy/update sequence. Keep a single flag across trials
// to catch a stale reset after a shorter step becomes feasible.
template<bool CheckBox, bool TrackReset = false>
static __global__ void box_trials_kernel(const FlexPose* start, FlexPose* trial, const FlexTopo* topo,
                                         const FlexPoseGradient* step, int* votes, int trials){
    auto tile = cg::tiled_partition<TILE_SIZE>(cg::this_thread_block());
    extern __shared__ Real p[];
    for (int i=tile.thread_rank(); i<dof_g+topo->ntorsion; i+=tile.num_threads())
        p[i*STRIDE_G] = grad_index_read(step,i);
    tile.sync();
    Real alpha = 1;
    bool reset_on_lane0 = true;
    for (int i=0; i<trials; ++i){
        duplicate_pose_warp(tile,trial,start,dof_x+topo->ntorsion,topo->natom);
        const bool ok = apply_grad_update_pose_warp<false,false,CheckBox>(
            tile,trial,p,*topo,alpha,p+BV_Y,nullptr,TrackReset ? &reset_on_lane0 : nullptr);
        const unsigned mask = tile.ballot(ok);
        if (tile.thread_rank() == 0){
            votes[i] = __popc(mask);
            if constexpr (TrackReset) votes[trials+i] = reset_on_lane0;
        }
        alpha *= LINE_SEARCH_MULTIPLIER;
    }
}

void box_trials_gpu(FlexPose& pose, const FlexTopo& topo, const FlexPoseGradient& step,
                    bool check_box, int* votes, int trials, int* resets){
    FlexPose* start = alloccp_FlexPose_gpu(pose, topo.natom, topo.ntorsion);
    FlexPose* trial = alloccp_FlexPose_gpu(pose, topo.natom, topo.ntorsion);
    FlexTopo* topology = alloccp_FlexTopo_gpu(topo);
    FlexPoseGradient* direction = alloccp_FlexPoseGradient_gpu(step, topo.ntorsion);
    int* counts;
    checkCUDA(cudaMalloc(&counts, (resets ? 2 : 1)*trials*sizeof(int)));
    const size_t bytes = (dof_g + topo.ntorsion) * STRIDE_G * sizeof(Real);
    if (resets)
        box_trials_kernel<false,true><<<1, TILE_SIZE, bytes>>>(start,trial,topology,direction,counts,trials);
    else if (check_box)
        box_trials_kernel<true><<<1, TILE_SIZE, bytes>>>(start,trial,topology,direction,counts,trials);
    else
        box_trials_kernel<false><<<1, TILE_SIZE, bytes>>>(start,trial,topology,direction,counts,trials);
    checkCUDA(cudaGetLastError());
    checkCUDA(cudaMemcpy(votes, counts, trials*sizeof(int), cudaMemcpyDeviceToHost));
    if (resets) checkCUDA(cudaMemcpy(resets, counts+trials, trials*sizeof(int), cudaMemcpyDeviceToHost));
    checkCUDA(cudaFree(counts));
    freecp_FlexPose_gpu(trial, &pose, topo.natom, topo.ntorsion);
    free_FlexPose_gpu(start);
    free_FlexTopo_gpu(topology);
    free_FlexPoseGradient_gpu(direction);
}
