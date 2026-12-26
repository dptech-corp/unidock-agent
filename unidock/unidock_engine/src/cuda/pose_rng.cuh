#pragma once

#include <curand_kernel.h>

// One Philox state per pose. Keep both four-word draws, even for a fixed
// root, so torsions and subsequent mutations start at the same offset.
__device__ __forceinline__ uint4 initial_pose_words(unsigned int rank, curandStatePhilox4_32_10_t* state) {
    if (rank != 0) return make_uint4(0, 0, 0, 0);
    (void)curand_uniform4(state);
    return curand4(state);
}
