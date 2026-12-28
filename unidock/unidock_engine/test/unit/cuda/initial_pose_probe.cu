#include "cuda/pose_rng.cuh"
#include "myutils/errors.h"
#include "search/center_sampling.h"
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace {

__global__ void reference_center_words(uint4* out, int seed) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, threadIdx.x, 0, &state);
    (void)curand_uniform4(&state);
    out[threadIdx.x] = curand4(&state);
}

__device__ bool same(uint4 a, uint4 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

// Each warp owns one state. A private reference consumes two four-word
// draws for initialization, two words per rotor, then the next four words.
__global__ void check_initial_pose(curandStatePhilox4_32_10_t* states, int* failures,
                                   int period, int rotors) {
    const int pose = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    const int lane = threadIdx.x % warpSize;
    const int stream = period ? pose % period : pose;
    auto* state = &states[pose];
    if (!lane) curand_init(9876, stream, 0, state);
    __syncwarp();
    const uint4 words = initial_pose_words(lane, state);
    __syncwarp();
    if (lane) {
        if (!same(words, make_uint4(0, 0, 0, 0))) atomicAdd(failures, 1);
        return;
    }
    curandStatePhilox4_32_10_t reference;
    curand_init(9876, stream, 0, &reference);
    (void)curand_uniform4(&reference);
    if (!same(words, curand4(&reference))) atomicAdd(failures, 1);
    for (int i = 0; i < 2 * rotors; ++i)
        if (curand(state) != curand(&reference)) atomicAdd(failures, 1);
    if (!same(curand4(state), curand4(&reference))) atomicAdd(failures, 1);

    // A narrow axis, a singleton, a normal axis and an explicit inner box.
    using center_sampling::draw;
    if (draw(words.x, -1.5, 1.5, 2, 1) != 0 || draw(words.y, 5, 9, 2, 1) != 7
        || draw(words.z, -2.5, 2.5, 2, 1) != get_real_within_by_int(words.z, -0.5, 0.5, 2)
        || draw(words.x, -1, 2, 0, 1) != get_real_within_by_int(words.x, -1, 2, 4))
        atomicAdd(failures, 1);

    // Ordinary torsions keep the old bins. Invalid counts must never reach the modulo.
    if (draw(words.x, -PI, PI, 0, Real(0.3)) != get_real_within_by_int(words.x, -PI, PI, 22)
        || draw(words.x, -PI, PI, 0, -4) != 0
        || draw(words.x, -PI, PI, 0, Real(1e-12)) != 0)
        atomicAdd(failures, 1);
}

} // namespace

void initial_center_words_gpu(uint4* out, int count, int seed) {
    reference_center_words<<<1, count>>>(out, seed);
    checkCUDA(cudaGetLastError());
    checkCUDA(cudaDeviceSynchronize());
}

bool check_initial_pose_gpu() {
    curandStatePhilox4_32_10_t* states = nullptr;
    int* failures = nullptr;
    int count = -1;
    const auto check = [](cudaError_t status) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("CUDA initial pose probe: ") + cudaGetErrorString(status));
    };
    check(cudaMalloc(&states, 32 * sizeof(*states)));
    try {
        check(cudaMalloc(&failures, sizeof(int)));
        check(cudaMemset(failures, 0, sizeof(int)));
        for (int repeat = 0; repeat < 2; ++repeat) {
            for (int period : {0, 7}) {
                for (int rotors : {0, 3}) {
                    check_initial_pose<<<8, 128>>>(states, failures, period, rotors);
                    check(cudaGetLastError());
                }
            }
        }
        check(cudaMemcpy(&count, failures, sizeof(int), cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFree(failures);
        cudaFree(states);
        throw;
    }
    cudaFree(failures);
    cudaFree(states);
    return count == 0;
}
