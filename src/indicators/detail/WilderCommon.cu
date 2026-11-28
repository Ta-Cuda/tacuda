/* ======================================================================== */
/*  TaCuda | GPU-accelerated technical analysis | https://tacuda.com        */
/*  Copyright (c) 2024-2026 Paul Deecalov <paul@deecalov.com>               */
/*  SPDX-License-Identifier: Apache-2.0                                     */
/* ======================================================================== */
#include <indicators/detail/WilderCommon.cuh>
#include <utils/CudaUtils.h>
#include <utils/DeviceBufferPool.h>
#include <utils/AffineScan.cuh>
#include <algorithm>

namespace tacuda::detail {
namespace {

using WilderPair = tacuda::detail::AffineTransform1<float>;
using WilderCompose = tacuda::detail::AffineCompose1<float>;

// Compute SUM seed for DM smoothing: SUM(input[1..period-1])
__global__ void computeDMSumSeedKernel(const float* __restrict__ input,
                                        float* __restrict__ seed,
                                        int period) {
    float sum = 0.0f;
    for (int i = 1; i < period; ++i) {
        sum += input[i];
    }
    *seed = sum;
}

// Prepare transforms for DM smoothing starting from index 'period'.
// The affine recursion is: y[i] = k * y[i-1] + input[i]   (NO alpha scaling!)
__global__ void dmPrepKernel(const float* __restrict__ input,
                              WilderPair* __restrict__ trans,
                              float k,
                              int period,
                              int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x + period;
    if (idx < size) {
        trans[idx - period] = {k, input[idx]};   // b = input[idx], NOT alpha*input[idx]
    }
}

// Finalize DM smoothing output.
// seed is at index (period-1), transforms start from index period.
__global__ void dmFinalizeKernel(const WilderPair* __restrict__ trans,
                                  float* __restrict__ output,
                                  const float* __restrict__ seed,
                                  int period,
                                  int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float seedVal = *seed;
    if (idx < period - 1) {
        // NaN (already set by caller)
    } else if (idx == period - 1) {
        output[idx] = seedVal;
    } else if (idx < size) {
        auto t = trans[idx - period];
        output[idx] = t.A * seedVal + t.b;
    }
}

} // namespace

void computeDMSmoothing(const float* input,
                        float* output,
                        int size,
                        int period,
                        cudaStream_t stream) {
    if (size <= 0 || period <= 0 || period > size) {
        return;
    }

    float k = static_cast<float>(period - 1) / static_cast<float>(period);

    // Compute SUM seed
    auto seedBuffer = acquireDeviceBufferAsync<float>(1, stream);
    computeDMSumSeedKernel<<<1, 1, 0, stream>>>(input, seedBuffer.get(), period);
    CUDA_CHECK(cudaGetLastError());

    // Build transforms for indices [period, size)
    int transSize = std::max(0, size - period);
    auto trans = acquireDeviceBufferAsync<WilderPair>(static_cast<size_t>(transSize), stream);

    dim3 block = defaultBlock();
    dim3 grid = defaultGrid(size);

    dmPrepKernel<<<grid, block, 0, stream>>>(input, trans.get(), k, period, size);
    CUDA_CHECK(cudaGetLastError());

    // Parallel prefix scan
    if (transSize > 0) {
        tacuda::detail::affine_inclusive_scan<WilderPair, WilderCompose>(
            trans.get(), trans.get(), transSize, stream);
    }

    // Finalize output
    dmFinalizeKernel<<<grid, block, 0, stream>>>(trans.get(), output, seedBuffer.get(), period, size);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace tacuda::detail

