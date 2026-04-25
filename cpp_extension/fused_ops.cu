/*
 * fused_ops.cu — CUDA kernel for fused ReLU + LayerNorm
 *
 * Design decisions:
 *   - One thread block per row (sequence position)
 *   - Shared memory for partial sums — avoids repeated global reads
 *   - Warp-level reduction using __shfl_down_sync for mean/variance
 *   - Coalesced memory access pattern for input/output tensors
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Warp-level reduction for sum
__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

/*
 * fused_relu_layernorm_kernel
 *
 * Grid:  (batch * seq_len) blocks — one block per row
 * Block: min(dim, 1024) threads
 *
 * Each block:
 *   1. Load row → apply ReLU → accumulate mean/var in shared memory
 *   2. Warp-reduce mean and variance
 *   3. Normalize → scale (weight) + shift (bias) → write output
 */
template <typename scalar_t>
__global__ void fused_relu_layernorm_kernel(
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ bias,
    scalar_t*       __restrict__ output,
    int             dim,
    float           eps
) {
    extern __shared__ float smem[];  // [dim] floats for activated values

    int row    = blockIdx.x;
    int tid    = threadIdx.x;
    int stride = blockDim.x;

    const scalar_t* row_in  = input  + row * dim;
    scalar_t*       row_out = output + row * dim;

    // ── Step 1: ReLU + accumulate sum into shared memory ──────────────────
    float sum = 0.0f;
    for (int i = tid; i < dim; i += stride) {
        float val = (float)row_in[i];
        val = (val > 0.0f) ? val : 0.0f;  // ReLU
        smem[i] = val;
        sum += val;
    }
    __syncthreads();

    // ── Step 2: Block-level reduction for mean ─────────────────────────────
    // Warp reduce
    sum = warp_reduce_sum(sum);
    // Cross-warp reduce via shared memory
    __shared__ float warp_sums[32];
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    if (lane_id == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = (tid < (blockDim.x / 32)) ? warp_sums[tid] : 0.0f;
        sum = warp_reduce_sum(sum);
    }
    __shared__ float mean_shared;
    if (tid == 0) mean_shared = sum / (float)dim;
    __syncthreads();
    float mean = mean_shared;

    // ── Step 3: Variance ───────────────────────────────────────────────────
    float var_sum = 0.0f;
    for (int i = tid; i < dim; i += stride) {
        float diff = smem[i] - mean;
        var_sum += diff * diff;
    }
    var_sum = warp_reduce_sum(var_sum);
    if (lane_id == 0) warp_sums[warp_id] = var_sum;
    __syncthreads();
    if (tid < 32) {
        var_sum = (tid < (blockDim.x / 32)) ? warp_sums[tid] : 0.0f;
        var_sum = warp_reduce_sum(var_sum);
    }
    __shared__ float rstd_shared;
    if (tid == 0) rstd_shared = rsqrtf(var_sum / (float)dim + eps);
    __syncthreads();
    float rstd = rstd_shared;

    // ── Step 4: Normalize + affine transform → write output ───────────────
    for (int i = tid; i < dim; i += stride) {
        float norm = (smem[i] - mean) * rstd;
        row_out[i] = (scalar_t)(norm * (float)weight[i] + (float)bias[i]);
    }
}

// Launcher called from fused_ops.cpp
torch::Tensor fused_relu_layernorm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps
) {
    auto output = torch::empty_like(input);

    int num_rows = input.numel() / input.size(-1);
    int dim      = input.size(-1);

    int threads = std::min(dim, 1024);
    // Round up to nearest warp
    threads = ((threads + 31) / 32) * 32;

    size_t smem_bytes = dim * sizeof(float);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(input.scalar_type(), "fused_relu_layernorm_cuda", ([&] {
        fused_relu_layernorm_kernel<scalar_t><<<num_rows, threads, smem_bytes>>>(
            input.data_ptr<scalar_t>(),
            weight.data_ptr<scalar_t>(),
            bias.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            dim,
            (float)eps
        );
    }));

    return output;
}
