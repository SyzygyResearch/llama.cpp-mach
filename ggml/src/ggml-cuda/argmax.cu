#include <algorithm>
#include <cstdint>
#include <cstring>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

struct argmax_mask_params {
    int32_t n;
    int32_t ids[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1];
};

static_assert(sizeof(argmax_mask_params) == GGML_MAX_OP_PARAMS);

static __device__ __forceinline__ bool argmax_is_masked(const argmax_mask_params & mask, const int col) {
    for (int i = 0; i < mask.n; ++i) {
        if (col == mask.ids[i]) {
            return true;
        }
    }
    return false;
}

// keeps the larger value, equal values keep the lower column, NaN is never taken
static __device__ __forceinline__ void argmax_take(float & maxval, int & argmax, const float val, const int col) {
    if (val > maxval || (val == maxval && (unsigned) col < (unsigned) argmax)) {
        maxval = val;
        argmax = col;
    }
}

// on return thread 0 holds the result of the block
static __device__ __forceinline__ void argmax_block_reduce(float & maxval, int & argmax) {
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        argmax_take(maxval, argmax, ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE), ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE));
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            maxval = -INFINITY;
            argmax = -1;
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                argmax_take(maxval, argmax, ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE), ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE));
            }
        }
    }
}

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols, const argmax_mask_params mask) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        if (!argmax_is_masked(mask, col)) {
            argmax_take(maxval, argmax, rowx[col], col);
        }
    }

    argmax_block_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        dst[row] = argmax;
    }
}

// long rows: every block reduces a part of the row, then one block per row reduces the parts
#define ARGMAX_SPLIT_BLOCK_SIZE 256
#define ARGMAX_SPLIT_ITEMS      16
#define ARGMAX_SPLIT_MIN_PARTS  4

static __global__ void argmax_f32_part(
        const float * __restrict__ x, float * __restrict__ part_max, int * __restrict__ part_arg, const int64_t ncols,
        const argmax_mask_params mask) {
    const int64_t row = blockIdx.x;
    const int part = blockIdx.y;
    const int col_begin = part * ARGMAX_SPLIT_BLOCK_SIZE * ARGMAX_SPLIT_ITEMS + threadIdx.x;
    const float * rowx = x + row * ncols;

    float val[ARGMAX_SPLIT_ITEMS];
#pragma unroll
    for (int i = 0; i < ARGMAX_SPLIT_ITEMS; ++i) {
        const int col = col_begin + i * ARGMAX_SPLIT_BLOCK_SIZE;
        val[i] = col < ncols ? rowx[col] : -INFINITY;
    }

    float maxval = -INFINITY;
    int   argmax = -1;
#pragma unroll
    for (int i = 0; i < ARGMAX_SPLIT_ITEMS; ++i) {
        const int col = col_begin + i * ARGMAX_SPLIT_BLOCK_SIZE;
        if (col < ncols && !argmax_is_masked(mask, col)) {
            argmax_take(maxval, argmax, val[i], col);
        }
    }

    argmax_block_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        part_max[row * gridDim.y + part] = maxval;
        part_arg[row * gridDim.y + part] = argmax;
    }
}

static __global__ void argmax_f32_merge(
        const float * __restrict__ part_max, const int * __restrict__ part_arg, int32_t * __restrict__ dst, const int nparts) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    for (int part = threadIdx.x; part < nparts; part += blockDim.x) {
        argmax_take(maxval, argmax, part_max[row * nparts + part], part_arg[row * nparts + part]);
    }

    argmax_block_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    argmax_mask_params mask = {};
    if (dst->op == GGML_OP_ARGMAX_MASKED) {
        std::memcpy(&mask, dst->op_params, sizeof(mask));
        GGML_ASSERT(mask.n >= 0 && mask.n <= (int32_t) (GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1));
    }

    constexpr int part_cols = ARGMAX_SPLIT_BLOCK_SIZE * ARGMAX_SPLIT_ITEMS;
    const int64_t nparts = (ne00 + part_cols - 1) / part_cols;
    if (nparts >= ARGMAX_SPLIT_MIN_PARTS && nparts <= 65535) {
        ggml_cuda_pool_alloc<float> part_max(ctx.pool(), nrows * nparts);
        ggml_cuda_pool_alloc<int>   part_arg(ctx.pool(), nrows * nparts);
        argmax_f32_part<<<dim3(nrows, nparts), ARGMAX_SPLIT_BLOCK_SIZE, 0, stream>>>(src0_d, part_max.get(), part_arg.get(), ne00, mask);
        const int merge_threads = std::min<int64_t>(1024, (nparts + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
        argmax_f32_merge<<<nrows, merge_threads, 0, stream>>>(part_max.get(), part_arg.get(), dst_d, nparts);
        return;
    }

    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    argmax_f32<<<nrows, num_threads, 0, stream>>>(src0_d, dst_d, ne00, mask);
}
