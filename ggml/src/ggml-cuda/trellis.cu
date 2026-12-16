#include "trellis.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "inkling2.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "internal-ops.cuh"

#include <mma.h>

#define TRELLIS_ROT_THREADS 256
#define TRELLIS_MM_TILES    8   // tiles of a strip in flight per block, 16 threads (one per row) each
#define TRELLIS_MAX_ROT     6144

// rows of the radix-12 and radix-20 Hadamard factors, bit j set = +1 (same as the CPU implementation)
#define TRELLIS_H12_ROWS \
    0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45, 0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5
#define TRELLIS_H20_ROWS \
    0xffffd, 0x55554, 0x0c3f7, 0xa6951, 0x30cdf, 0x9a645, 0xc307f, 0x69a15, 0x0fd0f, 0xa54a5, \
    0x33733, 0x99199, 0xc1fc3, 0x68569, 0xf430f, 0x529a5, 0xdcc33, 0x46699, 0x7f0c3, 0x15a69

static __constant__ uint32_t trellis_h12[12] = { TRELLIS_H12_ROWS };
static __constant__ uint32_t trellis_h20[20] = { TRELLIS_H20_ROWS };

// GGML_TRELLIS_KIND_VHASH: the high halves of two products of a state, one byte per weight
static __device__ __forceinline__ uint32_t trellis_vhash(uint32_t s, const uint32_t a0, const uint32_t a1) {
    return __byte_perm(s*a0, s*a1, 0x7632);
}

static __device__ __forceinline__ float trellis_sign(const uint8_t * bits, int i) {
    return (bits[i >> 3] >> (7 - (i & 7))) & 1 ? 1.0f : -1.0f;
}

static __device__ __forceinline__ float trellis_e4m3(uint8_t x) {
    const uint32_t ax = x & 0x7F;
    if (ax == 0x7F) {
        return NAN;
    }
    const uint32_t e = ax >> 3;
    const uint32_t mt = ax & 7;
    const float v = e == 0 ? (float) mt * (1.0f/512.0f) : __uint_as_float(((e + 120) << 23) | (mt << 20));
    return x & 0x80 ? -v : v;
}

// orthonormal Walsh-Hadamard transform of every block of L values of x[0 .. total) in shared memory (tmp holds total values), by all threads of the block
static __device__ void trellis_fwht_smem(float * x, float * tmp, const int total, const int L) {
    const int radix = L % 12 == 0 ? 12 : L % 20 == 0 ? 20 : 1;
    const int p2    = L / radix;
    const int lp = __ffs(p2) - 2;  // log2(p2/2)
    for (int h = 1; h < p2; h *= 2) {
        for (int j = threadIdx.x; j < total/2; j += blockDim.x) {
            const int r  = j >> lp;
            const int q  = j & (p2/2 - 1);
            const int lo = q & (h - 1);
            const int i  = r*p2 + ((q - lo) << 1) + lo;
            const float a = x[i];
            const float b = x[i + h];
            x[i]     = a + b;
            x[i + h] = a - b;
        }
        __syncthreads();
    }
    const float s = 1.0f/sqrtf((float) L);
    if (radix > 1) {
        const uint32_t * H = radix == 12 ? trellis_h12 : trellis_h20;
        for (int o = threadIdx.x; o < total; o += blockDim.x) {
            const int base = (o / L)*L;
            const int a    = (o - base) / p2;
            const int k    = (o - base) % p2;
            const uint32_t row = H[a];
            float acc = 0.0f;
            for (int c = 0; c < radix; ++c) {
                const float v = x[base + c*p2 + k];
                acc += (row >> c) & 1 ? v : -v;
            }
            tmp[o] = acc*s;
        }
        __syncthreads();
        for (int o = threadIdx.x; o < total; o += blockDim.x) {
            x[o] = tmp[o];
        }
    } else {
        for (int o = threadIdx.x; o < total; o += blockDim.x) {
            x[o] *= s;
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ int trellis_expert(const int32_t * ids, int slot, int n_used, int64_t s0, int64_t s1) {
    return ids ? ids[(slot % n_used)*s0 + (slot / n_used)*s1] : 0;
}

// L1 prefetch of line t of the 128-byte lines that [p, p + nbytes) touches; returns 0 from an asm without side effects, for a load to depend on
static __device__ __forceinline__ int trellis_prefetch_l1(const void * p, const int nbytes, const int t) {
    int z = 0;
    asm("{\n\t.reg .pred q;\n\t.reg .b64 a, e;\n\tand.b64 a, %1, -128;\n\tadd.s64 a, a, %3;\n\tadd.s64 e, %1, %2;\n\t"
        "setp.lt.u64 q, a, e;\n\t@q prefetch.global.L1 [a];\n\tmov.u32 %0, 0;\n\t}"
        : "=r"(z) : "l"(p), "l"((int64_t) nbytes), "l"((int64_t) t*128));
    return z;
}

// rows of the radix factors as constants, so that the unrolled radix step is plain adds and subtracts
template <int RADIX>
static __device__ __forceinline__ uint32_t trellis_hrow(const int a) {
    constexpr uint32_t h12[12] = { TRELLIS_H12_ROWS };
    constexpr uint32_t h20[20] = { TRELLIS_H20_ROWS };
    return RADIX == 12 ? h12[a] : RADIX == 20 ? h20[a] : 1u;
}

// the epilogue of the output phase (a group's dense member at one token, or the MoE combine): its operands are staged in shared memory while the values are summed and rotated, since a load after a store to out could alias it
// trellis_epi_ops is the layout of the staging area, in floats, each part a multiple of 4
struct trellis_epi_ops {
    int w;     // the conv weights of the block's channels, [L, K] as cw
    int x;     // their past, [L, K - 1]
    int d;     // the taps of the heads the block overlaps, [heads, K]
    int res;   // [L]
    int gate;  // [L]
    int rw;    // the row weight of each channel, [L]
    int n;
};

static __host__ __device__ __forceinline__ trellis_epi_ops trellis_epi_ops_layout(const ggml_cuda_trellis_epi & e, const int L) {
    trellis_epi_ops o;
    int n = 0;
    o.w    = n; n += e.K ? GGML_PAD(L*e.K, 4) : 0;
    o.x    = n; n += e.K ? GGML_PAD(L*(e.K - 1), 4) : 0;
    o.d    = n; n += e.K && e.dyn ? GGML_PAD(((L - 1)/e.dyn_hs + 2)*e.K, 4) : 0;
    o.res  = n; n += e.K && e.res ? L : 0;
    o.gate = n; n += e.gate ? L : 0;
    o.rw   = n; n += e.rlen && e.rw ? L : 0;
    o.n    = n;
    return o;
}

// one float from global to shared memory without waiting (cp.async where available)
static __device__ __forceinline__ void trellis_stage_one(float * dst, const float * src) {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(ggml_cuda_cvta_generic_to_shared(dst)), "l"(src));
#else
    *dst = *src;
#endif // CP_ASYNC_AVAILABLE
}

// n floats from global to shared memory by threads 0 .. nthr - 1 of the block, without waiting
static __device__ __forceinline__ void trellis_stage_copy(float * dst, const float * src, const int n, const int nthr) {
    int k0 = 0;
#ifdef CP_ASYNC_AVAILABLE
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
        k0 = n & ~3;
        for (int k = 4*threadIdx.x; k < k0; k += 4*nthr) {
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst + k), src + k);
        }
    }
#endif // CP_ASYNC_AVAILABLE
    for (int k = k0 + threadIdx.x; k < n; k += nthr) {
        trellis_stage_one(dst + k, src + k);
    }
}

// wait for the staged operands of every thread of the block
static __device__ __forceinline__ void trellis_stage_wait() {
#ifdef CP_ASYNC_AVAILABLE
    cp_async_wait_all();
#endif // CP_ASYNC_AVAILABLE
    __syncthreads();
}

// stage the epilogue's operands of the L channels from j0 at ops (trellis_epi_ops_layout), by threads 0 .. nthr - 1 of the block
static __device__ __forceinline__ void trellis_epi_stage(const ggml_cuda_trellis_epi & e, float * ops, const trellis_epi_ops & lo,
        const int j0, const int L, const int nthr) {
    if (e.K) {
        const int K = e.K;
        trellis_stage_copy(ops + lo.w, e.cw + (int64_t) j0*K, L*K, nthr);
        if (e.past_s1 == K - 1) {
            trellis_stage_copy(ops + lo.x, e.past + (int64_t) j0*(K - 1), L*(K - 1), nthr);
        } else {
            for (int k = threadIdx.x; k < L*(K - 1); k += nthr) {
                trellis_stage_one(ops + lo.x + k, e.past + (j0 + k/(K - 1))*e.past_s1 + k % (K - 1));
            }
        }
        if (e.dyn) {
            const int h0 = j0/e.dyn_hs;
            const int h1 = (j0 + L - 1)/e.dyn_hs;
            trellis_stage_copy(ops + lo.d, e.dyn + (int64_t) h0*K, (h1 - h0 + 1)*K, nthr);
        }
        if (e.res) {
            trellis_stage_copy(ops + lo.res, e.res + j0, L, nthr);
        }
    }
    if (e.gate) {
        trellis_stage_copy(ops + lo.gate, e.gate + j0, L, nthr);
    }
    if (e.rlen && e.rw) {
        const int r0 = (int) (j0 % e.rw_n);
        if (r0 + L <= e.rw_n) {
            trellis_stage_copy(ops + lo.rw, e.rw + r0, L, nthr);
        } else {
            for (int k = threadIdx.x; k < L; k += nthr) {
                trellis_stage_one(ops + lo.rw + k, e.rw + (j0 + k) % e.rw_n);
            }
        }
    }
}

// the elementwise ops of the epilogue on value o of channel j0 + cc, from the staged operands: the conv (which also stores the channel's new past) and the gate, in the operation order of short_conv_f32 and the SIGMOID and MUL nodes
static __device__ __forceinline__ float trellis_epi_elem(const ggml_cuda_trellis_epi & e, const float * ops,
        const trellis_epi_ops & lo, const int j0, const int cc, float o) {
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;
    const int c = j0 + cc;

    if (e.K) {
        const int K = e.K;

        // x[M - K + k] is column k of [past; o], the weights right-aligned with zeros in front
        const float * sw = ops + lo.w + cc*K;
        const float * sx = ops + lo.x + cc*(K - 1);
        float w[M];
        float x[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            w[m] = m >= M - K ? sw[m - (M - K)] : 0.0f;
        }
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = m - (M - K);
            x[m] = j < 0 ? 0.0f : sx[j];
        }
        x[M - 1] = o;

        float y = 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            y += x[m]*w[m];
        }
        if (e.dyn) {
            const float * d = ops + lo.d + (c/e.dyn_hs - j0/e.dyn_hs)*K;
#pragma unroll
            for (int lag = 0; lag < M; ++lag) {
                if (lag < K) {
                    y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                }
            }
        }
        o = e.cscale*__fadd_rn(x[M - 1], y) + e.cbias;
        if (e.res) {
            o = __fadd_rn(ops[lo.res + cc], o);
        }

        // the past was staged, so the state may be the past itself
        float * st = e.state + c*e.state_ch_s;
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            if (m >= M - K) {
                st[m - (M - K)] = x[m + 1];
            }
        }
    }
    if (e.gate) {
        o = __fmul_rn(ops[lo.gate + cc], 1.0f/(1.0f + expf(-o)));
    }
    return o;
}

// the KV cache row of the folded SET_ROWS, read before the epilogue's first store (out may alias kv_idx as far as the compiler knows)
static __device__ __forceinline__ int64_t trellis_epi_kv_row(const ggml_cuda_trellis_epi & e) {
    return !e.kv ? 0 : e.kv_idx32 ? (int64_t) *(const int32_t *) e.kv_idx : *(const int64_t *) e.kv_idx;
}

// a final value of the dense epilogue: out[c], and the same value in the KV cache row with set_rows' conversion
static __device__ __forceinline__ void trellis_epi_store(const ggml_cuda_trellis_epi & e, const int c, const float v,
        const int64_t row) {
    e.out[c] = v;
    if (e.kv) {
        char * d = (char *) e.kv + row*e.kv_nb1;
        if (e.kv_type == GGML_TYPE_F16) {
            ((half *) d)[c] = ggml_cuda_cast<half>(v);
        } else if (e.kv_type == GGML_TYPE_BF16) {
            ((nv_bfloat16 *) d)[c] = ggml_cuda_cast<nv_bfloat16>(v);
        } else {
            ((float *) d)[c] = v;
        }
    }
}

// The one-warp reduction in l2_clip_f32 and rms_norm_f32. For longer
// rows, each lane first sums its squares in increasing column order.
template <int WIDTH = 0>
static __device__ __forceinline__ float trellis_epi_norm(const ggml_cuda_trellis_epi & e, const float * sv,
        const int cc, const float v, const float fc) {
    const int rlen = WIDTH ? WIDTH : e.rlen;
    float sum = 0.0f;
    if (rlen <= WARP_SIZE) {
        sum += v*v;
    } else {
        const float * row = sv + (cc/rlen)*rlen + threadIdx.x % WARP_SIZE;
        for (int col = 0; col < rlen; col += WARP_SIZE) {
            sum += row[col]*row[col];
        }
    }
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        if (offset < rlen) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset, WARP_SIZE);
        }
    }
    if (e.rop == GGML_CUDA_TRELLIS_EPI_L2_CLIP) {
        const float s = rsqrtf(fmaxf(sum, e.eps*e.eps));
        const float y = e.rscale*(s*v) + e.rbias;
        return e.f ? y*fc : y;
    }
    return rsqrtf(sum/rlen + e.eps)*v;
}

// the dense epilogue: value i of thread t is channel j0 + i*T + t, so a row of rlen channels (T % rlen == 0) is value i of rlen consecutive threads, summed by shuffles in the order of l2_clip_f32's one-warp rows
// With one value per thread the elementwise step consumes it directly from a register.
// Stage the operands and wait for all reads of src before storing a possibly aliased output.
template <int R>
static __device__ __forceinline__ void trellis_epi_apply(const ggml_cuda_trellis_epi & e, const float (&v)[R],
        const int j0, const int T, const int t, float * sv, const float * ops, const trellis_epi_ops & lo) {
    const float   fc     = e.rlen && e.f ? *e.f : 1.0f;
    const int64_t kv_row = trellis_epi_kv_row(e);
    if constexpr (R > 1) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            sv[i*T + t] = v[i];
        }
    }
    trellis_stage_wait();

    const int rlen = e.rlen;
#pragma unroll 1
    for (int i = 0; i < R; ++i) {
        const int   cc = i*T + t;
        const float o  = trellis_epi_elem(e, ops, lo, j0, cc, R == 1 ? v[0] : sv[cc]);
        if (rlen == 0) {
            trellis_epi_store(e, j0 + cc, o, kv_row);
        } else {
            sv[cc] = e.rw ? o*ops[lo.rw + cc] : o;
        }
    }
    if (rlen == 0) {
        return;
    }
    if (rlen > WARP_SIZE) {
        __syncthreads();
    }

#pragma unroll 1
    for (int i = 0; i < R; ++i) {
        const int cc = i*T + t;
        trellis_epi_store(e, j0 + cc, trellis_epi_norm(e, sv, cc, sv[cc], fc), kv_row);
    }
}

// the epilogue of a block of G > 1 units (unit g in smem[g*L, (g + 1)*L)); situ: the gate and up parts of slot, out = act(gate)*sigmoid(gate)*lin(up) as situ_f32
// combine: the G = n_used slots of token slot0/G, o = sum over g of (y_g [*es_g])*w_g in the order of the MUL and ADDs of the weighted sum, then the elementwise ops (conv and residual, one token only)
static __device__ __forceinline__ void trellis_epi_grouped(const ggml_cuda_trellis_epi & e, float * smem, const int G,
        const int j0, const int L, const int len, const int slot0, const float * ops, const trellis_epi_ops & lo) {
    for (int c = threadIdx.x; c < L; c += blockDim.x) {
        if (e.group == GGML_CUDA_TRELLIS_EPI_SITU) {
            const float g   = smem[c];
            const float u   = smem[L + c];
            const float act = e.ss[1]*tanhf(e.ss[0]*g + e.sb[0]) + e.sb[1];
            const float sig = 1.0f/(1.0f + expf(-g));
            const float lin = e.ss[3]*tanhf(e.ss[2]*u + e.sb[2]) + e.sb[3];
            const float y = __fmul_rn(__fmul_rn(act, sig), lin);
            e.out[(int64_t) slot0*len + j0 + c] = y;
            if (e.nx_xr) {
                // This thread owns both inputs at c. Reuse the gate tile for the next rotation.
                smem[c] = y;
            }
        } else {
            float o = 0.0f;
            for (int g = 0; g < G; ++g) {
                float y = smem[g*L + c];
                if (e.es) {
                    y = __fmul_rn(y, e.es[slot0 + g]);
                }
                y = __fmul_rn(y, e.ew[slot0 + g]);
                o = g == 0 ? y : __fadd_rn(o, y);
            }
            e.out[(int64_t) (slot0/G)*len + j0 + c] = trellis_epi_elem(e, ops, lo, j0, c, o);
        }
    }
}

// A group of dense matmuls (ggml_cuda_op_trellis_mm_group): the input phases of all members in one trellis_rot_kernel launch, their matmuls in trellis_mm_lean_kernel or trellis_mm_leanmc_kernel (GRP = true).
// Member o owns the next op[o].blocks blocks (input) or items (matmul), numbered as in its own launch; its tensors and sizes come from op[o], the rest from the kernel arguments.
struct trellis_group_in_op {
    const float   * x;
    float         * xr;
    const int32_t * desc;
    const uint8_t * signs;
    const float   * io;
    int             blocks;
};

struct trellis_group_in_args {
    trellis_group_in_op op[GGML_CUDA_TRELLIS_GROUP_MAX];
    int                 n_ops;
};

// the matmul items of a member, numbered as in its own launch of trellis_mm_lean_kernel or trellis_mm_leanmc_kernel; the input size and the column splits are the same for every member
struct trellis_group_lean_op {
    const uint16_t * codes;
    const int32_t  * desc;
    const half     * gamma;
    const half     * lut;
    const float    * rbs;
    const float    * xr;
    float          * z;
    int              m;
    int              rbs_g;
    float            inv_gw;
    int              blocks;  // its items
};

struct trellis_group_lean_args {
    trellis_group_lean_op op[GGML_CUDA_TRELLIS_GROUP_MAX];
    int                   n_ops;
    int                   n_items;
};

// the output phase of a member in the group's output launch (trellis_rot_out_slot_group_kernel): one part, n_slot slots as one dimension, dst contiguous, and its epilogue at one token
struct trellis_group_out_op {
    const float   * z;         // [n_split][n_slot][len]
    float         * dst;       // [n_slot][len]
    const int32_t * desc;
    const uint8_t * signs;
    const float   * scale;
    const float   * io;
    int64_t         io_s1;
    int64_t         signs_s1;
    int64_t         split_s;
    int             io_off;
    int             sign_off;
    int             len;
    int             L;         // the rotation block
    int             T;         // threads of a block
    int             variant;   // radix*100 + Q (trellis_rot_launch)
    int             n_slot;
    int             n_split;
    int             blocks;
    bool            epi_on;
    ggml_cuda_trellis_epi epi;
};

struct trellis_group_out_args {
    trellis_group_out_op op[GGML_CUDA_TRELLIS_GROUP_MAX];
    int                  n_ops;
};
// kernel arguments are at most 4 KB before CUDA 12.1
static_assert(sizeof(trellis_group_out_args) <= 4000, "trellis_group_out_args too large for the kernel arguments");

// the group argument of the kernels without a group
struct trellis_no_group {};

template <bool GRP> using trellis_group_in_t = std::conditional_t<GRP, trellis_group_in_args, trellis_no_group>;
template <bool GRP> using trellis_group_lean_t = std::conditional_t<GRP, trellis_group_lean_args, trellis_no_group>;

// the member of a group that owns block (or item) b; b becomes its index in the member's own launch
template <typename A>
static __device__ __forceinline__ int trellis_group_member(const A & grp, unsigned int & b) {
    int o = 0;
    while (o + 1 < grp.n_ops && b >= (unsigned int) grp.op[o].blocks) {
        b -= grp.op[o].blocks;
        ++o;
    }
    return o;
}

// One rotation block of L = RADIX*p2 values (value (r, k) at r*p2 + k): phase 1 (OUT = false) xr[slot, p] = H(su*in*x[slot]), phase 3 (OUT = true) dst[slot, p] = scale*sv*H(sum over splits of z[split, slot, p])*out; in, out: the optional io scales.
// Thread t of the T = p2/Q threads owns k = q*T + t: the radix step and strides >= T in registers, strides below 32 by shuffles, the rest through shared memory. Block (bx, by, bz) of trellis_rot_kernel or of a group member's launch.
template <int RADIX, int Q, bool OUT, bool EPI, int G, bool PF = false, bool STAGED = false>
static __device__ __forceinline__ void trellis_rot_block(const unsigned int bx, const unsigned int by, const unsigned int bz,
        const int T, const float * src, float * dst, const int32_t * ids,
        const int32_t * __restrict__ desc, const uint8_t * __restrict__ signs, const float * __restrict__ scale,
        const float * __restrict__ io, const int64_t io_s1, const int io_off,
        const int len, const int L, const int n_part, const int n_used, const int n_x, const int n_split,
        const int64_t ids_s0, const int64_t ids_s1, const int64_t signs_s1, const int sign_off,
        const int64_t src_s1, const int64_t src_s2, const int64_t dst_s1, const int64_t dst_s2, const int64_t split_s,
        const ggml_cuda_trellis_epi & epi, const uint8_t * pf_signs = nullptr, const float * pf_io = nullptr, int staged_expert = 0) {
    // EPI: in the output phase its epilogue, in the input phase (PRO) the operands it takes from epi (stage_ids, in_sig)
    constexpr bool EPO = OUT && EPI;
    constexpr bool PRO = !OUT && EPI;
    static_assert((G > 1) == EPO, "the output phase's epilogue is the MoE's, with G > 1 units per block");
    extern __shared__ float smem_all[];
    constexpr int R = RADIX*Q;

    // G > 1: G units of T threads (whole warps) per block, the parts of a slot (situ) or the slots of a token (combine), each with its own L floats of shared memory
    const int g    = G == 1 ? 0 : threadIdx.x / T;
    const int t    = G == 1 ? threadIdx.x : threadIdx.x % T;
    const int p2   = T*Q;
    const int j0   = bx*L;
    const bool parts = G > 1 && epi.group == GGML_CUDA_TRELLIS_EPI_SITU;
    const int p    = parts ? g : by;
    const int slot = G == 1 || parts ? bz : bz*G + g;
    float * smem   = smem_all + g*L;
    // the staged operands of the epilogue, after the shared memory of the units
    float * ops    = smem_all + G*L;
    trellis_epi_ops lo = {};
    if constexpr (EPO) {
        lo = trellis_epi_ops_layout(epi, L);
    }

    // Input rotations wait for routed IDs. Output rotations use IDs that
    // are already available when the matmul signals the next launch.
    const bool early = OUT || ids == nullptr;
    if (!STAGED && !early) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }
    const int e    = STAGED ? staged_expert : trellis_expert(ids, slot, n_used, ids_s0, ids_s1);
    const int im   = e*n_part + p;
    if constexpr (PRO) {
        // the copies of the combine's operands for its output phase (ggml_cuda_trellis_epi::stage): expert at stage_ids[slot], router weight at stage_w[slot], scale at stage_w[n_slot + slot]
        if (epi.stage_ids != nullptr && bx == 0 && p == 0 && threadIdx.x == 0) {
            epi.stage_ids[slot] = e;
            epi.stage_w[slot]   = epi.ew[slot];
            if (epi.es) {
                epi.stage_w[gridDim.z + slot] = epi.es[slot];
            }
        }
    }

    const float * s;
    float       * d;
    if (OUT) {
        s = src + ((int64_t) slot*n_part + p)*len + j0;
        d = dst + (slot % n_used)*dst_s1 + (slot / n_used)*dst_s2 + (int64_t) p*len + j0;
    } else {
        s = STAGED ? smem_all : src + (slot % n_used % n_x)*src_s1 + (slot / n_used)*src_s2 + j0;
        d = dst + ((int64_t) slot*n_part + p)*len + j0;
    }
    const uint8_t * sg  = signs + im*signs_s1 + sign_off;
    const float   * sio = io ? io + e*io_s1 + io_off + (OUT ? p*len : 0) + j0 : nullptr;
    // PF: the block's sign bits and io scales go to L1 with the descriptor load (z = 0 keeps the prefetch ahead of it); pf_signs, pf_io are signs and io again without restrict, as a restrict pointer that escapes to an asm loses its read-only loads
    static_assert(R <= 24, "the io scales of L = R*T values span at most T lines");
    int z = 0;
    // Short input rotations have only a few warps. Keep signs in registers
    // across the dependency wait and fold them into the activation on arrival.
#if GGML_CUDA_CC_IS_AMPERE_CLASS(__CUDA_ARCH__) || __CUDA_ARCH__ == GGML_CUDA_CC_HOPPER
    constexpr bool preload = RADIX == 12 && Q == 1 && !OUT;
#else
    constexpr bool preload = false;
#endif
    float pre_sign[R] = {};
    if constexpr (preload) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            pre_sign[i] = trellis_sign(sg, j0 + i*T + t);
        }
    }
    if constexpr (PF && !preload) {
        z = trellis_prefetch_l1(pf_signs + im*signs_s1 + sign_off + (j0 >> 3), (L + 7)/8, t) |
            trellis_prefetch_l1(pf_io ? pf_io + e*io_s1 + io_off + (OUT ? p*len : 0) + j0 : nullptr, pf_io ? L*(int) sizeof(float) : 0, t);
    }
    const int   kind = desc[im*GGML_TRELLIS_DESC + z];
    const float sc   = OUT ? scale[im] : 1.0f;
    if (!STAGED && early) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    // v[r*Q + q] is value (r, q*T + t)
    float v[R];
    if (PRO && epi.in_sig != nullptr) {
        // x = sigmoid(in_sig)*in_mul, as the fused UNARY(SIGMOID) + MUL (unary_gated_op_kernel) would have made it
        const float * gs = epi.in_sig + (s - src);
        const float * ms = epi.in_mul + (s - src);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int k = (i / Q)*p2 + (i % Q)*T + t;
            v[i] = (1.0f / (1.0f + expf(-gs[k])))*ms[k];
        }
    } else {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            v[i] = s[(i / Q)*p2 + (i % Q)*T + t];
        }
    }
    if constexpr (EPO) {
        // the epilogue operands load while the values are summed (the matmul before this kernel waited for every kernel before it)
        trellis_epi_stage(epi, ops, lo, j0, L, T*G);
    }
    if (OUT) {
        // the partial sums of the column splits, four splits of loads in flight at a time
        for (int k0 = 1; k0 < n_split; k0 += 4) {
            float w[4][R];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float * sk = s + (k0 + kk)*split_s;
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    w[kk][i] = k0 + kk < n_split ? sk[(i / Q)*p2 + (i % Q)*T + t] : 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                v[i] += (w[0][i] + w[1][i]) + (w[2][i] + w[3][i]);
            }
        }
    }
    // G > 1: the units share the FWHT barriers, so an NVFP4 unit (no rotation) keeps its values aside, runs the FWHT like the others and takes the kept values at the end
    float vn[G > 1 ? R : 1];
    const bool nv = kind == GGML_TRELLIS_KIND_NVFP4;
    if constexpr (G > 1) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            vn[i] = sio ? v[i]*sc*sio[(i / Q)*p2 + (i % Q)*T + t] : v[i]*sc;
        }
    }
    if (G == 1 && nv) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int c = (i / Q)*p2 + (i % Q)*T + t;
            d[c] = sio ? v[i]*sc*sio[c] : v[i]*sc;
        }
        return;
    }

    if (!OUT) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int c = (i / Q)*p2 + (i % Q)*T + t;
            const float sign = preload ? pre_sign[i] : trellis_sign(sg, j0 + c);
            v[i] *= sio ? sio[c]*sign : sign;
        }
    }

    if (RADIX > 1) {
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            float in[RADIX];
#pragma unroll
            for (int r = 0; r < RADIX; ++r) {
                in[r] = v[r*Q + q];
            }
#pragma unroll
            for (int a = 0; a < RADIX; ++a) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < RADIX; ++c) {
                    acc += (trellis_hrow<RADIX>(a) >> c) & 1 ? in[c] : -in[c];
                }
                v[a*Q + q] = acc;
            }
        }
    }
#pragma unroll
    for (int hq = 1; hq < Q; hq *= 2) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (((i % Q) & hq) == 0) {
                const float a = v[i];
                const float b = v[i + hq];
                v[i]      = a + b;
                v[i + hq] = a - b;
            }
        }
    }
    const unsigned mask = T >= WARP_SIZE ? 0xFFFFFFFFu : (1u << T) - 1;
    for (int h = 1; h < T && h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float o = __shfl_xor_sync(mask, v[i], h);
            v[i] = t & h ? o - v[i] : v[i] + o;
        }
    }
    for (int h = WARP_SIZE; h < T; h *= 2) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            smem[i*T + t] = v[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float o = smem[i*T + (t ^ h)];
            v[i] = t & h ? o - v[i] : v[i] + o;
        }
        __syncthreads();
    }

    const float nrm = rsqrtf((float) L);
    if constexpr (EPO) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int c = (i / Q)*p2 + (i % Q)*T + t;
            v[i] = v[i]*nrm*(sio ? sc*sio[c]*trellis_sign(sg, j0 + c) : sc*trellis_sign(sg, j0 + c));
        }
        if constexpr (G > 1) {
            // the FWHT stages of every unit are done (their last read of smem is before a barrier or in registers)
#pragma unroll
            for (int i = 0; i < R; ++i) {
                smem[(i / Q)*p2 + (i % Q)*T + t] = nv ? vn[i] : v[i];
            }
            trellis_stage_wait();
            trellis_epi_grouped(epi, smem_all, G, j0, L, len, parts ? slot : bz*G, ops, lo);
            if (parts && epi.nx_xr != nullptr) {
                // The next op has the same expert and rotation block. Its inputs are already in shared memory
                // and the outer rotation has already waited for the preceding matmul.
                __syncthreads();
                if ((int) threadIdx.x < T) {
                    const ggml_cuda_trellis_epi none = {};
                    trellis_rot_block<RADIX, Q, false, false, 1, PF, true>(bx, 0, slot, T, epi.out, epi.nx_xr, ids, epi.nx_desc,
                        epi.nx_signs, nullptr, epi.nx_io, epi.nx_io_s1, 0, len, L, 1, n_used, n_used, 1, ids_s0, ids_s1,
                        epi.nx_signs_s1, 0, len, (int64_t) n_used*len, 0, 0, 0, none, epi.nx_signs, epi.nx_io, e);
                }
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int c = (i / Q)*p2 + (i % Q)*T + t;
            float r = v[i]*nrm;
            if (OUT) {
                r *= sio ? sc*sio[c]*trellis_sign(sg, j0 + c) : sc*trellis_sign(sg, j0 + c);
            }
            d[c] = r;
        }
    }
}

template <int RADIX, int Q, bool OUT, bool EPI, int G, bool GRP = false>
static __global__ void __launch_bounds__(G == 1 ? TRELLIS_ROT_THREADS : 512) trellis_rot_kernel(
        const float * src, float * dst, const int32_t * ids,
        const int32_t * __restrict__ desc, const uint8_t * __restrict__ signs, const float * __restrict__ scale,
        const float * __restrict__ io, const int64_t io_s1, const int io_off,
        const int len, const int L, const int n_part, const int n_used, const int n_x, const int n_split,
        const int64_t ids_s0, const int64_t ids_s1, const int64_t signs_s1, const int sign_off,
        const int64_t src_s1, const int64_t src_s2, const int64_t dst_s1, const int64_t dst_s2, const int64_t split_s,
        const ggml_cuda_trellis_epi epi, const trellis_group_in_t<GRP> grp, const uint8_t * pf_signs, const float * pf_io) {
    static_assert(!GRP || (!OUT && G == 1), "a group runs input phases");
    // the block's indices, unsigned as blockIdx (the index arithmetic is as without a group)
    unsigned int bx = blockIdx.x;
    if constexpr (GRP) {
        const trellis_group_in_op & op = grp.op[trellis_group_member(grp, bx)];
        trellis_rot_block<RADIX, Q, OUT, EPI, G, true>(bx, blockIdx.y, blockIdx.z, blockDim.x / G, op.x, op.xr, ids, op.desc,
            op.signs, scale, op.io, io_s1, io_off, len, L, n_part, n_used, n_x, n_split, ids_s0, ids_s1, signs_s1, sign_off,
            src_s1, src_s2, dst_s1, dst_s2, split_s, epi, op.signs, op.io);
    } else {
        trellis_rot_block<RADIX, Q, OUT, EPI, G, true>(bx, blockIdx.y, blockIdx.z, blockDim.x / G, src, dst, ids, desc, signs,
            scale, io, io_s1, io_off, len, L, n_part, n_used, n_x, n_split, ids_s0, ids_s1, signs_s1, sign_off, src_s1,
            src_s2, dst_s1, dst_s2, split_s, epi, pf_signs, pf_io);
    }
}

// the output phase of value slot i of a rotation block of L = R*T channels from j0, by T threads: channels j0 + i*T + t (dense, one part, slot = token), bit for bit trellis_rot_block's numbers
// each of the R blocks redoes the in-register part of the rotation for its own value (R loads per thread), then the stages across threads, the scales and the epilogue of its T channels
template <int RADIX, int Q>
static __device__ __forceinline__ float trellis_rot_out_slot(const trellis_group_out_op & op,
        const unsigned int bx, const unsigned int i, const unsigned int slot, const int n_split) {
    extern __shared__ float smem_all[];
    constexpr int R = RADIX*Q;
    const int t  = threadIdx.x;
    const int T  = op.T;
    const int j0 = bx*op.L;
    const int js = j0 + i*T;
    float * smem = smem_all;

    // Read the scales and signs before waiting for the matmul's split sums.
    const float * s = op.z + (int64_t) slot*op.len + j0;
    const bool   nv = op.desc[0] == GGML_TRELLIS_KIND_NVFP4;
    const float  sc = op.scale[0];
    const float sio = op.io ? op.io[op.io_off + js + t] : 1.0f;
    const float fac = (op.io ? sc*sio : sc)*trellis_sign(op.signs + op.sign_off, js + t);
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    // the sums over the splits as trellis_rot_block makes them: every value of the thread with a rotation, the slot's own value without (NVFP4)
    float v[R];
    const int n_v = nv ? 1 : R;
    const int i0  = nv ? (int) i : 0;
#pragma unroll
    for (int k = 0; k < R; ++k) {
        if (k < n_v) {
            v[k] = s[(i0 + k)*T + t];
        }
    }
    for (int k0 = 1; k0 < n_split; k0 += 4) {
        float w[4][R];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float * sk = s + (k0 + kk)*op.split_s;
#pragma unroll
            for (int k = 0; k < R; ++k) {
                w[kk][k] = k < n_v && k0 + kk < n_split ? sk[(i0 + k)*T + t] : 0.0f;
            }
        }
#pragma unroll
        for (int k = 0; k < R; ++k) {
            if (k < n_v) {
                v[k] += (w[0][k] + w[1][k]) + (w[2][k] + w[3][k]);
            }
        }
    }

    if (nv) {
        return op.io ? v[0]*sc*sio : v[0]*sc;
    } else {
        // radix row i/Q of every q < Q, then the Q stages, then value i % Q, as in trellis_rot_block; the row is picked with constant indices so the tables stay out of local memory
        float u[Q];
        const int r  = (int) i / Q;
        uint32_t  hr = 0;
#pragma unroll
        for (int a = 0; a < RADIX; ++a) {
            if (a == r) {
                hr = trellis_hrow<RADIX>(a);
            }
        }
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            if (RADIX > 1) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < RADIX; ++c) {
                    acc += (hr >> c) & 1 ? v[c*Q + q] : -v[c*Q + q];
                }
                u[q] = acc;
            } else {
                u[q] = v[q];
            }
        }
#pragma unroll
        for (int hq = 1; hq < Q; hq *= 2) {
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                if ((q & hq) == 0) {
                    const float a = u[q];
                    const float b = u[q + hq];
                    u[q]      = a + b;
                    u[q + hq] = a - b;
                }
            }
        }
        float x = u[0];
#pragma unroll
        for (int q = 1; q < Q; ++q) {
            if (q == (int) i % Q) {
                x = u[q];
            }
        }
        const unsigned mask = T >= WARP_SIZE ? 0xFFFFFFFFu : (1u << T) - 1;
        for (int h = 1; h < T && h < WARP_SIZE; h *= 2) {
            const float o = __shfl_xor_sync(mask, x, h);
            x = t & h ? o - x : x + o;
        }
        for (int h = WARP_SIZE; h < T; h *= 2) {
            smem[t] = x;
            __syncthreads();
            const float o = smem[t ^ h];
            x = t & h ? o - x : x + o;
            __syncthreads();
        }
        return x*rsqrtf((float) op.L)*fac;
    }
}

// the output phases of a group (ggml_cuda_op_trellis_mm_group): member o owns the next op[o].blocks blocks, R per rotation block (trellis_rot_out_slot), slot after slot
// the CUDA block has the threads of the member with the most; the extra threads of a member with fewer exit at once
static __global__ void __launch_bounds__(TRELLIS_ROT_THREADS) trellis_rot_out_slot_group_kernel(const trellis_group_out_args grp) {
    unsigned int b = blockIdx.x;
    const trellis_group_out_op & op = grp.op[trellis_group_member(grp, b)];
    if ((int) threadIdx.x >= op.T) {
        return;
    }
    const unsigned int nbx = (unsigned int) (op.len / op.L);
    const unsigned int R   = (unsigned int) (op.L / op.T);
    const unsigned int bx  = b % nbx;
    const unsigned int i   = b / nbx % R;
    const unsigned int sl  = b / nbx / R;
    extern __shared__ float smem_all[];
    float * ops = op.epi_on ? smem_all + op.T : nullptr;
    const int js = bx*op.L + i*op.T;
    trellis_epi_ops lo = {};
    if (op.epi_on) {
        lo = trellis_epi_ops_layout(op.epi, op.T);
        trellis_epi_stage(op.epi, ops, lo, js, op.T, op.T);
    }

    float y[1];
#define TRELLIS_ROT_OUT_SLOT(RADIX, Q) y[0] = trellis_rot_out_slot<RADIX, Q>(op, bx, i, sl, op.n_split)
    switch (op.variant) {
        case 1201: TRELLIS_ROT_OUT_SLOT(12, 1);  break;
        case 1202: TRELLIS_ROT_OUT_SLOT(12, 2);  break;
        case 2001: TRELLIS_ROT_OUT_SLOT(20, 1);  break;
        case  101: TRELLIS_ROT_OUT_SLOT(1, 1);   break;
        case  102: TRELLIS_ROT_OUT_SLOT(1, 2);   break;
        case  104: TRELLIS_ROT_OUT_SLOT(1, 4);   break;
        case  108: TRELLIS_ROT_OUT_SLOT(1, 8);   break;
        case  116: TRELLIS_ROT_OUT_SLOT(1, 16);  break;
        default: return;
    }
#undef TRELLIS_ROT_OUT_SLOT
    if (op.epi_on) {
        trellis_epi_apply(op.epi, y, js, op.T, threadIdx.x, smem_all, ops, lo);
    } else {
        op.dst[(int64_t) sl*op.len + js + threadIdx.x] = y[0];
    }
}

// the same phases without a rotation: signs, scales and the sum over splits only
template <bool OUT>
static __global__ void trellis_rot_plain_kernel(
        const float * src, float * dst, const int32_t * ids,
        const int32_t * __restrict__ desc, const uint8_t * __restrict__ signs, const float * __restrict__ scale,
        const float * __restrict__ io, const int64_t io_s1, const int io_off,
        const int len, const int L, const int n_part, const int n_used, const int n_x, const int n_split,
        const int64_t ids_s0, const int64_t ids_s1, const int64_t signs_s1, const int sign_off,
        const int64_t src_s1, const int64_t src_s2, const int64_t dst_s1, const int64_t dst_s2, const int64_t split_s) {
    const int j0   = blockIdx.x*L;
    const int p    = blockIdx.y;
    const int slot = blockIdx.z;
    const bool early = OUT || ids == nullptr;
    if (!early) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }
    const int e    = trellis_expert(ids, slot, n_used, ids_s0, ids_s1);
    const int im   = e*n_part + p;

    const float * s;
    float       * d;
    if (OUT) {
        s = src + ((int64_t) slot*n_part + p)*len;
        d = dst + (slot % n_used)*dst_s1 + (slot / n_used)*dst_s2 + (int64_t) p*len;
    } else {
        s = src + (slot % n_used % n_x)*src_s1 + (slot / n_used)*src_s2;
        d = dst + ((int64_t) slot*n_part + p)*len;
    }
    const uint8_t * sg  = signs + im*signs_s1 + sign_off;
    const float   * sio = io ? io + e*io_s1 + io_off + (OUT ? p*len : 0) : nullptr;
    const bool      nvfp4 = desc[im*GGML_TRELLIS_DESC] == GGML_TRELLIS_KIND_NVFP4;
    const float     sc    = OUT ? scale[im] : 1.0f;
    if (early) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }

    const int end = min(j0 + L, len);
    for (int c = j0 + threadIdx.x; c < end; c += blockDim.x) {
        float v = s[c];
        if (OUT) {
            for (int k0 = 1; k0 < n_split; k0 += 4) {
                float w[4];
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    w[kk] = k0 + kk < n_split ? s[(k0 + kk)*split_s + c] : 0.0f;
                }
                v += (w[0] + w[1]) + (w[2] + w[3]);
            }
        }
        v *= nvfp4 ? sc : sc*trellis_sign(sg, c);
        d[c] = sio ? v*sio[c] : v;
    }
}

// One channel of a four-tap causal convolution. The dependencies of the
// convolution are independent of the split sums. Load them while the packed
// matmul completes, retaining the multiply and add order of short_conv_f32.
struct trellis_conv4 {
    float x0, x1, x2, w0, w1, w2, w3, res;

    __device__ __forceinline__ void load(const ggml_cuda_trellis_epi & e, int c) {
        const float * x = e.past + c*e.past_s1;
        const float * w = e.cw + (int64_t) c*4;
        x0 = x[0];
        x1 = x[1];
        x2 = x[2];
        w0 = w[0];
        w1 = w[1];
        w2 = w[2];
        w3 = w[3];
        res = e.res ? e.res[c] : 0.0f;
    }

    __device__ __forceinline__ float apply(const ggml_cuda_trellis_epi & e, int c, float x3) const {
        float y = 0.0f;
        y += x0*w0;
        y += x1*w1;
        y += x2*w2;
        y += x3*w3;
        const float o = e.cscale*__fadd_rn(x3, y) + e.cbias;
        float * state = e.state + c*e.state_ch_s;
        state[0] = x1;
        state[1] = x2;
        state[2] = x3;
        return e.res ? __fadd_rn(res, o) : o;
    }

    __device__ __forceinline__ void store(const ggml_cuda_trellis_epi & e, int c, float x3) const {
        e.out[c] = apply(e, c, x3);
    }
};

// One block per projected row. For the common single-token projections
// the four convolution taps and normalization operands fit in registers.
// Only the butterfly and a 128-channel norm need to cross warp boundaries.
template <int SPLIT>
static __global__ void __launch_bounds__(TRELLIS_ROT_THREADS) trellis_group_rows(const trellis_group_out_args grp) {
    extern __shared__ float smem_all[];
    unsigned int b = blockIdx.x;
    const trellis_group_out_op & op = grp.op[trellis_group_member(grp, b)];
    const int t = threadIdx.x;
    if (t >= op.T) {
        return;
    }

    const int c = (int) b*op.T + t;
    const ggml_cuda_trellis_epi & e = op.epi;
    trellis_conv4 conv;
    if (e.K) {
        conv.load(e, c);
    }
    const float   rw  = e.rlen && e.rw ? e.rw[c % e.rw_n] : 1.0f;
    const float   fc  = e.f ? *e.f : 1.0f;
    const int64_t row = trellis_epi_kv_row(e);

    float v;
#define TRELLIS_ROW(RADIX, Q) \
    v = trellis_rot_out_slot<RADIX, Q>(op, b/(RADIX*Q), b%(RADIX*Q), 0, SPLIT)
    switch (op.variant) {
        case 1201: TRELLIS_ROW(12, 1); break;
        case  101: TRELLIS_ROW(1, 1);  break;
        case  102: TRELLIS_ROW(1, 2);  break;
        case  104: TRELLIS_ROW(1, 4);  break;
        default: return;
    }
#undef TRELLIS_ROW
    if (!op.epi_on) {
        op.dst[c] = v;
        return;
    }

    // Finish all reads of potentially aliased operands before updating state.
    __syncthreads();
    if (e.K) {
        v = conv.apply(e, c, v);
    }
    if (e.rlen) {
        v = e.rw ? v*rw : v;
        if (e.rlen == 128) {
            smem_all[t] = v;
            __syncthreads();
            v = trellis_epi_norm<128>(e, smem_all, t, v, fc);
        } else {
            v = trellis_epi_norm<16>(e, smem_all, t, v, fc);
        }
    }
    trellis_epi_store(e, c, v, row);
}

// One block combines the same two 64-channel rows from each of eight
// selected experts. Keep the weighted sum in router order. The epilogue owns
// disjoint channels, including when the residual and output are the same.
static __global__ void trellis_combine8_kernel(
        const float * z, const int32_t * ids, const int32_t * desc, const uint8_t * signs,
        const float * scale, const float * io, const int64_t io_s1, const int io_off, const int len,
        const int64_t ids_s0, const int64_t signs_s1, const int sign_off, const ggml_cuda_trellis_epi epi) {
    constexpr int T = 64;
    constexpr int R = 2;
    const int g  = threadIdx.x / T;
    const int t  = threadIdx.x % T;
    const int j0 = blockIdx.x*768;
    const int i0 = blockIdx.y*R;

    const int e  = ids[g*ids_s0];
    const bool nv = desc[e*GGML_TRELLIS_DESC] == GGML_TRELLIS_KIND_NVFP4;
    const uint8_t * sg = signs + e*signs_s1 + sign_off;
    const float sc = scale[e];
    const float ew = epi.ew[g];
    const float es = epi.es ? epi.es[g] : 1.0f;
    float sign[R], sio[R];
    uint32_t hr[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int c = j0 + (i0 + i)*T + t;
        sign[i] = trellis_sign(sg, c);
        sio[i]  = io ? io[e*io_s1 + io_off + c] : 1.0f;
        hr[i]   = trellis_h12[i0 + i];
    }
    const int c = j0 + i0*T + threadIdx.x;
    trellis_conv4 conv;
    if (g < R) {
        conv.load(epi, c);
    }
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    __shared__ float tile[8][R][T];
    float v[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        v[k] = z[(int64_t) g*len + j0 + k*T + t];
    }
    float u[R] = {};
#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            if (nv) {
                if (k == i0 + i) {
                    u[i] = v[k];
                }
            } else {
                u[i] += (hr[i] >> k) & 1u ? v[k] : -v[k];
            }
        }
    }
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float a = __shfl_xor_sync(0xffffffffu, u[i], h);
            if (!nv) {
                u[i] = t & h ? a - u[i] : u[i] + a;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        tile[g][i][t] = u[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float y = u[i];
        if (nv) {
            y = y*sc*sio[i];
        } else {
            const float a = tile[g][i][t ^ 32];
            y = t & 32 ? a - y : y + a;
            y = y*rsqrtf(768.0f)*(sc*sio[i]*sign[i]);
        }
        u[i] = __fmul_rn(__fmul_rn(y, es), ew);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < R; ++i) {
        tile[g][i][t] = u[i];
    }
    __syncthreads();
    if (g < R) {
        float o = tile[0][g][t];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            o = __fadd_rn(o, tile[k][g][t]);
        }
        conv.store(epi, c, o);
    }
}

// One-token input rotations. Use twelve groups of 64 threads for expert
// inputs and grouped dense projections, or four groups of 256 threads
// for the gated projection. Each group owns complete warps.
template <bool GATED, bool GRP = false>
static __global__ void trellis_rotate_in_kernel(
        const float * src, float * dst, const int32_t * ids, int64_t ids_s0,
        const int32_t * desc, const uint8_t * signs, int64_t signs_s1, const float * io, int64_t io_s1,
        int len, const float * sig, const float * mul, const trellis_group_in_t<GRP> grp) {
    if constexpr (GRP) {
        // The grouped matmul can prefetch its packed weights while the
        // activation arrives. Its first read of the rotation still waits.
        ggml_cuda_pdl_lc();
        const trellis_group_in_op & op = grp.op[blockIdx.y];
        src   = op.x;
        dst   = op.xr;
        desc  = op.desc;
        signs = op.signs;
        io    = op.io;
    }
    constexpr int T = GATED ? 256 : 64;
    constexpr int R = GATED ? 3 : 1;
    constexpr int L = 12*T;
    const int t    = threadIdx.x % T;
    const int row  = threadIdx.x / T*R;
    const int j0   = blockIdx.x*L;
    const int slot = blockIdx.z;

    // The router produces the expert IDs. The dense projection can start
    // loading signs and scales before its incoming attention result is ready.
    if constexpr (!GATED && !GRP) {
        ggml_cuda_pdl_sync();
        ggml_cuda_pdl_lc();
    }
    const int e  = (GATED || GRP) ? 0 : ids[slot*ids_s0];
    const int im = (GATED || GRP) ? 0 : 2*e + blockIdx.y;
    const bool nv = desc[im*GGML_TRELLIS_DESC] == GGML_TRELLIS_KIND_NVFP4;
    const uint8_t * sg = signs + im*signs_s1;
    float sc[R], sign[R];
    uint32_t hr[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int c = j0 + (row + i)*T + t;
        sc[i]   = io ? io[e*io_s1 + c] : 1.0f;
        sign[i] = trellis_sign(sg, c);
        hr[i]   = trellis_h12[row + i];
    }
    if constexpr (GATED || GRP) {
        ggml_cuda_pdl_sync();
        if constexpr (GATED) {
            ggml_cuda_pdl_lc();
        }
    }

    // Match the reference rotation's contraction of input scales. The
    // SM100 gated path rounds all products. Grouped SM100 inputs round
    // the first eleven and fuse the last one into the radix sum.
#if __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL_SM100
    constexpr bool fused_scale = false;
#else
    constexpr bool fused_scale = GATED;
#endif
    __shared__ float tile[12][T];
    [[maybe_unused]] __shared__ float coeff[fused_scale ? 12 : 1][T];
    float * out = dst + (int64_t) ((GATED || GRP) ? 0 : 2*slot + blockIdx.y)*len;
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int c = j0 + (row + i)*T + t;
        const float x = GATED ? (1.0f/(1.0f + expf(-sig[c])))*mul[c] : src[c];
        if (nv) {
            out[c] = x*sc[i];
        } else if constexpr (fused_scale) {
            tile[row + i][t]  = x;
            coeff[row + i][t] = sc[i]*sign[i];
        } else if constexpr (GRP) {
            if (row == 11) {
                tile[row][t] = x;
                coeff[0][t] = sc[i]*sign[i];
            } else {
                tile[row][t] = __fmul_rn(x, sc[i]*sign[i]);
            }
        } else {
            tile[row + i][t] = x*(sc[i]*sign[i]);
        }
    }
    if (nv) {
        return;
    }
    __syncthreads();

    // Accumulate the radix-12 rows in the same order as trellis_rot_block.
    float v[R] = {};
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const float x = tile[k][t];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float a = (hr[i] >> k) & 1u ? x : -x;
            if constexpr (fused_scale) {
                v[i] = __fmaf_rn(a, coeff[k][t], v[i]);
            } else if constexpr (GRP) {
                v[i] = k == 11 ? __fmaf_rn(a, coeff[0][t], v[i]) : __fadd_rn(v[i], a);
            } else {
                v[i] += a;
            }
        }
    }
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float a = __shfl_xor_sync(0xffffffffu, v[i], h);
            v[i] = t & h ? a - v[i] : v[i] + a;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < R; ++i) {
        tile[row + i][t] = v[i];
    }
    __syncthreads();
    // Finish the inter-warp butterfly in registers, keeping the pair order.
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float u[T/WARP_SIZE];
#pragma unroll
        for (int w = 0; w < T/WARP_SIZE; ++w) {
            u[w] = tile[row + i][w*WARP_SIZE + t % WARP_SIZE];
        }
#pragma unroll
        for (int h = WARP_SIZE; h < T; h *= 2) {
#pragma unroll
            for (int w = 0; w < T/(2*h); ++w) {
                u[w] = t & h ? u[2*w] - u[2*w + 1] : u[2*w] + u[2*w + 1];
            }
        }
        out[j0 + (row + i)*T + t] = u[0]*rsqrtf((float) L);
    }
}

// Gate and up each use 12 warps, one per radix row of the 384-channel
// rotation. A warp of the gate half then owns both values in that row. The
// next rotation consumes the activated rows directly from shared memory.
static __global__ void trellis_gate_up_kernel(
        const float * z, const int32_t * ids, const int32_t * desc, const uint8_t * signs, const float * scale,
        const int len, const int64_t ids_s0, const int64_t signs_s1, const int sign_off,
        const ggml_cuda_trellis_epi epi, const int rot) {
    constexpr int T = 32;
    constexpr int L = 384;
    const int t    = threadIdx.x % T;
    const int p    = threadIdx.x / L;
    const int row  = threadIdx.x % L / T;
    const int j0   = blockIdx.x*L;
    const int slot = blockIdx.z;
    const int c    = row*T + t;
    const int e    = ids[slot*ids_s0];
    const int im   = 2*e + p;

    const bool nv      = desc[im*GGML_TRELLIS_DESC] == GGML_TRELLIS_KIND_NVFP4;
    const bool nv_next = epi.nx_desc[e*GGML_TRELLIS_DESC] == GGML_TRELLIS_KIND_NVFP4;
    const float sc     = scale[im];
    const float norm   = rsqrtf((float) rot);
    const float so     = trellis_sign(signs + im*signs_s1 + sign_off, j0 + c);
    const float si     = trellis_sign(epi.nx_signs + e*epi.nx_signs_s1, j0 + c);
    const uint32_t hr  = trellis_h12[row];
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    __shared__ float tile[2][L];
    const float * src = z + (2*slot + p)*len + j0;
    float v = 0.0f;
    if (nv) {
        v = src[c]*sc;
    } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            const float x = src[k*T + t];
            v += (hr >> k) & 1u ? x : -x;
        }
#pragma unroll
        for (int h = 1; h < T; h *= 2) {
            const float a = __shfl_xor_sync(0xffffffffu, v, h);
            v = t & h ? a - v : v + a;
        }
        v = v*norm*(sc*so);
    }
    tile[p][c] = v;
    __syncthreads();
    if (p == 0) {
        const float g   = tile[0][c];
        const float u   = tile[1][c];
        const float act = epi.ss[1]*tanhf(epi.ss[0]*g + epi.sb[0]) + epi.sb[1];
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = epi.ss[3]*tanhf(epi.ss[2]*u + epi.sb[2]) + epi.sb[3];
        const float y   = __fmul_rn(__fmul_rn(act, sig), lin);
        epi.out[slot*len + j0 + c] = y;
        tile[0][c] = nv_next ? y : y*si;
    }
    __syncthreads();
    if (p != 0) {
        return;
    }
    float r = 0.0f;
    if (nv_next) {
        r = tile[0][c];
    } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            const float x = tile[0][k*T + t];
            r += (hr >> k) & 1u ? x : -x;
        }
#pragma unroll
        for (int h = 1; h < T; h *= 2) {
            const float a = __shfl_xor_sync(0xffffffffu, r, h);
            r = t & h ? a - r : r + a;
        }
        r *= norm;
    }
    epi.nx_xr[slot*len + j0 + c] = r;
}

// launch phase 1 or 3 for rotation blocks of `rot` values (no rotation when rot <= 1); epi: the operands phase 1 takes from it, or the MoE's grouped epilogue in phase 3
template <bool OUT>
static void trellis_rot_launch(cudaStream_t stream, const int rot, const int len, const int n_part, const int n_slot,
        const float * src, float * dst, const int32_t * ids, const int32_t * desc, const uint8_t * signs,
        const float * scale, const float * io, const int64_t io_s1, const int io_off, const int n_used, const int n_x,
        const int n_split, const int64_t ids_s0, const int64_t ids_s1, const int64_t signs_s1, const int sign_off,
        const int64_t src_s1, const int64_t src_s2, const int64_t dst_s1, const int64_t dst_s2, const int64_t split_s,
        const ggml_cuda_trellis_epi * epi = nullptr) {
    // the input phase takes only the combine's operand copies (stage_ids, stage_w, ew, es) or its input's operands (in_sig, in_mul)
    GGML_ASSERT(OUT ? !epi || epi->group : !epi || ((epi->stage_ids || epi->in_sig) && rot > 1));
    // without a rotation the values are independent: blocks of 4 values per thread
    const int L = rot > 1 ? rot : std::min(len, 4*TRELLIS_ROT_THREADS);
    const dim3 grid((len + L - 1)/L, n_part, n_slot);
#define TRELLIS_ROT_ARGS src, dst, ids, desc, signs, scale, io, io_s1, io_off, len, L, n_part, n_used, n_x, n_split, \
        ids_s0, ids_s1, signs_s1, sign_off, src_s1, src_s2, dst_s1, dst_s2, split_s
    if (rot <= 1) {
        GGML_ASSERT(!epi);
        ggml_cuda_kernel_launch(trellis_rot_plain_kernel<OUT>, {grid, TRELLIS_ROT_THREADS, 0, stream}, TRELLIS_ROT_ARGS);
        return;
    }
    const int radix = rot % 12 == 0 ? 12 : rot % 20 == 0 ? 20 : 1;
    const int p2    = rot / radix;
    const int T     = std::min(p2, TRELLIS_ROT_THREADS);
    const int Q     = p2 / T;
    // shared memory of the FWHT stages (and of the epilogue values, trellis_epi_apply), then the staged epilogue operands; above 48 KB the kernel opts in to more
    const ggml_cuda_trellis_epi e = epi ? *epi : ggml_cuda_trellis_epi{};
    const size_t n_ops = epi ? (size_t) trellis_epi_ops_layout(e, rot).n : 0;
    const size_t shm   = ((T > WARP_SIZE ? rot : 0) + n_ops)*sizeof(float);
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    auto set_shm = [&](auto kernel, const size_t nbytes) {
        GGML_ASSERT(nbytes <= smpbo);
        // every instantiation has the same function type, so no static "done" flag per kernel here
        if (nbytes > 48*1024) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
        }
    };
    if constexpr (OUT) {
        if (epi && epi->group) {
            // the MoE finishes: G units of T threads per block, the parts of a slot (situ) or the slots of a token (combine), each with its own shared memory
            const bool situ = epi->group == GGML_CUDA_TRELLIS_EPI_SITU;
            const int  G    = situ ? n_part : n_used;
            GGML_ASSERT(radix == 12 && Q == 1 && T % WARP_SIZE == 0 && G*T <= 512 && (situ || n_slot % G == 0));
            if (!situ && G == 8 && n_slot == 8 && n_split == 1 && rot == 768 && e.K == 4 && !e.dyn &&
                    ggml_cuda_inkling_fast_path(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                ggml_cuda_kernel_launch(trellis_combine8_kernel, {dim3(len/768, 6), dim3(8*64), 0, stream},
                    src, ids, desc, signs, scale, io, io_s1, io_off, len, ids_s0, signs_s1, sign_off, e);
                return;
            }
            const dim3   grid_g((len + L - 1)/L, 1, situ ? n_slot : n_slot/G);
            const size_t shm_g = ((size_t) G*rot + n_ops)*sizeof(float);
            auto launch_g = [&](auto kernel) {
                set_shm(kernel, shm_g);
                ggml_cuda_kernel_launch(kernel, {grid_g, dim3((unsigned) (G*T)), shm_g, stream}, TRELLIS_ROT_ARGS, e, trellis_no_group{}, signs, io);
            };
            // With per-channel scales use the general path so its multiply-add rounding is preserved.
            if (situ && G == 2 && n_slot == 8 && n_used == 8 && n_split == 1 && rot == 384 &&
                    ids && e.nx_xr && !io && !e.nx_io &&
                    ggml_cuda_inkling_fast_path(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                ggml_cuda_kernel_launch(trellis_gate_up_kernel, {grid_g, dim3(768), 0, stream},
                    src, ids, desc, signs, scale, len, ids_s0, signs_s1, sign_off, e, rot);
                return;
            }
            switch (G) {
                case 2:  launch_g(trellis_rot_kernel<12, 1, true, true, 2>); break;
                case 4:  launch_g(trellis_rot_kernel<12, 1, true, true, 4>); break;
                case 8:  launch_g(trellis_rot_kernel<12, 1, true, true, 8>); break;
                default: GGML_ABORT("trellis: unsupported group of %d units", G);
            }
            return;
        }
    }
    // kernel_pro: the input phase with the operands it takes from epi
    auto launch = [&](auto kernel, auto kernel_pro) {
        if (!OUT && epi) {
            set_shm(kernel_pro, shm);
            ggml_cuda_kernel_launch(kernel_pro, {grid, dim3((unsigned) T), shm, stream}, TRELLIS_ROT_ARGS, e, trellis_no_group{}, signs, io);
        } else {
            ggml_cuda_kernel_launch(kernel, {grid, dim3((unsigned) T), shm, stream}, TRELLIS_ROT_ARGS, e, trellis_no_group{}, signs, io);
        }
    };
    if constexpr (!OUT) {
        if (ggml_cuda_inkling_fast_path(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
                n_slot == n_used && n_x == 1 && sign_off == 0 && io_off == 0) {
            if (ids && !epi && n_used == 8 && n_part == 2 && rot == 768) {
                ggml_cuda_kernel_launch(trellis_rotate_in_kernel<false>, {grid, dim3(768), 0, stream},
                    src, dst, ids, ids_s0, desc, signs, signs_s1, io, io_s1, len, e.in_sig, e.in_mul, trellis_no_group{});
                return;
            }
            if (!ids && e.in_sig && !e.stage_ids && n_used == 1 && n_part == 1 && rot == 3072) {
                ggml_cuda_kernel_launch(trellis_rotate_in_kernel<true>, {grid, dim3(1024), 0, stream},
                    src, dst, ids, ids_s0, desc, signs, signs_s1, io, io_s1, len, e.in_sig, e.in_mul, trellis_no_group{});
                return;
            }
        }
    }
    switch (radix*100 + Q) {
        case 1201: launch(trellis_rot_kernel<12, 1, OUT, false, 1>, trellis_rot_kernel<12, 1, false, true, 1>); break;
        case 1202: launch(trellis_rot_kernel<12, 2, OUT, false, 1>, trellis_rot_kernel<12, 2, false, true, 1>); break;
        case 2001: launch(trellis_rot_kernel<20, 1, OUT, false, 1>, trellis_rot_kernel<20, 1, false, true, 1>); break;
        case  101: launch(trellis_rot_kernel<1, 1, OUT, false, 1>,  trellis_rot_kernel<1, 1, false, true, 1>);  break;
        case  102: launch(trellis_rot_kernel<1, 2, OUT, false, 1>,  trellis_rot_kernel<1, 2, false, true, 1>);  break;
        case  104: launch(trellis_rot_kernel<1, 4, OUT, false, 1>,  trellis_rot_kernel<1, 4, false, true, 1>);  break;
        case  108: launch(trellis_rot_kernel<1, 8, OUT, false, 1>,  trellis_rot_kernel<1, 8, false, true, 1>);  break;
        case  116: launch(trellis_rot_kernel<1, 16, OUT, false, 1>, trellis_rot_kernel<1, 16, false, true, 1>); break;
        default: GGML_ABORT("trellis: unsupported rotation block %d", rot);
    }
#undef TRELLIS_ROT_ARGS
}

// slot lists grouped by expert: uniq[k] is the k-th used expert, its slots are lists[offs[k] .. offs[k + 1]); one block, each thread owns a run of consecutive experts
#define TRELLIS_LIST_THREADS 256
static __global__ void __launch_bounds__(TRELLIS_LIST_THREADS) trellis_lists_kernel(
        const int32_t * __restrict__ ids, const int64_t s0, const int64_t s1, const int n_used, const int n_slot,
        const int n_exp, int32_t * __restrict__ uniq, int32_t * __restrict__ offs, int32_t * __restrict__ lists,
        int32_t * __restrict__ n_uniq) {
    extern __shared__ int32_t cnt[];
    int32_t * pos = cnt + n_exp;
    __shared__ int32_t wsum[2][TRELLIS_LIST_THREADS/WARP_SIZE];

    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        cnt[e] = 0;
    }
    __syncthreads();
    for (int slot = threadIdx.x; slot < n_slot; slot += blockDim.x) {
        atomicAdd(&cnt[trellis_expert(ids, slot, n_used, s0, s1)], 1);
    }
    __syncthreads();

    const int per = (n_exp + blockDim.x - 1)/blockDim.x;
    const int e0  = min(n_exp, (int) threadIdx.x*per);
    const int e1  = min(n_exp, e0 + per);
    int c = 0;
    int u = 0;
    for (int e = e0; e < e1; ++e) {
        c += cnt[e];
        u += cnt[e] > 0;
    }
    // exclusive scan of (c, u) over the threads
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    int ci = c;
    int ui = u;
#pragma unroll
    for (int o = 1; o < WARP_SIZE; o *= 2) {
        const int cv = __shfl_up_sync(0xffffffff, ci, o);
        const int uv = __shfl_up_sync(0xffffffff, ui, o);
        if (lane >= o) {
            ci += cv;
            ui += uv;
        }
    }
    if (lane == WARP_SIZE - 1) {
        wsum[0][warp] = ci;
        wsum[1][warp] = ui;
    }
    __syncthreads();
    int cb = 0;
    int ub = 0;
    for (int w = 0; w < warp; ++w) {
        cb += wsum[0][w];
        ub += wsum[1][w];
    }
    int off = cb + ci - c;
    int k   = ub + ui - u;
    for (int e = e0; e < e1; ++e) {
        pos[e] = off;
        if (cnt[e] > 0) {
            uniq[k] = e;
            offs[k] = off;
            ++k;
            off += cnt[e];
        }
    }
    if (threadIdx.x == blockDim.x - 1) {
        offs[k]  = off;
        *n_uniq = k;
    }
    __syncthreads();
    for (int slot = threadIdx.x; slot < n_slot; slot += blockDim.x) {
        const int e = trellis_expert(ids, slot, n_used, s0, s1);
        lists[atomicAdd(&pos[e], 1)] = slot;
    }
}

// reads the 16-bit states of a tail-biting stream of tw words, starting at bit p0
struct trellis_reader {
    const uint16_t * w;
    uint32_t tw;
    uint32_t wi;
    uint64_t buf;
    int      avail;

    __device__ __forceinline__ uint32_t load() {
        const uint32_t v = __ldg(w + wi);
        wi = wi + 1 == tw ? 0 : wi + 1;
        return v;
    }

    __device__ __forceinline__ void init(const uint16_t * w_, uint32_t tw_, uint32_t p0) {
        w   = w_;
        tw  = tw_;
        wi  = p0 >> 4;
        buf = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            buf = (buf << 16) | load();
        }
        buf <<= p0 & 15;
        avail = 64 - (p0 & 15);
    }

    __device__ __forceinline__ uint32_t next(int bits) {
        const uint32_t s = (uint32_t) (buf >> 48);
        buf <<= bits;
        avail -= bits;
        if (avail <= 48) {
            buf |= (uint64_t) load() << (48 - avail);
            avail += 16;
        }
        return s;
    }
};

struct trellis_mat {
    const uint16_t * codes;  // first word of the matrix
    const half     * gamma;
    const half     * tb;     // codebook
    const float    * rbs;
    int      bits;
    uint32_t a0;
    uint32_t a1;
    bool     colg;
    int      rbs_g;
};

// row i of tile (a, b), without the tile scale: 16 weights into wv
template <int KIND>
static __device__ __forceinline__ void trellis_row(
        const trellis_mat & M, const float * tab, int m, int n, int Nb, int a, int b, int i, float * wv, float & f) {
    if (KIND == GGML_TRELLIS_KIND_NVFP4) {
        const uint8_t * fq = (const uint8_t *) M.codes;
        const int64_t   o  = (int64_t) (a*16 + i)*n + b*16;
        f = trellis_e4m3(__ldg(fq + (int64_t) m*n/2 + o/16));
        const uint8_t * q = fq + o/2;
#if GGML_CUDA_CC_IS_AMPERE_CLASS(__CUDA_ARCH__) || __CUDA_ARCH__ == GGML_CUDA_CC_HOPPER || __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL_SM100
        // All E2M1 values have a zero low byte in half precision. The three
        // magnitude bits select the high byte and the fourth supplies its sign.
        // Four selectors fit in a uint16_t. Load all four words together on
        // aligned rows. A trellis code stream guarantees uint16_t alignment.
        uint2 words;
        if ((uintptr_t) q % sizeof(uint2) == 0) {
            words = __ldg((const uint2 *) q);
        } else {
            const uint16_t * w = (const uint16_t *) q;
            words.x = (uint32_t) __ldg(w + 0) | ((uint32_t) __ldg(w + 1) << 16);
            words.y = (uint32_t) __ldg(w + 2) | ((uint32_t) __ldg(w + 3) << 16);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t code = (j < 2 ? words.x : words.y) >> (16*(j % 2));
            const uint32_t mag  = __byte_perm(0x3e3c3800u, 0x46444240u, code);
            const uint32_t sign = __byte_perm(0, 0x80808080u, code >> 1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t bits = ((mag | sign) >> (8*k)) << 8;
                wv[4*j + k] = __half2float(__ushort_as_half(bits));
            }
        }
#else
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t by = __ldg(q + j);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t nib = h ? by >> 4 : by & 15;
                const uint32_t mg  = nib & 7;
                const float v = mg < 4 ? 0.5f*mg : mg == 4 ? 2.0f : mg == 5 ? 3.0f : mg == 6 ? 4.0f : 6.0f;
                wv[2*j + h] = nib & 8 ? -v : v;
            }
        }
#endif
        return;
    }
    constexpr int V  = KIND == GGML_TRELLIS_KIND_HASH ? 1 : 4;
    const uint32_t tw = (uint32_t) ((256/V)*M.bits/16);
    const int Mb = m/16;
    const int s  = a + b;
    const int wi = M.colg ? b : s <= Nb - 1 ? Mb + Nb - 1 - s : Mb + Nb - 2 - s;
    f = __half2float(M.gamma[wi]);
    if (M.rbs) {
        f *= M.rbs[(int64_t) (a*16 + i)*M.rbs_g + (b*16)/(n/M.rbs_g)];
    }
    const uint16_t * tile = M.codes + (int64_t) (a*Nb + b)*tw;
    trellis_reader rd;
    rd.init(tile, tw, (uint32_t) ((256/V/16)*i*M.bits));
    if (KIND == GGML_TRELLIS_KIND_HASH) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t st = rd.next(M.bits);
            wv[j] = tab[(((st*M.a0) & 0xFFFF) >> 10) + (((st*M.a1) & 0xFFFF) >> 10)];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t h = trellis_vhash(rd.next(M.bits), M.a0, M.a1);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                wv[4*j + v] = tab[(h >> 8*v) & 255];
            }
        }
    }
}

// A 128-byte VHASH row lets two full expert tiles reside on one SM80.
// On SM90 and newer a padded 256-byte row makes the address a single PRMT.
#if __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
static constexpr bool TRELLIS_MMT_PAD_VHASH = true;
#else
static constexpr bool TRELLIS_MMT_PAD_VHASH = false;
#endif

// the 16 weights of row i of a tile from the row's three 32-bit code words w (the stream is 16-bit words, most significant bit first, and wraps around the tile), without the tile scale
template <int KIND, int BITS, bool WIDE = false>
static __device__ __forceinline__ void trellis_row_decode(const trellis_mat & M, const half * tabr, const int i, const uint32_t * w, float * wv) {
    constexpr int V = KIND == GGML_TRELLIS_KIND_HASH ? 1 : 4;
    constexpr int S = 16/V;  // states in a tile row
    // a row starts at bit S*BITS*i, so its offset in a 32-bit word is a multiple of g = gcd(S*BITS, 32)
    constexpr int G     = (S*BITS) % 32 == 0 ? 32 : (S*BITS) % 16 == 0 ? 16 : (S*BITS) % 8 == 0 ? 8 : (S*BITS) % 4 == 0 ? 4 : (S*BITS) % 2 == 0 ? 2 : 1;
    constexpr int MAXSH = 32 - G;
    static_assert((S - 1)*BITS + 16 + MAXSH <= 96, "three words cover a row");
    const uint32_t sh = ((uint32_t) (S*BITS)*i) & 31;
    const uint32_t v[3] = { __byte_perm(w[0], 0, 0x1032), __byte_perm(w[1], 0, 0x1032), __byte_perm(w[2], 0, 0x1032) };
    const uint32_t u[3] = { __funnelshift_l(v[1], v[0], sh), __funnelshift_l(v[2], v[1], sh), v[2] << sh };

#pragma unroll
    for (int j = 0; j < S; ++j) {
        const int o = j*BITS;
        const int k = o >> 5;
        const int r = o & 31;
        const uint32_t st = r <= 16 ? (u[k] >> (16 - r)) & 0xFFFF : __funnelshift_l(u[k + 1], u[k], r) >> 16;
        if constexpr (WIDE) {
            // Same lane-private layout as the lean decoder. Float entries occupy distinct banks.
            const int lane = threadIdx.x % WARP_SIZE;
            if constexpr (KIND == GGML_TRELLIS_KIND_HASH) {
                const uint32_t idx = ((st*(M.a0 << 16)) >> 26) + ((st*(M.a1 << 16)) >> 26);
                wv[j] = ((const float *) tabr)[idx*WARP_SIZE + lane];
            } else {
                // PRMT supplies a byte index in the high byte and a lane offset
                // in the low byte. Scale both together for unpadded rows.
                constexpr int shift = TRELLIS_MMT_PAD_VHASH ? 0 : 1;
                const int offset = lane*(4 << shift);
                const char * t = (const char *) tabr;
                const uint32_t a = st*M.a0;
                const uint32_t b = st*M.a1;
                wv[4*j + 0] = *(const float *) (t + (__byte_perm(a, offset, 0x5524) >> shift));
                wv[4*j + 1] = *(const float *) (t + (__byte_perm(a, offset, 0x5534) >> shift));
                wv[4*j + 2] = *(const float *) (t + (__byte_perm(b, offset, 0x5524) >> shift));
                wv[4*j + 3] = *(const float *) (t + (__byte_perm(b, offset, 0x5534) >> shift));
            }
        } else if (KIND == GGML_TRELLIS_KIND_HASH) {
            const uint32_t idx = (((st*M.a0) & 0xFFFF) >> 10) + (((st*M.a1) & 0xFFFF) >> 10);
            wv[j] = __half2float(tabr[idx*WARP_SIZE + (threadIdx.x % WARP_SIZE)]);
        } else {
            const uint32_t h = trellis_vhash(st, M.a0, M.a1);
#pragma unroll
            for (int vv = 0; vv < 4; ++vv) {
                const uint32_t idx = __byte_perm(h, 0, 0x4440 + vv);
                wv[4*j + vv] = __half2float(tabr[idx*WARP_SIZE + (threadIdx.x % WARP_SIZE)]);
            }
        }
    }
}

// row i of tile (a, b) with BITS known at compile time: the row's bits come in three 32-bit loads and each state is one or two constant shifts; the hash table is replicated per lane (tabr[idx*32 + lane])
template <int KIND, int BITS>
static __device__ __forceinline__ void trellis_row_fast(
        const trellis_mat & M, const half * tabr, int m, int n, int Nb, int a, int b, int i,
        float * wv, float & f, const uint32_t * cw, const int b_beg) {
    constexpr int V    = KIND == GGML_TRELLIS_KIND_HASH ? 1 : 4;
    constexpr int S    = 16/V;                // states in a tile row
    constexpr int TW32 = (256/V)*BITS/32;     // 32-bit words in a tile
    static_assert(((256/V)*BITS) % 32 == 0, "a tile holds whole 32-bit words");

    const int Mb = m/16;
    const int s  = a + b;
    const int wi = M.colg ? b : s <= Nb - 1 ? Mb + Nb - 1 - s : Mb + Nb - 2 - s;
    f = __half2float(M.gamma[wi]);
    if (M.rbs) {
        f *= M.rbs[(int64_t) (a*16 + i)*M.rbs_g + (b*16)/(n/M.rbs_g)];
    }

    uint32_t q = ((uint32_t) (S*BITS)*i) >> 5;
    uint32_t v[3];
    if (cw) {
        // the block's words of this strip, staged in shared memory
        const uint32_t * tile = cw + (b - b_beg)*TW32;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            v[k] = tile[q];
            q = q + 1 == TW32 ? 0 : q + 1;
        }
    } else {
        const uint32_t * tile = (const uint32_t *) (M.codes + (int64_t) (a*Nb + b)*TW32*2);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            v[k] = __ldg(tile + q);
            q = q + 1 == TW32 ? 0 : q + 1;
        }
    }
    trellis_row_decode<KIND, BITS>(M, tabr, i, v, wv);
}

// one 16-row strip of one matrix for the slots sl[0 .. cnt): thread (tl, i) decodes row i of tiles b_beg + tl, b_beg + tl + TRELLIS_MM_TILES, ..., then the tile lanes are reduced
template <int KIND, int BITS, int NS>
static __device__ __forceinline__ void trellis_strip(
        const trellis_mat & M, const float * tab, const half * tabr, const float * xr, float * z,
        const int * sl, const int cnt, const int m, const int n, const int n_part, const int n_slot,
        const int a, const int p, const int sp, const int b_beg, const int b_end, float (*red)[16][NS],
        const uint32_t * cw) {

    const int Nb = n/16;
    const int tl = threadIdx.x / 16;
    const int i  = threadIdx.x % 16;

    for (int g0 = 0; g0 < cnt; g0 += NS) {
        const int ns = min(NS, cnt - g0);

        int xo[NS];
#pragma unroll
        for (int k = 0; k < NS; ++k) {
            const int slot = k < ns ? (sl ? sl[g0 + k] : g0 + k) : 0;
            xo[k] = (slot*n_part + p)*n;
        }

        float acc[NS] = { 0.0f };

#pragma unroll 2
        for (int b = b_beg + tl; b < b_end; b += TRELLIS_MM_TILES) {
            float wv[16];
            float f;
            if constexpr (BITS == 0 || KIND == GGML_TRELLIS_KIND_NVFP4) {
                trellis_row<KIND>(M, tab, m, n, Nb, a, b, i, wv, f);
            } else {
                trellis_row_fast<KIND, BITS>(M, tabr, m, n, Nb, a, b, i, wv, f, cw, b_beg);
            }
#pragma unroll
            for (int k = 0; k < NS; ++k) {
                if (k < ns) {
                    const float4 * x4 = (const float4 *) (xr + (xo[k] + b*16));
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 xv = x4[j];
                        dot += wv[4*j + 0]*xv.x + wv[4*j + 1]*xv.y + wv[4*j + 2]*xv.z + wv[4*j + 3]*xv.w;
                    }
                    acc[k] += f*dot;
                }
            }
        }

#pragma unroll
        for (int k = 0; k < NS; ++k) {
            acc[k] += __shfl_xor_sync(0xffffffff, acc[k], 16);
        }
        if (tl % 2 == 0) {
#pragma unroll
            for (int k = 0; k < NS; ++k) {
                red[tl/2][i][k] = acc[k];
            }
        }
        __syncthreads();
        if (threadIdx.x < 16*NS) {
            const int ii = threadIdx.x % 16;
            const int k  = threadIdx.x / 16;
            if (k < ns) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < TRELLIS_MM_TILES/2; ++w) {
                    sum += red[w][ii][k];
                }
                const int slot = sl ? sl[g0 + k] : g0 + k;
                z[(((int64_t) sp*n_slot + slot)*n_part + p)*m + a*16 + ii] = sum;
            }
        }
        __syncthreads();
    }
}

#define TRELLIS_MM_SMALL 64  // up to this many slots the blocks find their expert's slots themselves

// z[split, slot, p, a*16 + i] = sum over the split's tiles b of T[a*16 + i, b*16 .. b*16 + 15] . xr[slot, p, b*16 ..], grid (Mb, n_part, n_z*n_split).
// Without ids n_z = 1; with lists z picks the k-th used expert; with few slots z picks a slot and the block works for its expert unless an earlier slot has the same one.
template <int NS>
static __global__ void __launch_bounds__(TRELLIS_MM_TILES*16, NS == 1 ? 8 : NS == 2 ? 6 : 4) trellis_mm_kernel(
        const uint16_t * __restrict__ codes, const int32_t * __restrict__ desc, const half * __restrict__ gamma,
        const half * __restrict__ lut, const float * xr, float * z,
        const float * __restrict__ rbs, const int32_t * ids, const int64_t ids_s0, const int64_t ids_s1,
        const int32_t * uniq, const int32_t * offs, const int32_t * lists,
        const int32_t * n_uniq, const int n_used,
        const int m, const int n, const int n_part, const int n_slot, const int n_split, const int tps, const int rbs_g,
        const int cw_off, const int cw_cap) {
    // PDL: the slot lists, descriptor and tables come from inputs the previous kernel waited for, so they are read while it runs; the rotated inputs after it
    __shared__ float tab[256];
    __shared__ int   sl_s[TRELLIS_MM_SMALL];
    __shared__ int   s_cnt;
    __shared__ int   s_dup;

    const int Mb = m/16;
    const int Nb = n/16;
    const int a  = blockIdx.x;
    const int p  = blockIdx.y;
    const int kz = blockIdx.z / n_split;
    const int sp = blockIdx.z % n_split;

    int e   = 0;
    int cnt = n_slot;
    const int * sl = nullptr;
    if (uniq) {
        if (kz >= *n_uniq) {
            return;
        }
        e   = uniq[kz];
        sl  = lists + offs[kz];
        cnt = offs[kz + 1] - offs[kz];
    } else if (ids) {
        e = trellis_expert(ids, kz, n_used, ids_s0, ids_s1);
        if (threadIdx.x == 0) {
            s_cnt = 0;
            s_dup = 0;
        }
        __syncthreads();
        for (int j = threadIdx.x; j < n_slot; j += blockDim.x) {
            if (trellis_expert(ids, j, n_used, ids_s0, ids_s1) == e) {
                if (j < kz) {
                    s_dup = 1;
                }
                sl_s[atomicAdd(&s_cnt, 1)] = j;
            }
        }
        __syncthreads();
        if (s_dup) {
            return;
        }
        sl  = sl_s;
        cnt = s_cnt;
    }

    const int im = e*n_part + p;
    const int32_t * d = desc + im*GGML_TRELLIS_DESC;
    const int kind = d[0];

    trellis_mat M;
    M.codes = codes + (uint32_t) d[2];
    M.gamma = gamma + (int64_t) im*(Mb + Nb);
    M.tb    = lut + (uint32_t) d[3];
    M.rbs   = rbs;
    M.bits  = d[1];
    M.a0    = (uint32_t) d[4];
    M.a1    = (uint32_t) d[5];
    M.colg  = d[6] == 1;
    M.rbs_g = rbs_g;

    extern __shared__ half tabr[];  // the table once per lane, n_tab*WARP_SIZE entries
    if (kind == GGML_TRELLIS_KIND_HASH || kind == GGML_TRELLIS_KIND_VHASH) {
        const int n_tab = kind == GGML_TRELLIS_KIND_HASH ? 127 : 256;
        for (int k = threadIdx.x; k < n_tab; k += blockDim.x) {
            tab[k] = __half2float(M.tb[k]);
        }
        __syncthreads();
        // replicate from shared memory, 8 lanes' copies per 16-byte store (one global read per entry)
        uint4 * t4 = (uint4 *) tabr;
        for (int w = threadIdx.x; w < n_tab*(WARP_SIZE/8); w += blockDim.x) {
            const half2    h = __float2half2_rn(tab[w / (WARP_SIZE/8)]);
            const uint32_t u = *(const uint32_t *) &h;
            t4[w] = make_uint4(u, u, u, u);
        }
        __syncthreads();
    }

    const int b_beg = sp*tps;
    const int b_end = min(Nb, b_beg + tps);

    // the code words of the block's tiles [b_beg, b_end) of strip a go to shared memory by async copies issued before the PDL wait
    const uint32_t * cw = nullptr;
    if (cw_off >= 0 && kind != GGML_TRELLIS_KIND_NVFP4) {
        const int      tw32 = (kind == GGML_TRELLIS_KIND_HASH ? 256 : 64)*M.bits/32;
        const uint32_t * src = (const uint32_t *) M.codes + (int64_t) (a*Nb + b_beg)*tw32;
        const int      head = (int) (((uintptr_t) src & 15)/4);  // words before src in its 16-byte chunk
        const uint32_t * s16 = src - head;
        const int      n16  = (head + (b_end - b_beg)*tw32 + 3)/4;
        if (4*n16 <= cw_cap) {
            uint32_t * buf = (uint32_t *) ((char *) tabr + cw_off);
            const unsigned int dst = ggml_cuda_cvta_generic_to_shared(buf);
            for (int k = threadIdx.x; k < n16; k += blockDim.x) {
                cp_async_cg_16<0>(dst + 16*k, s16 + 4*k);
            }
            cw = buf + head;
        }
    }

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    if (cw) {
        cp_async_wait_all();
        __syncthreads();
    }

    __shared__ float red[TRELLIS_MM_TILES/2][16][NS];
#define TRELLIS_STRIP(K_, B_) trellis_strip<K_, B_, NS>(M, tab, tabr, xr, z, sl, cnt, m, n, n_part, n_slot, a, p, sp, b_beg, b_end, red, cw)
    constexpr int H = GGML_TRELLIS_KIND_HASH;
    constexpr int C = GGML_TRELLIS_KIND_VHASH;
    switch (kind*16 + M.bits) {
        case H*16 +  1: TRELLIS_STRIP(H,  1); break;
        case H*16 +  2: TRELLIS_STRIP(H,  2); break;
        case H*16 +  3: TRELLIS_STRIP(H,  3); break;
        case H*16 +  4: TRELLIS_STRIP(H,  4); break;
        case C*16 +  2: TRELLIS_STRIP(C,  2); break;
        case C*16 +  3: TRELLIS_STRIP(C,  3); break;
        case C*16 +  4: TRELLIS_STRIP(C,  4); break;
        case C*16 +  5: TRELLIS_STRIP(C,  5); break;
        case C*16 +  6: TRELLIS_STRIP(C,  6); break;
        case C*16 +  7: TRELLIS_STRIP(C,  7); break;
        case C*16 +  8: TRELLIS_STRIP(C,  8); break;
        case C*16 +  9: TRELLIS_STRIP(C,  9); break;
        case C*16 + 10: TRELLIS_STRIP(C, 10); break;
        default:
            // other state widths take the general decoder
            switch (kind) {
                case H:  TRELLIS_STRIP(H, 0); break;
                case C:  TRELLIS_STRIP(C, 0); break;
                default: TRELLIS_STRIP(GGML_TRELLIS_KIND_NVFP4, 0); break;
            }
            break;
    }
#undef TRELLIS_STRIP
}

// Lean decode, one token per matrix: a persistent grid of blocks (16 tile lanes x 16 rows) walks items (slot, part, group of R strips, column split); thread (tl, i) decodes row i of the R strips at tiles b_beg + tl, b_beg + tl + 16, ...
// Shared memory, one column per lane: BOTH: float [256][64], kind 3 table in columns 0..31, V1 table in columns 32..63 of rows 0..126, x in columns 32..63 of rows 128..255 (64 KB); V1 only: float [128][32] V1 table, then x.
#define TRELLIS_LEAN_THREADS 256
#define TRELLIS_LEAN_TILES   16
#define TRELLIS_LEAN_XMAX    4096
#define TRELLIS_LEAN_V1_TAB  (128*32*4)
#define TRELLIS_LEAN_X_BOTH  (128*256 + 128)

template <bool CLEAN>
static __device__ __forceinline__ uint32_t trellis_lean_state(const uint32_t * u, const int o) {
    const int k = o >> 5;
    const int r = o & 31;
    uint32_t s;
    if (r == 16) {
        s = u[k];
    } else if (r < 16) {
        s = u[k] >> (16 - r);
    } else {
        s = __funnelshift_r(u[k + 1], u[k], 48 - r);
    }
    return CLEAN && r != 0 ? s & 0xFFFFu : s;
}

// byte offset of x value e of the item's slice in the lean shared memory
template <bool BOTH>
static __device__ __forceinline__ int trellis_lean_xoff(const int e) {
    return BOTH ? TRELLIS_LEAN_X_BOTH + (e >> 5)*256 + (e & 31)*4 : TRELLIS_LEAN_V1_TAB + e*4;
}

// Replicate each codebook entry across the warp to keep lookups bank
// conflict free. Eight adjacent lanes load the same value and write a row
// in one coalesced store, with no shuffle between the load and store.
template <int KIND, bool BOTH, int NT>
static __device__ __forceinline__ void trellis_lean_fill(float4 * tlean, const half * __restrict__ tb) {
    constexpr int NE = KIND == GGML_TRELLIS_KIND_HASH ? 127 : 256;
    constexpr int RS = BOTH ? 16 : 8;  // float4 per row
    constexpr int C0 = KIND == GGML_TRELLIS_KIND_HASH && BOTH ? 8 : 0;
    constexpr int Q  = (NE*8 + NT - 1)/NT;
    const int c  = threadIdx.x % 8;
    const int e0 = threadIdx.x / 8;
    float v[Q];
#pragma unroll
    for (int k = 0; k < Q; ++k) {
        const int e = e0 + k*(NT/8);
        v[k] = e < NE ? __half2float(tb[e]) : 0.0f;
    }
#pragma unroll
    for (int k = 0; k < Q; ++k) {
        const int e = e0 + k*(NT/8);
        const float x = v[k];
        if (e < NE) {
            tlean[e*RS + C0 + c] = make_float4(x, x, x, x);
        }
    }
}

// the item's x slice (n4 float4 from xs) into the lean shared memory, all loads in flight (cp.async where available); wait with trellis_lean_stage_x_wait before the barrier
template <bool BOTH, int NT>
static __device__ __forceinline__ void trellis_lean_stage_x(float4 * tlean, const float * xs, const int n4) {
    const float4 * x4 = (const float4 *) xs;
    for (int k = threadIdx.x; k < n4; k += NT) {
#ifdef CP_ASYNC_AVAILABLE
        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared((char *) tlean + trellis_lean_xoff<BOTH>(4*k)), x4 + k);
#else
        *(float4 *) ((char *) tlean + trellis_lean_xoff<BOTH>(4*k)) = x4[k];
#endif // CP_ASYNC_AVAILABLE
    }
}

static __device__ __forceinline__ void trellis_lean_stage_x_wait() {
#ifdef CP_ASYNC_AVAILABLE
    cp_async_wait_all();
#endif // CP_ASYNC_AVAILABLE
}

// tile scales of an item in shared memory: gs[k] is the scale of tile (ag + r, b) for k = (b - b_beg) + r (diagonal index ag + r + b), or with colg of tile column b_beg + k; indices of strips past the last one are clamped
#define TRELLIS_LEAN_GMAX (TRELLIS_LEAN_XMAX/16 + 4)

static __device__ __forceinline__ int trellis_lean_gidx(
        const bool colg, const int Mb, const int Nb, const int ag, const int b_beg, const int k) {
    if (colg) {
        return b_beg + k;
    }
    const int sw = ag + b_beg + k;
    return max(sw <= Nb - 1 ? Mb + Nb - 1 - sw : Mb + Nb - 2 - sw, 0);
}

// the R strips ag .. ag + R - 1 (clamped to the last strip; rows past m are not stored) of matrix M over tiles [b_beg, b_end), x from global or shared memory, scales from shared memory; zo[row] = the row's sum
template <int KIND, int BITS, int R, int PF, bool BOTH, bool RBS, int TILES, bool LATE, int STRIP_GROUPS, bool DIRECT, int PASSES = 0>
static __device__ __forceinline__ void trellis_lean_strips(
        const uint16_t * codes, const float * gs, const float * rbs, const uint32_t a0, const uint32_t a1,
        const bool colg, const int rbs_g, float * zo, const int m, const int n, const int ag,
        const int b_beg, const int b_end, float (*red)[16*R], const float inv_gw, const float * xp) {
    // the kernel's dynamic shared memory, named here so that the table reads address it directly
    extern __shared__ float4 tlean[];
    const char * tsm = (const char *) tlean;
    constexpr bool V1   = KIND == GGML_TRELLIS_KIND_HASH;
    constexpr int  V    = V1 ? 1 : 4;
    constexpr int  S    = 16/V;
    constexpr int  TW32 = (256/V)*BITS/32;
    static_assert(((256/V)*BITS) % 32 == 0, "a tile holds whole 32-bit words");
    constexpr int G     = (S*BITS) % 32 == 0 ? 32 : (S*BITS) % 16 == 0 ? 16 : (S*BITS) % 8 == 0 ? 8 : (S*BITS) % 4 == 0 ? 4 : (S*BITS) % 2 == 0 ? 2 : 1;
    static_assert((S - 1)*BITS + 16 + 32 - G <= 96, "three words cover a row");

    const int Mb = m/16;
    const int Nb = n/16;
    const int it = STRIP_GROUPS == 1 ? (int) threadIdx.x : (int) threadIdx.x % (16*TILES);
    const int tl = it / 16;
    const int i  = threadIdx.x % 16;
    const uint32_t lane4 = (threadIdx.x % WARP_SIZE)*4 + (V1 && BOTH ? 128 : 0);
    // V1: the shared-window address of the lane's column, so that an entry's address is one multiply-add
    const uint32_t lsh = (uint32_t) __cvta_generic_to_shared(tlean) + lane4;
    const uint32_t p0 = (uint32_t) (S*BITS)*i;
    const uint32_t sh = p0 & 31;
    const uint32_t q0 = p0 >> 5;
    const uint32_t q1 = q0 + 1 == TW32 ? 0 : q0 + 1;
    const uint32_t q2 = q1 + 1 == TW32 ? 0 : q1 + 1;
    const uint32_t A0 = V1 ? a0 << 16 : a0;
    const uint32_t A1 = V1 ? a1 << 16 : a1;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    const uint32_t * cw = (const uint32_t *) codes;

    // row i's code words q0, q1, q2 (q1, q2 wrap around the tile) as offsets from q0's address; the identity shuffles keep ptxas from recomputing them in the tile loop
    const int qw  = __shfl_sync(0xffffffff, (int) q0, threadIdx.x % WARP_SIZE);
    const int qd1 = __shfl_sync(0xffffffff, (int) q1 - (int) q0, threadIdx.x % WARP_SIZE);
    const int qd2 = __shfl_sync(0xffffffff, (int) q2 - (int) q0, threadIdx.x % WARP_SIZE);
    auto load = [&](const int r, const int b, uint32_t (&v)[3]) {
        const uint32_t * w = cw + ((uint32_t) (min(ag + r, Mb - 1)*Nb + b)*TW32 + qw);
        v[0] = __ldg(w);
        v[1] = __ldg(w + qd1);
        // Account for the row's maximum starting bit offset when it is not word-aligned.
        v[2] = (S - 1)*BITS + 16 + 32 - G > 64 ? __ldg(w + qd2) : 0;
    };

    // PF 1: each strip's words for the next tile load as soon as the current ones are unpacked (a whole tile ahead, no extra registers)
    uint32_t vr[R][3];
    const int b0 = b_beg + tl;

    // With four bits per value a 16-value row is exactly one uint2.
    // Keep up to two passes in registers. Load their packed words while
    // the preceding kernel rotates the input, then follow the usual dot
    // product and reduction order. The caller checks alignment and length.
    constexpr int LOOKAHEAD = PASSES < 2 ? PASSES : 2;
    uint2 rows[LOOKAHEAD ? LOOKAHEAD*R : 1];
    if constexpr (PASSES) {
        // The following rotation can begin loading signs while the packed
        // codes and activation are still in flight. It waits for the partial
        // sums before consuming them.
        ggml_cuda_pdl_lc();
        static_assert(V1 && BITS == 4 && DIRECT && LATE && PF == 0 && STRIP_GROUPS == 1);
#pragma unroll
        for (int k = 0; k < LOOKAHEAD; ++k) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t tile = min(ag + r, Mb - 1)*Nb + b0 + k*TILES;
                const uint2 * p = (const uint2 *) codes + (size_t) tile*16 + i;
                uint2 & row = rows[k*R + r];
                asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(row.x), "=r"(row.y) : "l"(p));
            }
        }
    } else if (PF == 1 && b0 < b_end) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            load(r, b0, vr[r]);
        }
    }

    // Only the activation depends on the preceding rotation. Start loading
    // the first tile of each strip before waiting for that activation.
    if constexpr (LATE) {
        if constexpr (DIRECT) {
            // The lookup table and tile scales are independent of xp.
            __syncthreads();
        }
        ggml_cuda_pdl_sync();
        if constexpr (STRIP_GROUPS == 1 && PASSES == 0) {
            ggml_cuda_pdl_lc();
        }
        if constexpr (!DIRECT) {
            trellis_lean_stage_x<BOTH, TILES*16*STRIP_GROUPS>(tlean, xp + b_beg*16, (b_end - b_beg)*4);
            trellis_lean_stage_x_wait();
            __syncthreads();
        }
    }

    auto accumulate = [&](const int b) {
        if (PASSES == 0 && PF != 1) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                load(r, b, vr[r]);
            }
        }
        const bool more = PF == 1 && b + TILES < b_end;
        int gi = 0;
        if (RBS) {
            // (b*16)/(n/rbs_g) without a division: exact, the quotient is far from the next integer (n < 2^22)
            gi = (int) __fmul_rn(__fadd_rn((float) (b*16), 0.5f), inv_gw);
        }
        const float4 * x4 = DIRECT ? (const float4 *) (xp + b*16) :
                                     (const float4 *) (tsm + trellis_lean_xoff<BOTH>((b - b_beg)*16));
        const float4 xq[4] = { x4[0], x4[1], x4[2], x4[3] };
        auto unpack = [&](const int r, uint32_t (&u)[3]) {
            // the stream is 16-bit words, most significant bit first, and wraps around the tile
            if constexpr (PASSES) {
                const int pass = (b - b0)/TILES;
                const uint32_t tile = min(ag + r, Mb - 1)*Nb + b;
                const uint2 row = pass < LOOKAHEAD ? rows[pass*R + r] : __ldg((const uint2 *) codes + (size_t) tile*16 + i);
                vr[r][0] = row.x;
                vr[r][1] = row.y;
                // The final three windows reach into the next row. Wrap
                // within the 16 lanes that read this tile, including row 15.
                vr[r][2] = __shfl_sync(0xffffffffu, row.x, (i + 1) % 16, 16);
            }
            const uint32_t v0 = __byte_perm(vr[r][0], 0, 0x1032);
            const uint32_t v1 = __byte_perm(vr[r][1], 0, 0x1032);
            const uint32_t v2 = __byte_perm(vr[r][2], 0, 0x1032);
            u[0] = __funnelshift_l(v1, v0, sh);
            u[1] = __funnelshift_l(v2, v1, sh);
            u[2] = v2 << sh;
            if (more) {
                load(r, b + TILES, vr[r]);
            }
        };
        auto weight = [&](const uint32_t * u, const int j) {
            // The hash discards the high 16 bits of the state.
            const uint32_t st  = trellis_lean_state<false>(u, j*BITS);
            const uint32_t idx = ((st*A0) >> 26) + ((st*A1) >> 26);
            float w;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(w) : "r"(idx*(BOTH ? 256 : 128) + lsh));
            return w;
        };

        // Two strips use the same input vector. Each lane of the paired
        // FMA accumulates a different row in the original column order.
#if __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL_SM100 && CUDART_VERSION >= 12080
        if constexpr (V1 && (PASSES || STRIP_GROUPS == 2)) {
            static_assert(R % 2 == 0 && !RBS);
#pragma unroll
            for (int r = 0; r < R; r += 2) {
                uint32_t u[3], v[3];
                unpack(r, u);
                unpack(r + 1, v);
                float2 dot = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float4 & xv = xq[j/4];
                    const float x = j % 4 == 0 ? xv.x : j % 4 == 1 ? xv.y : j % 4 == 2 ? xv.z : xv.w;
                    const float2 w = make_float2(weight(u, j), weight(v, j));
                    dot = __ffma2_rn(w, make_float2(x, x), dot);
                }
                const int k = b - b_beg + (colg ? 0 : r);
                acc[r]     = fmaf(gs[k],         dot.x, acc[r]);
                acc[r + 1] = fmaf(gs[k + !colg], dot.y, acc[r + 1]);
            }
        } else
#endif
        {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                uint32_t u[3];
                unpack(r, u);
                float dot = 0.0f;
                if (V1) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float4 & xv = xq[j/4];
                        dot = fmaf(weight(u, j), j % 4 == 0 ? xv.x : j % 4 == 1 ? xv.y : j % 4 == 2 ? xv.z : xv.w, dot);
                    }
                } else {
                    // __byte_perm(x, lane4, 0x5524) is byte 2 of x times 256 plus lane4: the entry's address in the lane's column (0x5534: byte 3)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t st = trellis_lean_state<true>(u, j*BITS);
                        const uint32_t x1 = st*A0;
                        const uint32_t x2 = st*A1;
                        const float4 & xv = xq[j];
                        dot = fmaf(*(const float *) (tsm + __byte_perm(x1, lane4, 0x5524)), xv.x, dot);
                        dot = fmaf(*(const float *) (tsm + __byte_perm(x1, lane4, 0x5534)), xv.y, dot);
                        dot = fmaf(*(const float *) (tsm + __byte_perm(x2, lane4, 0x5524)), xv.z, dot);
                        dot = fmaf(*(const float *) (tsm + __byte_perm(x2, lane4, 0x5534)), xv.w, dot);
                    }
                }
                const int a = min(ag + r, Mb - 1);
                float f = gs[(b - b_beg) + (colg ? 0 : r)];
                if (RBS) {
                    f *= rbs[(int64_t) (a*16 + i)*rbs_g + gi];
                }
                acc[r] = fmaf(f, dot, acc[r]);
            }
        }
    };
    if constexpr (PASSES) {
#pragma unroll
        for (int k = 0; k < PASSES; ++k) {
            accumulate(b0 + k*TILES);
        }
    } else {
        for (int b = b0; b < b_end; b += TILES) {
            accumulate(b);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffff, acc[r], 16);
        if (tl % 2 == 0) {
            red[tl/2][r*16 + i] = acc[r];
        }
    }
    __syncthreads();
    if (it < 16*R) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < TILES/2; ++w) {
            sum += red[w][it];
        }
        const int row = ag*16 + it;
        if (row < m) {
            zo[row] = sum;
        }
    }
    __syncthreads();
}

// the same item with the general row decoder (NVFP4, state widths without a fast path): x from global memory
template <int KIND, int R, int TILES, int STRIP_GROUPS>
static __device__ __forceinline__ void trellis_lean_strips_gen(
        const trellis_mat & M, const float * tab, const float * xp, float * zo, const int m, const int n, const int ag,
        const int b_beg, const int b_end, float (*red)[16*R]) {
    const int Mb = m/16;
    const int Nb = n/16;
    const int it = STRIP_GROUPS == 1 ? (int) threadIdx.x : (int) threadIdx.x % (16*TILES);
    const int tl = it / 16;
    const int i  = threadIdx.x % 16;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (int b = b_beg + tl; b < b_end; b += TILES) {
        const float4 * x4 = (const float4 *) (xp + b*16);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float wv[16];
            float f;
            trellis_row<KIND>(M, tab, m, n, Nb, min(ag + r, Mb - 1), b, i, wv, f);
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 xv = x4[j];
                dot += wv[4*j + 0]*xv.x + wv[4*j + 1]*xv.y + wv[4*j + 2]*xv.z + wv[4*j + 3]*xv.w;
            }
            acc[r] += f*dot;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffff, acc[r], 16);
        if (tl % 2 == 0) {
            red[tl/2][r*16 + i] = acc[r];
        }
    }
    __syncthreads();
    if (it < 16*R) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < TILES/2; ++w) {
            sum += red[w][it];
        }
        const int row = ag*16 + it;
        if (row < m) {
            zo[row] = sum;
        }
    }
    __syncthreads();
}

// z[split, slot, p, row] as trellis_mm_kernel writes it, for one token per matrix; a grid of resident blocks walks items ((slot*n_part + p)*ceil(Mb/R) + group)*n_split + split.
// With ids every slot is its own item. RBS: row-group scales (V1 only). GRP: the items of a group's members (trellis_group_lean_args) one after the other.
// Each strip group has NT threads. Groups in one block share the input and
// codebooks, but keep separate accumulators and reductions.
template <int R, int PREFETCH, bool BOTH, bool RBS, bool GRP = false, int NT = TRELLIS_LEAN_THREADS,
          bool SINGLE = false, int STRIP_GROUPS = 1>
static __global__ void __launch_bounds__(NT*STRIP_GROUPS, (STRIP_GROUPS == 2 ? 2 : 3*TRELLIS_LEAN_THREADS/NT)) trellis_mm_lean_kernel(
        const uint16_t * __restrict__ codes_a, const int32_t * __restrict__ desc_a, const half * __restrict__ gamma_a,
        const half * __restrict__ lut_a, const float * xr_a, float * z_a, const float * __restrict__ rbs_a,
        const int32_t * ids, const int64_t ids_s0, const int64_t ids_s1, const int n_used,
        const int m_a, const int n_a, const int n_part, const int n_slot, const int n_split_a, const int tps_a,
        const int rbs_g_a, const float inv_gw_a, const trellis_group_lean_t<GRP> grp) {
    static_assert(!SINGLE || (BOTH && !GRP && !RBS), "one item per block is for mixed expert matrices");
    static_assert(STRIP_GROUPS == 1 || (SINGLE && STRIP_GROUPS == 2 && R == 2), "only paired expert strips share a block");

    // Each half warp reads the same four vectors. On Hopper and SM100
    // direct loads after the dependency wait avoid staging a copy of x
    // in every block. Keep the shared-memory reservation unchanged so
    // the occupancy-based column splits and reduction order stay fixed.
#if __CUDA_ARCH__ == GGML_CUDA_CC_HOPPER || __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL_SM100
    constexpr bool DIRECT = true;
    constexpr int  PF     = R == 2 && BOTH && !GRP ? 1 : PREFETCH;
    constexpr bool LATE   = SINGLE || (R == 4 && !BOTH && (!GRP || __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL_SM100) && !RBS);
#else
    constexpr bool DIRECT = false;
    constexpr int  PF     = PREFETCH;
#    if GGML_CUDA_CC_IS_AMPERE_CLASS(__CUDA_ARCH__)
    constexpr bool LATE   = R == 4 && !BOTH && !RBS;
#    else
    constexpr bool LATE   = false;
#    endif
#endif

    // Use the existing split size and thread count. Only the load
    // schedule changes for complete two- and three-pass dense slices.
#if __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL_SM100
    constexpr int PASSES = !BOTH && !RBS && NT == 256 ? (GRP && R == 4 ? 3 : !GRP && R == 2 ? 2 : 0) : 0;
#else
    constexpr int PASSES = 0;
#endif

    // The output rotation can prefetch signs and scales for the same
    // experts. Its first read of the matmul result still waits for us.
    if constexpr (STRIP_GROUPS == 2) {
        ggml_cuda_pdl_lc();
    }
    extern __shared__ float4 tlean[];
    __shared__ float tab[256];
    __shared__ float red_all[STRIP_GROUPS][NT/32][16*R];
    __shared__ float gs[TRELLIS_LEAN_GMAX + (STRIP_GROUPS - 1)*R];
    constexpr int TPB = NT*STRIP_GROUPS;
    const int sub = STRIP_GROUPS == 1 ? 0 : threadIdx.x/NT;
    auto red = red_all[sub];

    constexpr int H = GGML_TRELLIS_KIND_HASH;
    constexpr int C = GGML_TRELLIS_KIND_VHASH;

    // the matrix and its sizes: the kernel's arguments, or with GRP those of each item's member
    const uint16_t * __restrict__ codes   = codes_a;
    const int32_t  * __restrict__ desc    = desc_a;
    const half     * __restrict__ gamma   = gamma_a;
    const half     * __restrict__ lut     = lut_a;
    const float    *              xr      = xr_a;
    float          *              z       = z_a;
    const float    * __restrict__ rbs     = rbs_a;
    int                           m       = m_a;
    int                           rbs_g   = rbs_g_a;
    float                         inv_gw  = inv_gw_a;
    const int                     n       = n_a;
    const int                     n_split = SINGLE ? 1 : n_split_a;
    const int                     tps     = SINGLE ? n/16 : tps_a;

    int Mb  = m/16;
    const int Nb = n/16;
    int MbR = (Mb + R - 1)/R;
    const int n_z = ids ? n_slot : 1;
    // With one item per block the grid already encodes (strip group, part, slot).
    int n_items = SINGLE ? (int) gridDim.x : MbR*n_part*n_z*n_split;
    if constexpr (GRP) {
        n_items = grp.n_items;
    }

    int  t3 = -1;   // lut offsets of the tables in shared memory
    int  t1 = -1;
    const half * lut_t = nullptr;  // GRP: the lut tensor of those tables
    bool synced = false;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        int it = item;
        if constexpr (GRP) {
            unsigned int u = item;
            const trellis_group_lean_op & op = grp.op[trellis_group_member(grp, u)];
            it      = (int) u;
            codes   = op.codes;
            desc    = op.desc;
            gamma   = op.gamma;
            lut     = op.lut;
            xr      = op.xr;
            z       = op.z;
            rbs     = op.rbs;
            m       = op.m;
            rbs_g   = op.rbs_g;
            inv_gw  = op.inv_gw;
            Mb      = m/16;
            MbR     = (Mb + R - 1)/R;
            if (lut != lut_t) {
                t3    = -1;
                t1    = -1;
                lut_t = lut;
            }
        }
        const int sp   = it % n_split; it /= n_split;
        const int g    = SINGLE ? (int) blockIdx.x*STRIP_GROUPS + sub : it % MbR;     it /= MbR;
        int p    = SINGLE ? (int) blockIdx.y : it % n_part;  it /= n_part;
        int slot = SINGLE ? (int) blockIdx.z : it;
        if constexpr (SINGLE) {
            // Group equal codecs in the launch order. Each warp ranks the 16
            // gate/up matrices by codec, keeping the slot order within a group.
            // Only the CTA assignment changes. The destination stays in router order.
            if (n_part == 2 && n_slot == 8) {
                const int lane = threadIdx.x % 16;
                const int id   = ids[(lane/2)*ids_s0];
                const int type = desc[(2*id + lane%2)*GGML_TRELLIS_DESC];
                const unsigned h = __ballot_sync(0xffffffffu, type == H) & 0xffffu;
                const unsigned c = __ballot_sync(0xffffffffu, type == C) & 0xffffu;
                const unsigned prior = (1u << lane) - 1;
                const int rank = type == H ? __popc(h & prior) :
                                 type == C ? __popc(h) + __popc(c & prior) :
                                             __popc(h | c) + __popc(prior & ~(h | c));
                const int mat = __ffs(__ballot_sync(0xffffffffu, rank == 2*slot + p)) - 1;
                p = mat % 2;
                slot = mat / 2;
            }
        }

        const int b_beg = sp*tps;
        const int b_end = min(Nb, b_beg + tps);
        const float * xp = xr + ((int64_t) slot*n_part + p)*n;
        float *       zo = z + (((int64_t) sp*n_slot + slot)*n_part + p)*m;

        // When staging x, overlap later copies with the descriptor and scale loads.
        if (synced && !LATE && !DIRECT) {
            trellis_lean_stage_x<BOTH, TPB>(tlean, xp + b_beg*16, (b_end - b_beg)*4);
        }

        const int e    = GRP ? 0 : SINGLE ? ids[slot*ids_s0] : trellis_expert(ids, slot, n_used, ids_s0, ids_s1);
        const int im   = e*n_part + p;
        const int32_t * d = desc + im*GGML_TRELLIS_DESC;
        const int kind = d[0];
        const int bits = d[1];

        trellis_mat M;
        M.codes = codes + (uint32_t) d[2];
        M.gamma = gamma + (int64_t) im*(Mb + Nb);
        M.tb    = lut + (uint32_t) d[3];
        M.rbs   = rbs;
        M.bits  = bits;
        M.a0    = (uint32_t) d[4];
        M.a1    = (uint32_t) d[5];
        M.colg  = d[6] == 1;
        M.rbs_g = rbs_g;

        const bool fast = (kind == H && bits >= 1 && bits <= 4) || (BOTH && kind == C && bits >= 2 && bits <= 10);
        if (fast && kind == C && d[3] != t3) {
            trellis_lean_fill<C, BOTH, TPB>(tlean, M.tb);
            t3 = d[3];
            if constexpr (!SINGLE) {
                __syncthreads();
            }
        }
        if (fast && kind == H && d[3] != t1) {
            trellis_lean_fill<H, BOTH, TPB>(tlean, M.tb);
            t1 = d[3];
            if constexpr (!SINGLE) {
                __syncthreads();
            }
        }
        if (!fast && kind != GGML_TRELLIS_KIND_NVFP4) {
            const int n_tab = kind == H ? 127 : 256;
            for (int k = threadIdx.x; k < n_tab; k += blockDim.x) {
                tab[k] = __half2float(M.tb[k]);
            }
            __syncthreads();
        }

        // the item's tile scales (trellis_lean_gidx): loaded before the PDL wait, stored with x
        const int ag0 = (g - sub)*R;
        const int ng = (b_end - b_beg) + (M.colg ? 0 : R*STRIP_GROUPS - 1);
        float gv = 0.0f;
        if (fast && (int) threadIdx.x < ng) {
            gv = __half2float(M.gamma[trellis_lean_gidx(M.colg, Mb, Nb, ag0, b_beg, threadIdx.x)]);
        }

        // prefetch the first tile of each strip (its first and last word: its one or two 128-byte lines) into L1 before the PDL wait
        const bool preload = PASSES && !ids && kind == H && bits == 4 && b_end - b_beg == PASSES*(NT/16) &&
                             (uintptr_t) M.codes % alignof(uint2) == 0;
        if (fast && (!LATE || SINGLE) && !preload) {
            const int b0 = b_beg + ((int) threadIdx.x - sub*NT)/16;
            const int i  = threadIdx.x % 16;
            if (b0 < b_end && (i == 0 || i == 15)) {
                const int tw32 = (kind == H ? 8 : 2)*bits;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t * w = (const uint32_t *) M.codes + (uint32_t) (min(g*R + r, Mb - 1)*Nb + b0)*tw32 + (i ? tw32 - 1 : 0);
                    asm volatile("prefetch.global.L1 [%0];" : : "l"(w));
                }
            }
        }

        // PDL: the inputs (xr) come from the kernel before this one; tables, descriptors and ids do not
        if (!preload && (LATE ? !fast : !synced)) {
            ggml_cuda_pdl_sync();
            if constexpr (STRIP_GROUPS == 1) {
                ggml_cuda_pdl_lc();
            }
            synced = true;
            if constexpr (!DIRECT) {
                trellis_lean_stage_x<BOTH, TPB>(tlean, xp + b_beg*16, (b_end - b_beg)*4);
            }
        }

        if (fast) {
            if ((int) threadIdx.x < ng) {
                gs[threadIdx.x] = gv;
            }
            for (int k = threadIdx.x + blockDim.x; k < ng; k += blockDim.x) {
                gs[k] = __half2float(M.gamma[trellis_lean_gidx(M.colg, Mb, Nb, ag0, b_beg, k)]);
            }
        }
        if (!preload && (!LATE || !fast)) {
            if constexpr (!DIRECT) {
                trellis_lean_stage_x_wait();
            }
            if (fast) {
                __syncthreads();
            }
        }

#define TRELLIS_LEAN(K_, B_) trellis_lean_strips<K_, B_, R, PF, BOTH, RBS, NT/16, LATE, STRIP_GROUPS, DIRECT>( \
        M.codes, gs + (M.colg ? 0 : sub*R), M.rbs, M.a0, M.a1, M.colg, M.rbs_g, zo, m, n, g*R, b_beg, b_end, red, inv_gw, xp)
        switch (fast ? kind*16 + bits : -1) {
            case H*16 +  1: TRELLIS_LEAN(H,  1); break;
            case H*16 +  2: TRELLIS_LEAN(H,  2); break;
            case H*16 +  3: TRELLIS_LEAN(H,  3); break;
            case H*16 +  4:
                if constexpr (PASSES) {
                    if (preload) {
                        trellis_lean_strips<H, 4, R, 0, false, false, NT/16, true, 1, true, PASSES>(
                            M.codes, gs, nullptr, M.a0, M.a1, M.colg, 0, zo, m, n, g*R, b_beg, b_end, red, 0.0f, xp);
                        break;
                    }
                }
                TRELLIS_LEAN(H, 4);
                break;
            case C*16 +  2: if constexpr (BOTH) { TRELLIS_LEAN(C,  2); } break;
            case C*16 +  3: if constexpr (BOTH) { TRELLIS_LEAN(C,  3); } break;
            case C*16 +  4: if constexpr (BOTH) { TRELLIS_LEAN(C,  4); } break;
            case C*16 +  5: if constexpr (BOTH) { TRELLIS_LEAN(C,  5); } break;
            case C*16 +  6: if constexpr (BOTH) { TRELLIS_LEAN(C,  6); } break;
            case C*16 +  7: if constexpr (BOTH) { TRELLIS_LEAN(C,  7); } break;
            case C*16 +  8: if constexpr (BOTH) { TRELLIS_LEAN(C,  8); } break;
            case C*16 +  9: if constexpr (BOTH) { TRELLIS_LEAN(C,  9); } break;
            case C*16 + 10: if constexpr (BOTH) { TRELLIS_LEAN(C, 10); } break;
            default:
                switch (kind) {
                    case H:  trellis_lean_strips_gen<H, R, NT/16, STRIP_GROUPS>(M, tab, xp, zo, m, n, g*R, b_beg, b_end, red); break;
                    case C:  trellis_lean_strips_gen<C, R, NT/16, STRIP_GROUPS>(M, tab, xp, zo, m, n, g*R, b_beg, b_end, red); break;
                    default: trellis_lean_strips_gen<GGML_TRELLIS_KIND_NVFP4, R, NT/16, STRIP_GROUPS>(M, tab, xp, zo, m, n, g*R, b_beg, b_end, red); break;
                }
                break;
        }
#undef TRELLIS_LEAN
        // The full grid already covers every item in these cases. Avoid
        // keeping pointers and accumulators live for another iteration.
        if constexpr (SINGLE || (R == 4 && !BOTH && (GRP || RBS))) {
            break;
        }
    }
}

// Multi-column lean decode for 2 .. TRELLIS_LEANMC_SLOTS slots (a speculative verify step): per strip each thread decodes its row of its warp's two tiles, scales it and stores it as F16; the warp multiplies the tiles with the slots' inputs by mma m16n8k16 (F32 accumulation).
// The 8 warps' partial sums meet in shared memory; staging and partial sums use the x region of the lean layout.
#define TRELLIS_LEANMC_SLOTS 8

// chunk q (16 bytes) of a staged 16x16 F16 tile (row q/2, columns (q%2)*8 .. +7) at chunk base: the 8 chunks of each 128-byte segment are rotated by the segment index, so ldmatrix reads and row stores hit distinct banks
template <bool BOTH>
static __device__ __forceinline__ uint32_t trellis_leanmc_choff(const int base, const int q) {
    return trellis_lean_xoff<BOTH>(4*(base + (q & ~7) + (((q & 7) + (q >> 3)) & 7)));
}

#ifdef AMPERE_MMA_AVAILABLE
static __device__ __forceinline__ uint32_t trellis_h2u(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}
#endif // AMPERE_MMA_AVAILABLE

// strips ag .. ag + R - 1 (clamped) of M over tiles [b_beg, b_end) for the slots of xg (nullptr past the item's slots); c[r] is the lane's D fragment of strip r. BITS == 0: the general row decoder
template <int KIND, int BITS, int R, bool BOTH, bool RBS>
static __device__ __forceinline__ void trellis_leanmc_strips(
        const trellis_mat & M, const float * tab, const float * gs, const float * xg, const int m, const int n,
        const int ag, const int b_beg, const int b_end, const float inv_gw, float (&c)[R][4]) {
#ifdef AMPERE_MMA_AVAILABLE
    extern __shared__ float4 tlean[];
    const char *   tsm  = (const char *) tlean;
    const uint32_t smb  = (uint32_t) __cvta_generic_to_shared(tlean);
    constexpr bool GEN  = BITS == 0;
    constexpr bool V1   = KIND == GGML_TRELLIS_KIND_HASH;
    constexpr int  V    = V1 ? 1 : 4;
    constexpr int  S    = 16/V;
    constexpr int  TW32 = GEN ? 1 : (256/V)*BITS/32;

    const int Mb   = m/16;
    const int Nb   = n/16;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int hw   = lane / 16;  // which of the warp's two tiles this thread decodes
    const int i    = lane % 16;  // and its row
    const int t4   = lane % 4;   // B fragment: columns 2*t4, 2*t4 + 1 (+ 8) of slot lane/4

    const uint32_t lane4 = lane*4 + (V1 && BOTH ? 128 : 0);
    const uint32_t lsh   = smb + lane4;
    const uint32_t p0    = (uint32_t) (S*BITS)*i;
    const uint32_t sh    = p0 & 31;
    const uint32_t q0    = p0 >> 5;
    const uint32_t q1    = q0 + 1 == TW32 ? 0 : q0 + 1;
    const uint32_t q2    = q1 + 1 == TW32 ? 0 : q1 + 1;
    const uint32_t A0    = V1 ? M.a0 << 16 : M.a0;
    const uint32_t A1    = V1 ? M.a1 << 16 : M.a1;
    const uint32_t * cw  = (const uint32_t *) M.codes;
    // words q0, q1, q2 as offsets from q0's address, through an identity shuffle (as trellis_lean_strips)
    const int      qw    = __shfl_sync(0xffffffff, (int) q0, lane);
    const int      qd1   = __shfl_sync(0xffffffff, (int) q1 - (int) q0, lane);
    const int      qd2   = __shfl_sync(0xffffffff, (int) q2 - (int) q0, lane);

    // this thread's two staging chunks (its row) and its ldmatrix row: lane l feeds matrix l/8, row l%8
    const uint32_t st0 = smb + trellis_leanmc_choff<BOTH>((warp*2 + hw)*32, 2*i);
    const uint32_t st1 = smb + trellis_leanmc_choff<BOTH>((warp*2 + hw)*32, 2*i + 1);
    const int      lm  = lane / 8;
    const int      lq  = ((lane % 8) + (lm % 2)*8)*2 + lm/2;
    const uint32_t ld0 = smb + trellis_leanmc_choff<BOTH>((warp*2 + 0)*32, lq);
    const uint32_t ld1 = smb + trellis_leanmc_choff<BOTH>((warp*2 + 1)*32, lq);

    for (int bb = b_beg + 2*warp; bb < b_end; bb += TRELLIS_LEAN_TILES) {
        const int  bt = bb + hw;
        const bool ok = bt < b_end;

        // B fragments of the warp's two tiles: slot lane/4, columns 2*t4, 2*t4 + 1 and 2*t4 + 8, 2*t4 + 9
        uint32_t xb[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            xb[h][0] = 0;
            xb[h][1] = 0;
            if (xg != nullptr && bb + h < b_end) {
                const float2 v0 = *(const float2 *) (xg + (bb + h)*16 + 2*t4);
                const float2 v1 = *(const float2 *) (xg + (bb + h)*16 + 2*t4 + 8);
                xb[h][0] = trellis_h2u(__floats2half2_rn(v0.x, v0.y));
                xb[h][1] = trellis_h2u(__floats2half2_rn(v1.x, v1.y));
            }
        }

        // the round's code words; the next round's lines into L1
        uint32_t vr[R][3];
        if (!GEN && ok) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t * w = cw + ((uint32_t) (min(ag + r, Mb - 1)*Nb + bt)*TW32 + qw);
                vr[r][0] = __ldg(w);
                vr[r][1] = __ldg(w + qd1);
                vr[r][2] = __ldg(w + qd2);
            }
        }
        if (!GEN && bt + TRELLIS_LEAN_TILES < b_end && (i == 0 || i == 15)) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t o = (uint32_t) (min(ag + r, Mb - 1)*Nb + bt + TRELLIS_LEAN_TILES)*TW32 + (i ? TW32 - 1 : 0);
                asm volatile("prefetch.global.L1 [%0];" : : "l"(cw + o));
            }
        }
        int gi = 0;
        if (RBS) {
            gi = (int) __fmul_rn(__fadd_rn((float) (bt*16), 0.5f), inv_gw);
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int a = min(ag + r, Mb - 1);
            uint32_t hv[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (ok) {
                float w[16];
                float f;
                if constexpr (GEN) {
                    trellis_row<KIND>(M, tab, m, n, Nb, a, bt, i, w, f);
                } else {
                    const uint32_t v0 = __byte_perm(vr[r][0], 0, 0x1032);
                    const uint32_t v1 = __byte_perm(vr[r][1], 0, 0x1032);
                    const uint32_t v2 = __byte_perm(vr[r][2], 0, 0x1032);
                    const uint32_t u[3] = { __funnelshift_l(v1, v0, sh), __funnelshift_l(v2, v1, sh), v2 << sh };
                    if constexpr (V1) {
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const uint32_t st  = trellis_lean_state<false>(u, j*BITS);
                            const uint32_t idx = ((st*A0) >> 26) + ((st*A1) >> 26);
                            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(w[j]) : "r"(idx*(BOTH ? 256 : 128) + lsh));
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t st = trellis_lean_state<true>(u, j*BITS);
                            const uint32_t x1 = st*A0;
                            const uint32_t x2 = st*A1;
                            w[4*j + 0] = *(const float *) (tsm + __byte_perm(x1, lane4, 0x5524));
                            w[4*j + 1] = *(const float *) (tsm + __byte_perm(x1, lane4, 0x5534));
                            w[4*j + 2] = *(const float *) (tsm + __byte_perm(x2, lane4, 0x5524));
                            w[4*j + 3] = *(const float *) (tsm + __byte_perm(x2, lane4, 0x5534));
                        }
                    }
                    f = gs[(bt - b_beg) + (M.colg ? 0 : r)];
                    if (RBS) {
                        f *= M.rbs[(int64_t) (a*16 + i)*M.rbs_g + gi];
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hv[k] = trellis_h2u(__floats2half2_rn(w[2*k]*f, w[2*k + 1]*f));
                }
            }
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                : : "r"(st0), "r"(hv[0]), "r"(hv[1]), "r"(hv[2]), "r"(hv[3]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                : : "r"(st1), "r"(hv[4]), "r"(hv[5]), "r"(hv[6]), "r"(hv[7]) : "memory");
            __syncwarp();
            uint32_t fa[2][4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(fa[0][0]), "=r"(fa[0][1]), "=r"(fa[0][2]), "=r"(fa[0][3]) : "r"(ld0) : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(fa[1][0]), "=r"(fa[1][1]), "=r"(fa[1][2]), "=r"(fa[1][3]) : "r"(ld1) : "memory");
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c[r][0]), "+f"(c[r][1]), "+f"(c[r][2]), "+f"(c[r][3])
                    : "r"(fa[h][0]), "r"(fa[h][1]), "r"(fa[h][2]), "r"(fa[h][3]), "r"(xb[h][0]), "r"(xb[h][1]));
            }
            __syncwarp();
        }
    }
#else
    GGML_UNUSED_VARS(M, tab, gs, xg, m, n, ag, b_beg, b_end, inv_gw, c);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// z[split, slot, p, row] for 2 .. TRELLIS_LEANMC_SLOTS slots per matrix (experts: up to 8 tokens, at most TRELLIS_MM_SMALL slots); each block lists the used experts and their slots, then walks items ((u*n_part + p)*ceil(Mb/R) + group)*n_split + split.
// GRP: the dense matmuls of a group (no ids, n_part = 1, the same n, n_slot, n_split and tps for every member), the items of its members one after the other.
template <int R, bool BOTH, bool RBS, bool GRP = false>
static __global__ void __launch_bounds__(TRELLIS_LEAN_THREADS, 3) trellis_mm_leanmc_kernel(
        const uint16_t * __restrict__ codes_a, const int32_t * __restrict__ desc_a, const half * __restrict__ gamma_a,
        const half * __restrict__ lut_a, const float * xr_a, float * z_a, const float * __restrict__ rbs_a,
        const int32_t * ids, const int64_t ids_s0, const int64_t ids_s1, const int n_used,
        const int m_a, const int n, const int n_part, const int n_slot, const int n_split, const int tps,
        const int rbs_g_a, const float inv_gw_a, const trellis_group_lean_t<GRP> grp) {
#ifdef AMPERE_MMA_AVAILABLE
    extern __shared__ float4 tlean[];
    const char * tsm = (const char *) tlean;
    __shared__ float tab[256];
    __shared__ float gs[TRELLIS_LEAN_GMAX];  // the item's tile scales (trellis_lean_gidx)
    __shared__ int   s_e[TRELLIS_MM_SMALL];
    __shared__ int   s_f[TRELLIS_MM_SMALL];
    __shared__ int   u_e[TRELLIS_MM_SMALL];
    __shared__ int   u_cnt[TRELLIS_MM_SMALL];
    __shared__ int   u_sl[TRELLIS_MM_SMALL][TRELLIS_LEANMC_SLOTS];
    __shared__ int   s_nu;

    constexpr int H = GGML_TRELLIS_KIND_HASH;
    constexpr int C = GGML_TRELLIS_KIND_VHASH;

    // the used experts in order of first use and their slots (ids come from inputs the previous kernel waited for); dense: one "expert" with every slot
    const int tid = threadIdx.x;
    if (ids) {
        if (tid < n_slot) {
            s_e[tid] = trellis_expert(ids, tid, n_used, ids_s0, ids_s1);
        }
        __syncthreads();
        int e   = -1;
        int fst = tid;
        int pos = 0;
        if (tid < n_slot) {
            e = s_e[tid];
            for (int j = 0; j < tid; ++j) {
                if (s_e[j] == e) {
                    fst = min(fst, j);
                    ++pos;
                }
            }
            s_f[tid] = pos == 0;
        }
        __syncthreads();
        if (tid < n_slot) {
            int u = 0;
            for (int j = 0; j < fst; ++j) {
                u += s_f[j];
            }
            if (pos < TRELLIS_LEANMC_SLOTS) {
                u_sl[u][pos] = tid;
            }
            if (pos == 0) {
                int cnt = 0;
                for (int j = tid; j < n_slot; ++j) {
                    cnt += s_e[j] == e;
                }
                u_e[u]   = e;
                u_cnt[u] = min(cnt, TRELLIS_LEANMC_SLOTS);
            }
        }
        if (tid == 0) {
            int nu = 0;
            for (int j = 0; j < n_slot; ++j) {
                nu += s_f[j];
            }
            s_nu = nu;
        }
    } else {
        if (tid < n_slot) {
            u_sl[0][tid] = tid;
        }
        if (tid == 0) {
            u_e[0]   = 0;
            u_cnt[0] = n_slot;
            s_nu     = 1;
        }
    }
    __syncthreads();

    // the matrix and its sizes: the kernel's arguments, or with GRP those of each item's member
    const uint16_t * __restrict__ codes  = codes_a;
    const int32_t  * __restrict__ desc   = desc_a;
    const half     * __restrict__ gamma  = gamma_a;
    const half     * __restrict__ lut    = lut_a;
    const float    *              xr     = xr_a;
    float          *              z      = z_a;
    const float    * __restrict__ rbs    = rbs_a;
    int                           m      = m_a;
    int                           rbs_g  = rbs_g_a;
    float                         inv_gw = inv_gw_a;

    int       Mb      = m/16;
    const int Nb      = n/16;
    int       MbR     = (Mb + R - 1)/R;
    int       n_items = MbR*n_part*s_nu*n_split;
    if constexpr (GRP) {
        n_items = grp.n_items;
    }
    const int lane    = tid % WARP_SIZE;
    const int warp    = tid / WARP_SIZE;

    int  t3 = -1;
    int  t1 = -1;
    const half * lut_t = nullptr;  // GRP: the lut tensor of those tables
    bool synced = false;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        int it = item;
        if constexpr (GRP) {
            unsigned int u = item;
            const trellis_group_lean_op & op = grp.op[trellis_group_member(grp, u)];
            it     = (int) u;
            codes  = op.codes;
            desc   = op.desc;
            gamma  = op.gamma;
            lut    = op.lut;
            xr     = op.xr;
            z      = op.z;
            rbs    = op.rbs;
            m      = op.m;
            rbs_g  = op.rbs_g;
            inv_gw = op.inv_gw;
            Mb     = m/16;
            MbR    = (Mb + R - 1)/R;
            if (lut != lut_t) {
                t3    = -1;
                t1    = -1;
                lut_t = lut;
            }
        }
        const int sp = it % n_split; it /= n_split;
        const int g  = it % MbR;     it /= MbR;
        const int p  = it % n_part;  it /= n_part;
        const int u  = it;
        const int e   = u_e[u];
        const int cnt = u_cnt[u];
        const int im  = e*n_part + p;
        const int32_t * d = desc + im*GGML_TRELLIS_DESC;
        const int kind = d[0];
        const int bits = d[1];

        trellis_mat M;
        M.codes = codes + (uint32_t) d[2];
        M.gamma = gamma + (int64_t) im*(Mb + Nb);
        M.tb    = lut + (uint32_t) d[3];
        M.rbs   = rbs;
        M.bits  = bits;
        M.a0    = (uint32_t) d[4];
        M.a1    = (uint32_t) d[5];
        M.colg  = d[6] == 1;
        M.rbs_g = rbs_g;

        const bool fast = (kind == H && bits >= 1 && bits <= 4) || (BOTH && kind == C && bits >= 2 && bits <= 10);
        if (fast && kind == C && d[3] != t3) {
            trellis_lean_fill<C, BOTH, TRELLIS_LEAN_THREADS>(tlean, M.tb);
            t3 = d[3];
            __syncthreads();
        }
        if (fast && kind == H && d[3] != t1) {
            trellis_lean_fill<H, BOTH, TRELLIS_LEAN_THREADS>(tlean, M.tb);
            t1 = d[3];
            __syncthreads();
        }
        if (!fast && kind != GGML_TRELLIS_KIND_NVFP4) {
            const int n_tab = kind == H ? 127 : 256;
            for (int k = tid; k < n_tab; k += blockDim.x) {
                tab[k] = __half2float(M.tb[k]);
            }
            __syncthreads();
        }

        const int b_beg = sp*tps;
        const int b_end = min(Nb, b_beg + tps);
        const int gl    = lane / 4;
        const float * xg = gl < cnt ? xr + ((int64_t) u_sl[u][gl]*n_part + p)*n : nullptr;

        // the item's tile scales into shared memory (the previous item's reduction ended with a barrier)
        if (fast) {
            const int ng = (b_end - b_beg) + (M.colg ? 0 : R - 1);
            for (int k = tid; k < ng; k += blockDim.x) {
                gs[k] = __half2float(M.gamma[trellis_lean_gidx(M.colg, Mb, Nb, g*R, b_beg, k)]);
            }
            __syncthreads();
        }

        // PDL: the inputs (xr) come from the kernel before this one
        if (!synced) {
            ggml_cuda_pdl_sync();
            ggml_cuda_pdl_lc();
            synced = true;
        }

        float c[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            c[r][0] = c[r][1] = c[r][2] = c[r][3] = 0.0f;
        }
#define TRELLIS_LEANMC(K_, B_) trellis_leanmc_strips<K_, B_, R, BOTH, RBS>(M, tab, gs, xg, m, n, g*R, b_beg, b_end, inv_gw, c)
        switch (fast ? kind*16 + bits : -1) {
            case H*16 +  1: TRELLIS_LEANMC(H,  1); break;
            case H*16 +  2: TRELLIS_LEANMC(H,  2); break;
            case H*16 +  3: TRELLIS_LEANMC(H,  3); break;
            case H*16 +  4: TRELLIS_LEANMC(H,  4); break;
            case C*16 +  2: if constexpr (BOTH) { TRELLIS_LEANMC(C,  2); } break;
            case C*16 +  3: if constexpr (BOTH) { TRELLIS_LEANMC(C,  3); } break;
            case C*16 +  4: if constexpr (BOTH) { TRELLIS_LEANMC(C,  4); } break;
            case C*16 +  5: if constexpr (BOTH) { TRELLIS_LEANMC(C,  5); } break;
            case C*16 +  6: if constexpr (BOTH) { TRELLIS_LEANMC(C,  6); } break;
            case C*16 +  7: if constexpr (BOTH) { TRELLIS_LEANMC(C,  7); } break;
            case C*16 +  8: if constexpr (BOTH) { TRELLIS_LEANMC(C,  8); } break;
            case C*16 +  9: if constexpr (BOTH) { TRELLIS_LEANMC(C,  9); } break;
            case C*16 + 10: if constexpr (BOTH) { TRELLIS_LEANMC(C, 10); } break;
            default:
                switch (kind) {
                    case H:  TRELLIS_LEANMC(H, 0); break;
                    case C:  TRELLIS_LEANMC(C, 0); break;
                    default: TRELLIS_LEANMC(GGML_TRELLIS_KIND_NVFP4, 0); break;
                }
                break;
        }
#undef TRELLIS_LEANMC

        // the warps' partial sums [warp][strip][row][slot] in the staging region, then one thread per output
        __syncthreads();
        {
            const int gr = lane / 4;
            const int t2 = (lane % 4)*2;
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int row = gr + (k >= 2 ? 8 : 0);
                    const int e2  = ((warp*R + r)*16 + row)*TRELLIS_LEANMC_SLOTS + t2 + (k & 1);
                    *(float *) (tsm + trellis_lean_xoff<BOTH>(e2)) = c[r][k];
                }
            }
        }
        __syncthreads();
        for (int k = tid; k < R*16*TRELLIS_LEANMC_SLOTS; k += blockDim.x) {
            const int s   = k % TRELLIS_LEANMC_SLOTS;
            const int row = (k / TRELLIS_LEANMC_SLOTS) % 16;
            const int r   = k / (16*TRELLIS_LEANMC_SLOTS);
            if (s < cnt && g*R + r < Mb) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < TRELLIS_LEAN_THREADS/WARP_SIZE; ++w) {
                    sum += *(const float *) (tsm + trellis_lean_xoff<BOTH>(((w*R + r)*16 + row)*TRELLIS_LEANMC_SLOTS + s));
                }
                const int slot = u_sl[u][s];
                z[(((int64_t) sp*n_slot + slot)*n_part + p)*m + (g*R + r)*16 + row] = sum;
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(codes_a, desc_a, gamma_a, lut_a, xr_a, z_a, rbs_a, ids, ids_s0, ids_s1, n_used, m_a, n, n_part,
        n_slot, n_split, tps, rbs_g_a, inv_gw_a, grp);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// Tensor-core path for many slots per matrix (prefill): a block decodes a 64-row band 64 columns (a step) at a time into shared memory as F16 and multiplies it with up to 64 slots of x per pass (F32 accumulation in column order); x (F16, cp.async) and code words load TRELLIS_MMT_LEAD steps ahead.
// grid (ceil(Mb/4), n_part, n_z), 8 warps: thread t decodes row t%16 of tile (t/16)%4 of strip t/64, warp w multiplies strip w%4 with slot tiles 2*(w/4) and 2*(w/4) + 1. A dense weight that several passes use is decoded once into F16 (trellis_mmt_wdec_kernel) and staged like x.
#define TRELLIS_MMT_ROWS    64
#define TRELLIS_MMT_COLS    64
#define TRELLIS_MMT_SLOTS   64
#define TRELLIS_MMT_LD      (TRELLIS_MMT_COLS + 8)
#define TRELLIS_MMT_THREADS 256
#define TRELLIS_MMT_LEAD    1   // steps that the loads run ahead
#define TRELLIS_MMT_WS      2   // stages of decoded weights
#define TRELLIS_MMT_XS      (TRELLIS_MMT_LEAD + 2)  // stages of loaded operands: a stage is refilled once every warp passed the barrier after its multiply
#define TRELLIS_MMT_PRE_MAX (64*1024*1024)  // bytes of F16 weights up to which a dense weight is decoded once per call
#define TRELLIS_MMT_STAGE   (TRELLIS_MMT_ROWS*TRELLIS_MMT_LD)  // halves of one stage
#define TRELLIS_MMT_MIN_DENSE 16  // slots of a dense weight from which the tensor-core path is used
#define TRELLIS_MMT_MIN_AVG   8   // average slots per used expert from which the tensor-core path is used

static_assert(TRELLIS_MMT_SLOTS == TRELLIS_MMT_ROWS, "weight and x stages share one layout");
static_assert(TRELLIS_MMT_ROWS*(TRELLIS_MMT_SLOTS + 4)*sizeof(float) <= (TRELLIS_MMT_WS + TRELLIS_MMT_XS)*TRELLIS_MMT_STAGE*sizeof(half), "the output tile fits in the stages");

// dynamic shared memory of the tensor-core path: the stages, then the hash table once per lane (decoding blocks only)
static constexpr size_t trellis_mmt_smem(const bool pre) {
    return pre ? 2*TRELLIS_MMT_XS*TRELLIS_MMT_STAGE*sizeof(half) : (TRELLIS_MMT_WS + TRELLIS_MMT_XS)*TRELLIS_MMT_STAGE*sizeof(half) + 256*WARP_SIZE*sizeof(half);
}

// 16 bytes from global to shared memory without waiting (cp.async where available)
static __device__ __forceinline__ void trellis_copy16(void * dst, const void * src) {
#ifdef CP_ASYNC_AVAILABLE
    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst), src);
#else
    *(uint4 *) dst = *(const uint4 *) src;
#endif // CP_ASYNC_AVAILABLE
}

static __device__ __forceinline__ void trellis_copy_commit() {
#ifdef CP_ASYNC_AVAILABLE
    cp_async_commit_group();
#endif // CP_ASYNC_AVAILABLE
}

// wait for this thread's copies except the latest N groups
template <int N>
static __device__ __forceinline__ void trellis_copy_wait() {
#ifdef CP_ASYNC_AVAILABLE
    cp_async_wait_group<N>();
#endif // CP_ASYNC_AVAILABLE
}

// the F16 copy of xr that the tensor-core path stages
static __global__ void trellis_mmt_xh_kernel(const float4 * __restrict__ x, half2 * __restrict__ y, const int64_t n4) {
    for (int64_t k = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; k < n4; k += (int64_t) gridDim.x*blockDim.x) {
        const float4 v = x[k];
        y[2*k + 0] = __floats2half2_rn(v.x, v.y);
        y[2*k + 1] = __floats2half2_rn(v.z, v.w);
    }
}

// a thread's decode unit of one step: row i of one tile, its code words (or nothing for the general decoder) and the tile scale
template <int KIND, int BITS>
struct trellis_mmt_unit {
    uint32_t v[BITS > 0 && KIND != GGML_TRELLIS_KIND_NVFP4 ? 3 : 1];
    float    f;
};

template <int KIND, int BITS>
static __device__ __forceinline__ void trellis_mmt_load(
        const trellis_mat & M, const int m, const int n, const int Nb, const int a, const int b, const int i, const uint32_t * q,
        trellis_mmt_unit<KIND, BITS> & u) {
    constexpr bool FAST = BITS > 0 && KIND != GGML_TRELLIS_KIND_NVFP4;
    if constexpr (FAST) {
        constexpr int TW32 = (256/(KIND == GGML_TRELLIS_KIND_HASH ? 1 : 4))*BITS/32;
        const int Mb = m/16;
        const int s  = a + b;
        const int wi = M.colg ? b : s <= Nb - 1 ? Mb + Nb - 1 - s : Mb + Nb - 2 - s;
        u.f = __half2float(M.gamma[wi]);
        if (M.rbs) {
            u.f *= M.rbs[(int64_t) (a*16 + i)*M.rbs_g + (b*16)/(n/M.rbs_g)];
        }
        const uint32_t * tile = (const uint32_t *) (M.codes + (int64_t) (a*Nb + b)*TW32*2);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            u.v[k] = __ldg(tile + q[k]);
        }
    } else {
        GGML_UNUSED_VARS(M, m, n, Nb, a, b, i, q, u);
    }
}

template <int KIND, int BITS, bool PRE, bool WIDE = false>
static __device__ __forceinline__ void trellis_mmt_band(
        const trellis_mat & M, const float * tab, const half * tabr, const half * __restrict__ wd, const half * __restrict__ xh,
        float * __restrict__ z, const int * sl, const int t_beg, const int cnt, const int m, const int n, const int n_part,
        const int ab, const int p, half * Ws, half * Xs, float * Cs) {
    constexpr bool FAST = BITS > 0 && KIND != GGML_TRELLIS_KIND_NVFP4;
    constexpr int  WN   = PRE ? TRELLIS_MMT_XS : TRELLIS_MMT_WS;  // weight stages
    constexpr int  V    = KIND == GGML_TRELLIS_KIND_HASH ? 1 : 4;
    constexpr int  TW32 = FAST ? (256/V)*BITS/32 : 1;
    constexpr int  NK   = TRELLIS_MMT_COLS/16;
    constexpr int  XC   = TRELLIS_MMT_COLS/8;  // 16-byte chunks of x per slot and step
    constexpr int  XN   = TRELLIS_MMT_SLOTS*XC/TRELLIS_MMT_THREADS;
    static_assert(TRELLIS_MMT_THREADS == 4*NK*16, "one decode unit per thread and step");

    const int Mb    = m/16;
    const int Nb    = n/16;
    const int steps = (Nb + NK - 1)/NK;
    const int warp  = threadIdx.x / WARP_SIZE;
    const int ns    = min(4, Mb - ab*4);  // strips of the band inside the matrix

    const int i  = threadIdx.x % 16;
    const int kk = (threadIdx.x / 16) % NK;
    const int s  = threadIdx.x / (16*NK);
    const int a  = ab*4 + s;

    // the row's three 32-bit words in its tile (the stream wraps around the tile)
    uint32_t q[3] = { 0, 0, 0 };
    if constexpr (FAST) {
        q[0] = ((uint32_t) (16/V*BITS)*i) >> 5;
        q[1] = q[0] + 1 == TW32 ? 0 : q[0] + 1;
        q[2] = q[1] + 1 == TW32 ? 0 : q[1] + 1;
    }

    const int ws = warp % 4;        // strip of the warp's multiply
    const int wt = 2*(warp / 4);    // first slot tile of the warp's multiply

    for (int t0 = t_beg; t0 < cnt; t0 += TRELLIS_MMT_SLOTS) {
        const int nt = min(TRELLIS_MMT_SLOTS, cnt - t0);

        // this thread's x chunks: slot rows threadIdx.x/XC + k*(THREADS/XC), chunk threadIdx.x % XC
        const half * xp[XN];
#pragma unroll
        for (int k = 0; k < XN; ++k) {
            const int tk = threadIdx.x / XC + k*(TRELLIS_MMT_THREADS/XC);
            xp[k] = tk < nt ? xh + ((int64_t) (sl ? sl[t0 + tk] : t0 + tk)*n_part + p)*n + (threadIdx.x % XC)*8 : nullptr;
        }
        auto stage_x = [&](const int st) {
            half * dst = Xs + (st % TRELLIS_MMT_XS)*TRELLIS_MMT_STAGE;
            const int c = st*TRELLIS_MMT_COLS + (threadIdx.x % XC)*8;
#pragma unroll
            for (int k = 0; k < XN; ++k) {
                half * d = dst + (threadIdx.x / XC + k*(TRELLIS_MMT_THREADS/XC))*TRELLIS_MMT_LD + (threadIdx.x % XC)*8;
                if (xp[k] && (WIDE || c < n)) {
                    trellis_copy16(d, xp[k] + st*TRELLIS_MMT_COLS);
                } else {
                    *(uint4 *) d = make_uint4(0, 0, 0, 0);
                }
            }
        };

        const bool in_band = s < ns;
        // the loads of step st, one copy group: the decoded weights of this thread's unit (or its code words into v) and x
        auto load = [&](const int st, trellis_mmt_unit<KIND, BITS> & v) {
            const int b = st*NK + kk;
            if constexpr (PRE) {
                // Eight consecutive lanes copy a whole 128-byte row, just as for X.
                const int col = threadIdx.x % XC * 8;
                const int c = st*TRELLIS_MMT_COLS + col;
#pragma unroll
                for (int k = 0; k < XN; ++k) {
                    const int row = threadIdx.x / XC + k*(TRELLIS_MMT_THREADS/XC);
                    const int r = ab*TRELLIS_MMT_ROWS + row;
                    half * dw = Ws + (st % WN)*TRELLIS_MMT_STAGE + row*TRELLIS_MMT_LD + col;
                    if (r < m && c < n) {
                        trellis_copy16(dw, wd + (int64_t) r*n + c);
                    } else {
                        *(uint4 *) dw = make_uint4(0, 0, 0, 0);
                    }
                }
            } else if (WIDE || (in_band && b < Nb)) {
                trellis_mmt_load<KIND, BITS>(M, m, n, Nb, a, b, i, q, v);
            }
            stage_x(st);
            trellis_copy_commit();
        };

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2];
        nvcuda::wmma::fill_fragment(acc[0], 0.0f);
        nvcuda::wmma::fill_fragment(acc[1], 0.0f);

        trellis_mmt_unit<KIND, BITS> u[TRELLIS_MMT_LEAD];
#pragma unroll
        for (int l = 0; l < TRELLIS_MMT_LEAD; ++l) {
            if (l < steps) {
                load(l, u[l]);
            } else {
                trellis_copy_commit();
            }
        }

        for (int st = 0; st < steps; ++st) {
            // decode this step's unit into its weight stage
            if constexpr (!PRE) {
                const int b  = st*NK + kk;
                half *    dw = Ws + (st % WN)*TRELLIS_MMT_STAGE + (s*16 + i)*TRELLIS_MMT_LD + kk*16;
                if (WIDE || (in_band && b < Nb)) {
                    float wv[16];
                    float f;
                    if constexpr (FAST) {
                        trellis_row_decode<KIND, BITS, WIDE>(M, tabr, i, u[0].v, wv);
                        f = u[0].f;
                    } else {
                        trellis_row<KIND>(M, tab, m, n, Nb, a, b, i, wv, f);
                    }
#pragma unroll
                    for (int j = 0; j < 16; j += 8) {
                        half2 h[4];
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            h[l] = __floats2half2_rn(wv[j + 2*l]*f, wv[j + 2*l + 1]*f);
                        }
                        *(uint4 *) (dw + j) = *(const uint4 *) h;
                    }
                } else {
                    *(uint4 *) (dw + 0) = make_uint4(0, 0, 0, 0);
                    *(uint4 *) (dw + 8) = make_uint4(0, 0, 0, 0);
                }
            }
            // the loads TRELLIS_MMT_LEAD steps ahead, in flight during this step's multiply
#pragma unroll
            for (int l = 0; l + 1 < TRELLIS_MMT_LEAD; ++l) {
                u[l] = u[l + 1];
            }
            if (st + TRELLIS_MMT_LEAD < steps) {
                load(st + TRELLIS_MMT_LEAD, u[TRELLIS_MMT_LEAD - 1]);
            } else {
                trellis_copy_commit();
            }
            trellis_copy_wait<TRELLIS_MMT_LEAD>();
            __syncthreads();

            const half * W = Ws + (st % WN)*TRELLIS_MMT_STAGE + ws*16*TRELLIS_MMT_LD;
            const half * X = Xs + (st % TRELLIS_MMT_XS)*TRELLIS_MMT_STAGE;
#pragma unroll
            for (int k = 0; k < NK; ++k) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> fa;
                nvcuda::wmma::load_matrix_sync(fa, W + k*16, TRELLIS_MMT_LD);
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    if ((wt + l)*16 < nt) {
                        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major> fb;
                        nvcuda::wmma::load_matrix_sync(fb, X + (wt + l)*16*TRELLIS_MMT_LD + k*16, TRELLIS_MMT_LD);
                        nvcuda::wmma::mma_sync(acc[l], fa, fb, acc[l]);
                    }
                }
            }
        }
        __syncthreads();

        // rows x slots through shared memory (it reuses the stages), then out along the rows
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            nvcuda::wmma::store_matrix_sync(Cs + ws*16*(TRELLIS_MMT_SLOTS + 4) + (wt + l)*16, acc[l], TRELLIS_MMT_SLOTS + 4,
                    nvcuda::wmma::mem_row_major);
        }
        __syncthreads();
        for (int k = threadIdx.x; k < TRELLIS_MMT_ROWS*TRELLIS_MMT_SLOTS; k += TRELLIS_MMT_THREADS) {
            const int r  = k % TRELLIS_MMT_ROWS;
            const int tk = k / TRELLIS_MMT_ROWS;
            if (tk < nt && r < ns*16) {
                const int slot = sl ? sl[t0 + tk] : t0 + tk;
                z[((int64_t) slot*n_part + p)*m + ab*TRELLIS_MMT_ROWS + r] = Cs[r*(TRELLIS_MMT_SLOTS + 4) + tk];
            }
        }
        __syncthreads();
    }
}

// the matrix of used expert e, part p (trellis_mmt_kernel, trellis_mmt_wdec_kernel)
static __device__ __forceinline__ trellis_mat trellis_mmt_mat(
        const uint16_t * codes, const int32_t * d, const half * gamma, const half * lut, const float * rbs, const int rbs_g,
        const int im, const int m, const int n) {
    trellis_mat M;
    M.codes = codes + (uint32_t) d[2];
    M.gamma = gamma + (int64_t) im*(m/16 + n/16);
    M.tb    = lut + (uint32_t) d[3];
    M.rbs   = rbs;
    M.bits  = d[1];
    M.a0    = (uint32_t) d[4];
    M.a1    = (uint32_t) d[5];
    M.colg  = d[6] == 1;
    M.rbs_g = rbs_g;
    return M;
}

// the hash table as floats and once per lane (tabr[idx*WARP_SIZE + lane]), for the general and the fast decoders
static __device__ __forceinline__ void trellis_mmt_tables(const trellis_mat & M, const int kind, float * tab, half * tabr) {
    if (kind == GGML_TRELLIS_KIND_HASH || kind == GGML_TRELLIS_KIND_VHASH) {
        const int n_tab = kind == GGML_TRELLIS_KIND_HASH ? 127 : 256;
        for (int k = threadIdx.x; k < n_tab; k += blockDim.x) {
            tab[k] = __half2float(M.tb[k]);
        }
        __syncthreads();
        uint4 * t4 = (uint4 *) tabr;
        for (int w = threadIdx.x; w < n_tab*(WARP_SIZE/8); w += blockDim.x) {
            const half2    h = __float2half2_rn(tab[w / (WARP_SIZE/8)]);
            const uint32_t v = *(const uint32_t *) &h;
            t4[w] = make_uint4(v, v, v, v);
        }
        __syncthreads();
    }
}

// the F16 weights of a dense matrix for the tensor-core path, wd[p][row][col] (the values its decode stages): one tile row per thread
static __global__ void __launch_bounds__(256) trellis_mmt_wdec_kernel(
        const uint16_t * __restrict__ codes, const int32_t * __restrict__ desc, const half * __restrict__ gamma,
        const half * __restrict__ lut, const float * __restrict__ rbs, half * __restrict__ wd,
        const int m, const int n, const int rbs_g) {
    extern __shared__ __align__(16) uint8_t wdec_smem[];
    __shared__ float tab[256];
    half * tabr = (half *) wdec_smem;

    const int p  = blockIdx.y;
    const int32_t * d = desc + p*GGML_TRELLIS_DESC;
    const int kind = d[0];
    const trellis_mat M = trellis_mmt_mat(codes, d, gamma, lut, rbs, rbs_g, p, m, n);
    trellis_mmt_tables(M, kind, tab, tabr);

    const int     Nb = n/16;
    const int64_t u  = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (u >= (int64_t) (m/16)*Nb*16) {
        return;
    }
    const int i = u % 16;
    const int b = (u / 16) % Nb;
    const int a = u / (16*Nb);

    float wv[16];
    float f;
#define TRELLIS_WDEC_FAST(K_, B_) trellis_row_fast<K_, B_>(M, tabr, m, n, Nb, a, b, i, wv, f, nullptr, 0)
    constexpr int H = GGML_TRELLIS_KIND_HASH;
    constexpr int C = GGML_TRELLIS_KIND_VHASH;
    switch (kind*16 + M.bits) {
        case H*16 +  1: TRELLIS_WDEC_FAST(H,  1); break;
        case H*16 +  2: TRELLIS_WDEC_FAST(H,  2); break;
        case H*16 +  3: TRELLIS_WDEC_FAST(H,  3); break;
        case H*16 +  4: TRELLIS_WDEC_FAST(H,  4); break;
        case C*16 +  2: TRELLIS_WDEC_FAST(C,  2); break;
        case C*16 +  3: TRELLIS_WDEC_FAST(C,  3); break;
        case C*16 +  4: TRELLIS_WDEC_FAST(C,  4); break;
        case C*16 +  5: TRELLIS_WDEC_FAST(C,  5); break;
        case C*16 +  6: TRELLIS_WDEC_FAST(C,  6); break;
        case C*16 +  7: TRELLIS_WDEC_FAST(C,  7); break;
        case C*16 +  8: TRELLIS_WDEC_FAST(C,  8); break;
        case C*16 +  9: TRELLIS_WDEC_FAST(C,  9); break;
        case C*16 + 10: TRELLIS_WDEC_FAST(C, 10); break;
        default:
            switch (kind) {
                case H:  trellis_row<H>(M, tab, m, n, Nb, a, b, i, wv, f); break;
                case C:  trellis_row<C>(M, tab, m, n, Nb, a, b, i, wv, f); break;
                default: trellis_row<GGML_TRELLIS_KIND_NVFP4>(M, tab, m, n, Nb, a, b, i, wv, f); break;
            }
            break;
    }
#undef TRELLIS_WDEC_FAST
    half2 h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        h[j] = __floats2half2_rn(wv[2*j]*f, wv[2*j + 1]*f);
    }
    uint4 * dst = (uint4 *) (wd + (int64_t) p*m*n + (int64_t) (a*16 + i)*n + b*16);
    dst[0] = *(const uint4 *) (h + 0);
    dst[1] = *(const uint4 *) (h + 4);
}

template <bool PRE, bool WIDE = false>
static __global__ void __launch_bounds__(TRELLIS_MMT_THREADS, 2) trellis_mmt_kernel(
        const uint16_t * __restrict__ codes, const int32_t * __restrict__ desc, const half * __restrict__ gamma,
        const half * __restrict__ lut, const half * __restrict__ wd, const half * __restrict__ xh, float * __restrict__ z,
        const float * __restrict__ rbs, const int32_t * __restrict__ uniq, const int32_t * __restrict__ offs,
        const int32_t * __restrict__ lists, const int32_t * __restrict__ n_uniq,
        const int m, const int n, const int n_part, const int n_slot, const int n_pass, const int rbs_g) {
    extern __shared__ __align__(32) uint8_t mmt_smem[];
    __shared__ float tab[256];

    const int ab = blockIdx.x;
    const int p  = blockIdx.y;
    const int kz = blockIdx.z;

    // dense: n_pass slots per block along z; MoE: one used expert per block, all its slots
    int e     = 0;
    int t_beg = kz*n_pass;
    int cnt   = min(n_slot, t_beg + n_pass);
    const int * sl = nullptr;
    if (uniq) {
        if (kz >= *n_uniq) {
            return;
        }
        e     = uniq[kz];
        sl    = lists + offs[kz];
        t_beg = 0;
        cnt   = offs[kz + 1] - offs[kz];
    }

    half  * Ws = (half *) mmt_smem;
    half  * Xs = Ws + (PRE ? TRELLIS_MMT_XS : TRELLIS_MMT_WS)*TRELLIS_MMT_STAGE;
    float * Cs = (float *) mmt_smem;

    const int im = e*n_part + p;
    const int32_t * d = desc + im*GGML_TRELLIS_DESC;
    const trellis_mat M = trellis_mmt_mat(codes, d, gamma, lut, rbs, rbs_g, im, m, n);

    if constexpr (PRE) {
        trellis_mmt_band<GGML_TRELLIS_KIND_NVFP4, 0, true>(M, tab, nullptr, wd + (int64_t) p*m*n, xh, z, sl, t_beg, cnt, m, n, n_part, ab, p, Ws, Xs, Cs);
        return;
    }

    const int kind = d[0];
    half * tabr = Xs + TRELLIS_MMT_XS*TRELLIS_MMT_STAGE;
    if (WIDE && kind == GGML_TRELLIS_KIND_HASH && M.bits >= 1 && M.bits <= 4) {
        trellis_lean_fill<GGML_TRELLIS_KIND_HASH, false, TRELLIS_MMT_THREADS>((float4 *) tabr, M.tb);
        __syncthreads();
    } else if (WIDE && kind == GGML_TRELLIS_KIND_VHASH && M.bits >= 2 && M.bits <= 10) {
        trellis_lean_fill<GGML_TRELLIS_KIND_VHASH, TRELLIS_MMT_PAD_VHASH, TRELLIS_MMT_THREADS>((float4 *) tabr, M.tb);
        __syncthreads();
    } else {
        trellis_mmt_tables(M, kind, tab, tabr);
    }

#define TRELLIS_MMT_BAND(K_, B_) trellis_mmt_band<K_, B_, false, WIDE>(M, tab, tabr, nullptr, xh, z, sl, t_beg, cnt, m, n, n_part, ab, p, Ws, Xs, Cs)
    constexpr int H = GGML_TRELLIS_KIND_HASH;
    constexpr int C = GGML_TRELLIS_KIND_VHASH;
    switch (kind*16 + M.bits) {
        case H*16 +  1: TRELLIS_MMT_BAND(H,  1); break;
        case H*16 +  2: TRELLIS_MMT_BAND(H,  2); break;
        case H*16 +  3: TRELLIS_MMT_BAND(H,  3); break;
        case H*16 +  4: TRELLIS_MMT_BAND(H,  4); break;
        case C*16 +  2: TRELLIS_MMT_BAND(C,  2); break;
        case C*16 +  3: TRELLIS_MMT_BAND(C,  3); break;
        case C*16 +  4: TRELLIS_MMT_BAND(C,  4); break;
        case C*16 +  5: TRELLIS_MMT_BAND(C,  5); break;
        case C*16 +  6: TRELLIS_MMT_BAND(C,  6); break;
        case C*16 +  7: TRELLIS_MMT_BAND(C,  7); break;
        case C*16 +  8: TRELLIS_MMT_BAND(C,  8); break;
        case C*16 +  9: TRELLIS_MMT_BAND(C,  9); break;
        case C*16 + 10: TRELLIS_MMT_BAND(C, 10); break;
        default:
            // other state widths and NVFP4 take the general decoder
            switch (kind) {
                case H:  TRELLIS_MMT_BAND(H, 0); break;
                case C:  TRELLIS_MMT_BAND(C, 0); break;
                default: TRELLIS_MMT_BAND(GGML_TRELLIS_KIND_NVFP4, 0); break;
            }
            break;
    }
#undef TRELLIS_MMT_BAND
}

// dynamic shared memory of the lean decode: the 64 KB of tables with BOTH (x in rows 128 .. 255), else the V1 table and at most TRELLIS_LEAN_XMAX values of x
static size_t trellis_lean_smax(const bool both) {
    return both ? 256*64*sizeof(float) : TRELLIS_LEAN_V1_TAB + TRELLIS_LEAN_XMAX*sizeof(float);
}

// strips per thread of the lean decode on the device: 4 before Hopper, 2 from Hopper on, 0 (the strip kernel) when its shared memory does not fit
static int trellis_lean_r(const int device, const size_t smax) {
    if (ggml_cuda_info().devices[device].smpbo < smax + 4096) {
        return 0;
    }
    return ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER ? 4 : 2;
}

// fn(kernel, index of the instantiation in [0, TRELLIS_LEAN_N_INST), threads per block); nt: threads per block of the R = 4 kernel with both tables and no group
#define TRELLIS_LEAN_N_INST 17
template <bool GRP, typename F>
static void trellis_lean_with(const int r, const bool both, const bool rbs, F && fn, const int nt = TRELLIS_LEAN_THREADS) {
    constexpr int G = GRP ? 6 : 0;
    if (r == 3) {
        if constexpr (GRP) {
            GGML_ASSERT(!both && !rbs);
            fn(trellis_mm_lean_kernel<3, 1, false, false, true>, 15, TRELLIS_LEAN_THREADS);
        } else {
            GGML_ASSERT(both && !rbs);
            fn(trellis_mm_lean_kernel<3, 1, true, false, false, TRELLIS_LEAN_THREADS, true>, 14, TRELLIS_LEAN_THREADS);
        }
        return;
    }
    if constexpr (!GRP) {
        if (r == 4 && both && nt == 384) {
            fn(trellis_mm_lean_kernel<4, 1, true, false, false, 384>, 12, 384);
            return;
        }
        if (r == 4 && both && nt == 768) {
            fn(trellis_mm_lean_kernel<4, 1, true, false, false, 768>, 13, 768);
            return;
        }
    }
    if (r == 4) {
        if (both) {
            fn(trellis_mm_lean_kernel<4, 1, true, false, GRP>, G + 3, TRELLIS_LEAN_THREADS);
        } else if (rbs) {
            fn(trellis_mm_lean_kernel<4, 1, false, true, GRP>, G + 4, TRELLIS_LEAN_THREADS);
        } else {
            fn(trellis_mm_lean_kernel<4, 1, false, false, GRP>, G + 5, TRELLIS_LEAN_THREADS);
        }
    } else {
        if (both) {
            fn(trellis_mm_lean_kernel<2, 0, true, false, GRP>, G + 0, TRELLIS_LEAN_THREADS);
        } else if (rbs) {
            fn(trellis_mm_lean_kernel<2, 0, false, true, GRP>, G + 1, TRELLIS_LEAN_THREADS);
        } else {
            fn(trellis_mm_lean_kernel<2, 0, false, false, GRP>, G + 2, TRELLIS_LEAN_THREADS);
        }
    }
}

// resident blocks per SM of instantiation ik, queried once per device (graph capture runs this host code for every token)
template <typename K>
static int trellis_lean_occ(K kernel, const int ik, const int device, const size_t smax, const int threads = TRELLIS_LEAN_THREADS) {
    static int lean_occ[TRELLIS_LEAN_N_INST][GGML_CUDA_MAX_DEVICES] = {};
    int & occ = lean_occ[ik][device];
    if (occ == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smax));
        int q = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&q, kernel, threads, smax));
        occ = std::max(q, 1);
    }
    return occ;
}

// column splits of Nb tile columns for `groups` row groups on `slots` resident blocks: about two items per block, at least 32 tiles per split, x within TRELLIS_LEAN_XMAX; sets tps
static int trellis_lean_split(const int Nb, const int64_t groups, const int64_t slots, int & tps) {
    int ns_ = (int) std::max<int64_t>(1, std::min<int64_t>(slots*2/groups, Nb/32));
    ns_ = std::max(ns_, (Nb*16 + TRELLIS_LEAN_XMAX - 1)/TRELLIS_LEAN_XMAX);
    tps = (Nb + ns_ - 1)/ns_;
    return (Nb + tps - 1)/tps;
}

// strips per thread of the multi-column lean decode (2 .. 8 slots): 2, 1 on sm_100 (ptxas spills R = 2 with kind 3), 0 without Ampere tensor cores or the shared memory
static int trellis_leanmc_r(const int device, const size_t smax) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_info().devices[device].smpbo < smax + 4096) {
        return 0;
    }
    return cc >= 1000 ? 1 : 2;
}

// fn(kernel, index of the instantiation in [0, TRELLIS_LEANMC_N_INST))
#define TRELLIS_LEANMC_N_INST 12
template <bool GRP, typename F>
static void trellis_leanmc_with(const int r, const bool both, const bool rbs, F && fn) {
    constexpr int G = GRP ? 6 : 0;
    if (r == 1) {
        if (both) {
            fn(trellis_mm_leanmc_kernel<1, true, false, GRP>, G + 0);
        } else if (rbs) {
            fn(trellis_mm_leanmc_kernel<1, false, true, GRP>, G + 1);
        } else {
            fn(trellis_mm_leanmc_kernel<1, false, false, GRP>, G + 2);
        }
    } else {
        if (both) {
            fn(trellis_mm_leanmc_kernel<2, true, false, GRP>, G + 3);
        } else if (rbs) {
            fn(trellis_mm_leanmc_kernel<2, false, true, GRP>, G + 4);
        } else {
            fn(trellis_mm_leanmc_kernel<2, false, false, GRP>, G + 5);
        }
    }
}

// resident blocks per SM of leanmc instantiation ik, queried once per device
template <typename K>
static int trellis_leanmc_occ(K kernel, const int ik, const int device, const size_t smax) {
    static int leanmc_occ[TRELLIS_LEANMC_N_INST][GGML_CUDA_MAX_DEVICES] = {};
    int & occ = leanmc_occ[ik][device];
    if (occ == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smax));
        int q = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&q, kernel, TRELLIS_LEAN_THREADS, smax));
        occ = std::max(q, 1);
    }
    return occ;
}

// leanmc's column splits, as trellis_lean_split without the cap on the slice (x is read from global memory); sets tps
static int trellis_leanmc_split(const int Nb, const int64_t groups, const int64_t slots, int & tps) {
    const int ns_ = (int) std::max<int64_t>(1, std::min<int64_t>(slots*2/groups, Nb/32));
    tps = (Nb + ns_ - 1)/ns_;
    return (Nb + tps - 1)/tps;
}

// the copies of the combine's operands (ggml_cuda_trellis_epi::stage) when the input phase that makes them ran ahead
static __global__ void trellis_stage_kernel(const int32_t * ids, const int64_t ids_s0, const int64_t ids_s1, const int n_used,
        const float * ew, const float * es, int32_t * stage_ids, float * stage_w, const int n_slot) {
    const int slot = blockIdx.x*blockDim.x + threadIdx.x;
    if (slot >= n_slot) {
        return;
    }
    stage_ids[slot] = trellis_expert(ids, slot, n_used, ids_s0, ids_s1);
    stage_w[slot]   = ew[slot];
    if (es) {
        stage_w[n_slot + slot] = es[slot];
    }
}

// One 64-channel output row per block. Six pairs of warps each reduce two
// input rows in trellis_rot_block order. The first pair applies the radix-12
// row and the 64-point transform, then writes the convolution and its history.
template <int SPLITS>
static __global__ void trellis_project_kernel(const float * z, const int32_t * desc, const uint8_t * signs,
        const float * scale, const float * io, int m, int n_split, ggml_cuda_trellis_epi epi) {
    constexpr int T = 64;
    const int j0 = blockIdx.x*768;
    const int i  = blockIdx.y;
    const int t  = threadIdx.x % T;
    const int w  = threadIdx.x / T;
    const int c  = j0 + i*T + t;

    __shared__ float rows[12][T];
    __shared__ float tile[T];
    const float sc   = *scale;
    const float sio  = io ? io[c] : 1.0f;
    const float sign = trellis_sign(signs, c);
    const bool  nv   = *desc == GGML_TRELLIS_KIND_NVFP4;
    const uint32_t hr = trellis_h12[i];
    trellis_conv4 conv;
    if (w == 0) {
        conv.load(epi, c);
    }
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int ns = SPLITS ? SPLITS : n_split;
#pragma unroll
    for (int r = 2*w; r < 2*w + 2; ++r) {
        const float * s = z + j0 + r*T + t;
        float sum = s[0];
        for (int k = 1; k < ns; k += 4) {
            float a[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                a[h] = k + h < ns ? s[(int64_t) (k + h)*m] : 0.0f;
            }
            sum += (a[0] + a[1]) + (a[2] + a[3]);
        }
        rows[r][t] = sum;
    }
    __syncthreads();
    float u = 0.0f;
    if (w == 0 && !nv) {
#pragma unroll
        for (int r = 0; r < 12; ++r) {
            u += (hr >> r) & 1u ? rows[r][t] : -rows[r][t];
        }
#pragma unroll
        for (int h = 1; h < WARP_SIZE; h *= 2) {
            const float a = __shfl_xor_sync(0xffffffffu, u, h);
            u = t & h ? a - u : u + a;
        }
        tile[t] = u;
    }
    __syncthreads();
    if (w != 0) {
        return;
    }
    if (nv) {
        u = rows[i][t]*sc*sio;
    } else {
        const float a = tile[t ^ 32];
        u = t & 32 ? a - u : u + a;
        u = u*rsqrtf(768.0f)*(sc*sio*sign);
    }
    conv.store(epi, c, u);
}

static void trellis_mm_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_trellis_epi * epi) {
    const ggml_tensor * codes = dst->src[0];
    const ggml_tensor * desc  = dst->src[1];
    const ggml_tensor * gamma = dst->src[2];
    const ggml_tensor * signs = dst->src[3];
    const ggml_tensor * scale = dst->src[4];
    const ggml_tensor * lut   = dst->src[5];
    const ggml_tensor * x     = dst->src[6];
    const ggml_tensor * ids   = dst->src[7];
    const ggml_tensor * rbs   = dst->src[8];
    const ggml_tensor * io    = dst->src[9];

    const int m       = ggml_get_op_params_i32(dst, 0);
    const int n_part  = ggml_get_op_params_i32(dst, 1);
    const int rot_in  = ggml_get_op_params_i32(dst, 2);
    const int rot_out = ggml_get_op_params_i32(dst, 3);

    const int n        = (int) x->ne[0];
    const int n_x      = (int) x->ne[1];
    const int n_used   = (int) dst->ne[1];
    const int n_tokens = (int) dst->ne[2];
    const int n_exp    = (int) (desc->ne[1]/n_part);
    const int n_slot   = n_used*n_tokens;
    const int Mb       = m/16;
    const int Nb       = n/16;

    GGML_ASSERT(x->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(rot_in <= TRELLIS_MAX_ROT && rot_out <= TRELLIS_MAX_ROT);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    // the input phase ran ahead in the output phase of the op before (ggml_cuda_trellis_situ_next): xr is that op's buffer, released when this call returns, after this call's pool memory (the pool frees in reverse order)
    const bool in_ahead = ctx.trellis_in_dst == dst;
    struct in_ahead_release {
        ggml_backend_cuda_context & c;
        const bool                  on;
        ~in_ahead_release() {
            if (on) {
                ggml_cuda_trellis_situ_next_release(c);
            }
        }
    } in_rel = { ctx, in_ahead };

    // a member of a group whose input phase and matmul ran ahead (ggml_cuda_op_trellis_mm_group): only the output phase
    for (size_t k = 0; k < ctx.trellis_pending.size(); ++k) {
        if (ctx.trellis_pending[k].dst != dst) {
            continue;
        }
        const ggml_backend_cuda_context::trellis_pending_t pd = ctx.trellis_pending[k];
        ctx.trellis_pending.erase(ctx.trellis_pending.begin() + k);
        GGML_ASSERT(!epi);
        if (pd.done) {
            // its output phase ran in the group's launch (with its epilogue, whose nodes are skipped: fused_ahead)
            if (ctx.trellis_pending.empty()) {
                ggml_cuda_trellis_pending_release(ctx);
            }
            return;
        }
        // the slots as one dimension (dst contiguous, ggml_cuda_trellis_group_supported): slot s at s*m, z[split, slot, row]
        trellis_rot_launch<true>(stream, rot_out, m, 1, n_slot, pd.z, (float *) dst->data, nullptr,
            (const int32_t *) desc->data, (const uint8_t *) signs->data, (const float *) scale->data,
            io ? (const float *) io->data : nullptr, io ? io->nb[1]/sizeof(float) : 0, n, n_slot, 1, pd.n_split, 0, 0,
            signs->nb[1], n/8, 0, 0, m, (int64_t) n_slot*m, (int64_t) n_slot*m);
        CUDA_CHECK(cudaGetLastError());
        if (ctx.trellis_pending.empty()) {
            ggml_cuda_trellis_pending_release(ctx);
        }
        return;
    }

    const int64_t ids_s0 = ids ? ids->nb[0]/sizeof(int32_t) : 0;
    const int64_t ids_s1 = ids ? ids->nb[1]/sizeof(int32_t) : 0;
    const int32_t * ids_d = ids ? (const int32_t *) ids->data : nullptr;
    const float   * io_d  = io ? (const float *) io->data : nullptr;
    const int64_t   io_s1 = io ? io->nb[1]/sizeof(float) : 0;
    const float   * rbs_d = rbs ? (const float *) rbs->data : nullptr;

    const bool use_lists = ids && n_slot > TRELLIS_MM_SMALL;

    // blocks along z: one per used expert (with lists at most min(n_exp, n_slot)) or per slot, times the column splits
    const int n_z = !ids ? 1 : use_lists ? std::min(n_exp, n_slot) : n_slot;
    // many slots per matrix: decode each weight once per 64 slots and multiply on tensor cores
    const bool use_mmt = ids ? use_lists && n_slot >= TRELLIS_MMT_MIN_AVG*std::min(n_exp, n_slot) : n_slot >= TRELLIS_MMT_MIN_DENSE;

    // slots that share one decode: the most slots one matrix serves, when the experts of a token are distinct
    const int per_mat = ids ? std::min(n_slot, n_tokens) : n_slot;
    const int ns = per_mat <= 1 ? 1 : per_mat <= 2 ? 2 : per_mat <= 4 ? 4 : 8;

    // the hash table is replicated per lane in shared memory (no bank conflicts)
    const int    kinds = ggml_get_op_params_i32(dst, 4);
    const int    n_tab = kinds == 0 || (kinds & (1 << GGML_TRELLIS_KIND_VHASH)) ? 256 : 127;
    const size_t shm   = n_tab*WARP_SIZE*sizeof(half);

    // the input x = sigmoid(sig)*mul was not made (ggml_cuda_try_fold_gate_into_trellis): the input phase makes it
    const bool pro = ctx.trellis_pro_dst == dst;

    // column splits: as many as fit in one round of resident blocks, so that small matrices fill the GPU without a second, mostly empty round
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    auto get_split = [&](int per_sm) {
        int ns_ = 1;
        if (!use_mmt) {
            const int64_t blocks = (int64_t) Mb*n_part*(ids ? std::min(n_exp, n_slot) : 1);
            const int64_t cap    = (int64_t) nsm*per_sm;
            ns_ = (int) std::max<int64_t>(1, std::min<int64_t>(cap/blocks, Nb/(2*TRELLIS_MM_TILES)));
        }
        const int tps_ = (Nb + ns_ - 1)/ns_;
        return std::make_pair((Nb + tps_ - 1)/tps_, tps_);
    };
    int n_split;
    int tps;
    std::tie(n_split, tps) = get_split(ns == 1 ? 8 : ns == 2 ? 6 : 4);

    // one token per matrix: the lean decode (trellis_mm_lean_kernel)
    const bool   lean_both = kinds == 0 || (kinds & (1 << GGML_TRELLIS_KIND_VHASH));
    const bool   lean_hash = kinds == 0 || (kinds & ((1 << GGML_TRELLIS_KIND_HASH) | (1 << GGML_TRELLIS_KIND_VHASH)));
    const size_t lean_smax = trellis_lean_smax(lean_both);
    const int    rbs_g     = rbs ? (int) rbs->ne[0] : 1;
    const float  inv_gw    = rbs ? 1.0f/(float) (n/rbs_g) : 1.0f;
    int lean_r = 0;
    if (!use_mmt && !use_lists && ns == 1 && lean_hash && !(rbs && lean_both)) {
        lean_r = trellis_lean_r(ctx.device, lean_smax);
    }
    // R = 4 with both tables: when the 64 KB of shared memory leave fewer than three resident 256-thread blocks per SM (A100: 2, Ada: 1), the block grows to 384 or 768 threads that share it
    int lean_nt = TRELLIS_LEAN_THREADS;
    if (lean_r == 4 && lean_both) {
        const int occ256 = trellis_lean_occ(trellis_mm_lean_kernel<4, 1, true, false, false>, 3, ctx.device, lean_smax);
        lean_nt = occ256 >= 3 ? 256 : occ256 == 2 ? 384 : 768;
    }
    bool paired = false;
    auto with_lean = [&](auto && fn) {
        if (paired) {
            fn(trellis_mm_lean_kernel<2, 1, true, false, false, TRELLIS_LEAN_THREADS, true, 2>, 16, 2*TRELLIS_LEAN_THREADS);
        } else {
            trellis_lean_with<false>(lean_r, lean_both, rbs != nullptr, fn, lean_nt);
        }
    };
    dim3   lean_grid;
    size_t lean_smem = 0;
    if (lean_r) {
        with_lean([&](auto kernel, const int ik, const int threads) {
            const int     occ    = trellis_lean_occ(kernel, ik, ctx.device, lean_smax, threads);
            const int64_t groups = (int64_t) ((Mb + lean_r - 1)/lean_r)*n_part*n_z;
            n_split   = trellis_lean_split(Nb, groups, (int64_t) nsm*occ, tps);
            lean_smem = lean_both ? lean_smax : TRELLIS_LEAN_V1_TAB + (size_t) tps*16*sizeof(float);
            lean_grid = dim3((unsigned) std::min<int64_t>(groups*n_split, (int64_t) nsm*occ));
        });
    }

    // Schedule after choosing column splits so that row tiling never changes the reduction tree.
    // Use three strips per block on SM90. On SM100 two groups of two
    // strips share the lookup tables, covering four strips per block.
    // Keep the original reduction order within each group.
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (lean_r == 2 && n_tokens == 1 && (cc == GGML_CUDA_CC_HOPPER || cc == GGML_CUDA_CC_BLACKWELL_SM100)) {
        // A paired block signals the output rotation before waiting for
        // the input rotation. If the latter copies IDs for an aliased output,
        // keep the ordinary schedule so the copies are ready for preloading.
        const bool staging_ids = cc == GGML_CUDA_CC_BLACKWELL_SM100 && epi && epi->stage && !in_ahead;
        if (ids && lean_both && n_split == 1 && !staging_ids) {
            const int strips = cc == GGML_CUDA_CC_BLACKWELL_SM100 ? 4 : 3;
            const int blocks = strips == 4 ? 2 : 3;
            const int rows   = (Mb + strips - 1)/strips;
            const int64_t groups = (int64_t) rows*n_part*n_z;
            if (groups > (blocks - 1)*nsm && groups <= blocks*nsm && n_part <= 65535 && n_z <= 65535) {
                lean_r = strips;
                paired = strips == 4;
                with_lean([&](auto kernel, const int ik, const int threads) {
                    trellis_lean_occ(kernel, ik, ctx.device, lean_smax, threads);
                });
                lean_grid = dim3(rows, n_part, n_z);
            }
        } else if (!ids && !lean_both && (int64_t) ((Mb + 1)/2)*n_part*n_split > lean_grid.x) {
            lean_r = 4;
            with_lean([&](auto kernel, const int ik, const int threads) {
                const int occ = trellis_lean_occ(kernel, ik, ctx.device, lean_smax, threads);
                const int64_t groups = (int64_t) ((Mb + 3)/4)*n_part;
                lean_grid = dim3((unsigned) std::min<int64_t>(groups*n_split, (int64_t) nsm*occ));
            });
        }
    }

    // As in the grouped case, give each four-strip block with row
    // scales one item, so it need not retain state across iterations.
    if (lean_r == 4 && rbs && !lean_both) {
        lean_grid = dim3((unsigned) ((int64_t) ((Mb + 3)/4)*n_part*n_z*n_split));
    }

    // 2 .. 8 slots per matrix (a speculative verify step): the multi-column lean decode (trellis_mm_leanmc_kernel)
    int leanmc_r = 0;
    if (!lean_r && !use_mmt && !use_lists && ns > 1 && lean_hash && !(rbs && lean_both) &&
            (ids ? n_tokens <= TRELLIS_LEANMC_SLOTS && n_slot <= TRELLIS_MM_SMALL : n_slot <= TRELLIS_LEANMC_SLOTS)) {
        leanmc_r = trellis_leanmc_r(ctx.device, lean_smax);
    }
    auto with_leanmc = [&](auto && fn) {
        trellis_leanmc_with<false>(leanmc_r, lean_both, rbs != nullptr, fn);
    };
    int leanmc_grid = 0;
    if (leanmc_r) {
        with_leanmc([&](auto kernel, const int ik) {
            const int occ = trellis_leanmc_occ(kernel, ik, ctx.device, lean_smax);
            // the used experts are counted at their most, min(n_exp, n_slot)
            const int64_t groups = (int64_t) ((Mb + leanmc_r - 1)/leanmc_r)*n_part*(ids ? std::min(n_exp, n_slot) : 1);
            n_split     = trellis_leanmc_split(Nb, groups, (int64_t) nsm*occ, tps);
            leanmc_grid = (int) std::min<int64_t>(groups*n_split, (int64_t) nsm*occ);
        });
    }

    // the strip kernel stages its code words in shared memory after the tables: at most 32 words per tile, plus the 16-byte alignment slack at both ends
    int cw_off = -1;
    int cw_cap = 0;
    size_t cw_end = shm;
    if (!use_mmt && !lean_r && !leanmc_r &&
            (kinds == 0 || (kinds & ((1 << GGML_TRELLIS_KIND_HASH) | (1 << GGML_TRELLIS_KIND_VHASH))))) {
        const int    tw32 = kinds == 0 || (kinds & (1 << GGML_TRELLIS_KIND_HASH)) ? 32 : 20;
        const size_t off  = GGML_PAD(cw_end, 16);
        const size_t end  = off + (size_t) (tps*tw32 + 8)*sizeof(uint32_t);
        if (end <= ggml_cuda_info().devices[ctx.device].smpb) {
            cw_off = (int) off;
            cw_cap = tps*tw32 + 8;
            cw_end = end;
        }
    }

    ggml_cuda_pool_alloc<float> xr(pool, in_ahead ? 1 : (size_t) n*n_part*n_slot);
    float * xr_p = in_ahead ? (float *) ctx.trellis_in_buf : xr.get();
    ggml_cuda_pool_alloc<float> zb(pool, (size_t) n_split*m*n_part*n_slot);
    ggml_cuda_pool_alloc<int32_t> lst(pool, use_lists ? (size_t) (2*n_exp + 2 + n_slot) : 1);

    int32_t * uniq   = nullptr;
    int32_t * offs   = nullptr;
    int32_t * lists  = nullptr;
    int32_t * n_uniq = nullptr;
    if (use_lists) {
        uniq   = lst.get();
        offs   = uniq + n_exp;
        n_uniq = offs + n_exp + 1;
        lists  = n_uniq + 1;
        trellis_lists_kernel<<<1, TRELLIS_LIST_THREADS, 2*n_exp*sizeof(int32_t), stream>>>(
            ids_d, ids_s0, ids_s1, n_used, n_slot, n_exp, uniq, offs, lists, n_uniq);
        CUDA_CHECK(cudaGetLastError());
    }

    // the combine reads its ids and router weights from copies made by the input phase (ggml_cuda_trellis_epi::stage)
    const bool stage = epi && epi->stage;
    GGML_ASSERT(!stage || (epi->group == GGML_CUDA_TRELLIS_EPI_COMBINE && ids && rot_in > 1));
    ggml_cuda_pool_alloc<int32_t> stg_ids(pool, stage ? (size_t) n_slot : 1);
    ggml_cuda_pool_alloc<float>   stg_w(pool, stage ? (size_t) 2*n_slot : 1);
    ggml_cuda_trellis_epi epi_in  = {};
    ggml_cuda_trellis_epi epi_out = epi ? *epi : ggml_cuda_trellis_epi{};
    if (pro) {
        GGML_ASSERT(!ids && rot_in > 1);
        epi_in.in_sig = ctx.trellis_pro_sig;
        epi_in.in_mul = ctx.trellis_pro_mul;
        ctx.trellis_pro_dst = nullptr;
        ctx.trellis_pro_sig = nullptr;
        ctx.trellis_pro_mul = nullptr;
    }
    if (stage) {
        epi_in.stage_ids = stg_ids.get();
        epi_in.stage_w   = stg_w.get();
        epi_in.ew        = epi->ew;
        epi_in.es        = epi->es;
        epi_out.ew       = stg_w.get();
        epi_out.es       = epi->es ? stg_w.get() + n_slot : nullptr;
    }

    const int64_t signs_s1 = signs->nb[1];
    if (in_ahead) {
        // the input phase ran in the situ of the op before (ggml_cuda_trellis_situ_next); a small kernel makes the copies of the combine's operands
        GGML_ASSERT(ids && n_part == 1 && rot_in > 1);
        if (stage) {
            trellis_stage_kernel<<<(n_slot + WARP_SIZE - 1)/WARP_SIZE, WARP_SIZE, 0, stream>>>(
                ids_d, ids_s0, ids_s1, n_used, epi->ew, epi->es, epi_in.stage_ids, epi_in.stage_w, n_slot);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        trellis_rot_launch<false>(stream, rot_in, n, n_part, n_slot, (const float *) x->data, xr_p, ids_d,
            (const int32_t *) desc->data, (const uint8_t *) signs->data, (const float *) scale->data, io_d, io_s1, 0,
            n_used, n_x, 1, ids_s0, ids_s1, signs_s1, 0, x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), 0, 0, 0,
            stage || pro ? &epi_in : nullptr);
        CUDA_CHECK(cudaGetLastError());
    }
    if (use_mmt) {
        ggml_cuda_pool_alloc<half> xh(pool, (size_t) n*n_part*n_slot);
        const int64_t n4 = (int64_t) n*n_part*n_slot/4;
        trellis_mmt_xh_kernel<<<(int) std::min<int64_t>((n4 + 255)/256, 8*nsm), 256, 0, stream>>>((const float4 *) xr_p, (half2 *) xh.get(), n4);
        CUDA_CHECK(cudaGetLastError());
        // a dense weight that several passes of slots use is decoded once
        const bool pre = !ids && n_slot > TRELLIS_MMT_SLOTS && (size_t) n_part*m*n*sizeof(half) <= TRELLIS_MMT_PRE_MAX;
        ggml_cuda_pool_alloc<half> wd(pool, pre ? (size_t) n_part*m*n : 1);
        if (pre) {
            const int64_t units = (int64_t) Mb*Nb*16;
            trellis_mmt_wdec_kernel<<<dim3((unsigned) ((units + 255)/256), n_part), 256, 256*WARP_SIZE*sizeof(half), stream>>>(
                (const uint16_t *) codes->data, (const int32_t *) desc->data, (const half *) gamma->data,
                (const half *) lut->data, rbs_d, wd.get(), m, n, rbs_g);
            CUDA_CHECK(cudaGetLastError());
        }
        // a dense weight with few bands takes fewer slots per block, so that every SM gets blocks
        int n_pass = TRELLIS_MMT_SLOTS;
        while (!ids && n_pass > 16 && (int64_t) ((Mb + 3)/4)*n_part*((n_slot + n_pass - 1)/n_pass) < 2*nsm) {
            n_pass /= 2;
        }
        const dim3 grid((Mb + 3)/4, n_part, ids ? n_z : (n_slot + n_pass - 1)/n_pass);
        // Replace the 16 KiB half table with a 32 or 64 KiB float table.
        // Only complete 64 x 64 weight tiles can skip the boundary checks.
        // Before Hopper the rows are unpadded (TRELLIS_MMT_PAD_VHASH), which
        // also keeps the wide kernel within the 99 KiB of RTX 30 and RTX 40.
        const auto & dev = ggml_cuda_info().devices[ctx.device];
        const size_t wide_smem = trellis_mmt_smem(false) + (dev.cc < GGML_CUDA_CC_HOPPER ? 16 : 48)*1024;
        auto launch = [&](auto pre_c, auto wide_c) {
            constexpr bool PRE  = decltype(pre_c)::value;
            constexpr bool WIDE = decltype(wide_c)::value;
            const size_t smem = WIDE ? wide_smem : trellis_mmt_smem(PRE);
            auto kernel = trellis_mmt_kernel<PRE, WIDE>;
            CUDA_SET_SHARED_MEMORY_LIMIT(kernel, smem);
            kernel<<<grid, TRELLIS_MMT_THREADS, smem, stream>>>(
                (const uint16_t *) codes->data, (const int32_t *) desc->data, (const half *) gamma->data,
                (const half *) lut->data, wd.get(), xh.get(), zb.get(), rbs_d, uniq, offs, lists, n_uniq, m, n, n_part, n_slot, n_pass, rbs_g);
        };
        // On SM80 the library GEMM can use a different reduction tree.
        if (pre && (dev.cc == GGML_CUDA_CC_HOPPER || dev.cc == GGML_CUDA_CC_BLACKWELL_SM100) && n_part == 1) {
            // These dense operands are already staged by the multi-pass path. One part
            // makes the output a contiguous column-major matrix of shape [m, n_slot].
            const float alpha = 1.0f;
            const float beta  = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n_slot, n,
                    &alpha, wd.get(), CUDA_R_16F, n,
                            xh.get(), CUDA_R_16F, n,
                    &beta,  zb.get(), CUDA_R_32F, m,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else if (pre) {
            launch(std::true_type{}, std::false_type{});
        } else if (ids && ggml_cuda_inkling_fast_path(dev.cc) && dev.smpbo >= wide_smem + 4096 &&
                   m % TRELLIS_MMT_ROWS == 0 && n % TRELLIS_MMT_COLS == 0) {
            launch(std::false_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
    } else if (leanmc_r) {
        with_leanmc([&](auto kernel, int) {
            ggml_cuda_kernel_launch(kernel, {dim3(leanmc_grid), TRELLIS_LEAN_THREADS, lean_smax, stream},
                (const uint16_t *) codes->data, (const int32_t *) desc->data, (const half *) gamma->data,
                (const half *) lut->data, (const float *) xr_p, zb.get(), rbs_d,
                ids_d, ids_s0, ids_s1, n_used, m, n, n_part, n_slot, n_split, tps, rbs_g, inv_gw, trellis_no_group{});
        });
        CUDA_CHECK(cudaGetLastError());
    } else if (lean_r) {
        with_lean([&](auto kernel, int, const int threads) {
            ggml_cuda_kernel_launch(kernel, {lean_grid, dim3(threads), lean_smem, stream},
                (const uint16_t *) codes->data, (const int32_t *) desc->data, (const half *) gamma->data,
                (const half *) lut->data, (const float *) xr_p, zb.get(), rbs_d,
                ids_d, ids_s0, ids_s1, n_used, m, n, n_part, n_slot, n_split, tps, rbs_g, inv_gw, trellis_no_group{});
        });
        CUDA_CHECK(cudaGetLastError());
    } else {
        const dim3 grid(Mb, n_part, n_z*n_split);
        auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, {grid, TRELLIS_MM_TILES*16, cw_end, stream},
                (const uint16_t *) codes->data, (const int32_t *) desc->data, (const half *) gamma->data,
                (const half *) lut->data, (const float *) xr_p, zb.get(), rbs_d,
                ids_d, ids_s0, ids_s1, (const int32_t *) uniq, (const int32_t *) offs, (const int32_t *) lists,
                (const int32_t *) n_uniq, n_used, m, n, n_part, n_slot, n_split, tps, rbs_g, cw_off, cw_cap);
        };
        switch (ns) {
            case 1:  launch(trellis_mm_kernel<1>); break;
            case 2:  launch(trellis_mm_kernel<2>); break;
            case 4:  launch(trellis_mm_kernel<4>); break;
            default: launch(trellis_mm_kernel<8>); break;
        }
        CUDA_CHECK(cudaGetLastError());
    }

    if (epi && epi->group == 0) {
        GGML_ASSERT(pro && n_slot == 1 && n_part == 1 && rot_out == 768 && epi->K == 4 && !epi->dyn && epi->kw == 1);
        auto kernel = n_split == 6 ? trellis_project_kernel<6> : trellis_project_kernel<0>;
        ggml_cuda_kernel_launch(kernel, {dim3(m/768, 12), dim3(6*64), 0, stream},
            (const float *) zb.get(), (const int32_t *) desc->data, (const uint8_t *) signs->data + n/8,
            (const float *) scale->data, io_d ? io_d + n : nullptr, m, n_split, *epi);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // with the copies, the experts of the slots are stage_ids[slot]
    trellis_rot_launch<true>(stream, rot_out, m, n_part, n_slot, zb.get(), (float *) dst->data, stage ? stg_ids.get() : ids_d,
        (const int32_t *) desc->data, (const uint8_t *) signs->data, (const float *) scale->data, io_d, io_s1, n,
        n_used, 1, n_split, stage ? 1 : ids_s0, stage ? n_used : ids_s1, signs_s1, n/8, 0, 0, dst->nb[1]/sizeof(float),
        dst->nb[2]/sizeof(float), (int64_t) n_slot*n_part*m, epi ? &epi_out : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_trellis_mm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    trellis_mm_impl(ctx, dst, nullptr);
}

// a dense matmul of 1 .. max_slots columns ([n or m, slots] or [n or m, 1, slots]), input and output contiguous, whose output rotation is in whole blocks of whole warps
static bool trellis_dense_rot_out_supported(const ggml_tensor * op, const int64_t max_slots) {
    if (op->op != GGML_OP_TRELLIS_MM || op->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * x   = op->src[6];
    const ggml_tensor * ids = op->src[7];

    const int m       = ggml_get_op_params_i32(op, 0);
    const int n_part  = ggml_get_op_params_i32(op, 1);
    const int rot_out = ggml_get_op_params_i32(op, 3);

    const int64_t n_slot = op->ne[1]*op->ne[2];
    if (ids || n_part != 1 || op->ne[0] != m || op->ne[3] != 1 || n_slot < 1 || n_slot > max_slots ||
        x->ne[1]*x->ne[2] != n_slot || x->ne[3] != 1 || !ggml_is_contiguous(op) || !ggml_is_contiguous(x)) {
        return false;
    }
    if (rot_out <= 1 || rot_out > TRELLIS_MAX_ROT || m % rot_out != 0) {
        return false;
    }
    const int radix = rot_out % 12 == 0 ? 12 : rot_out % 20 == 0 ? 20 : 1;
    return std::min(rot_out / radix, TRELLIS_ROT_THREADS) % WARP_SIZE == 0;
}

bool ggml_cuda_trellis_epi_supported(const ggml_tensor * op, int rlen) {
    // one token of a dense matrix, a block of T channels per value slot of a rotation block (trellis_rot_out_slot)
    if (!trellis_dense_rot_out_supported(op, 1)) {
        return false;
    }
    // rows of rlen consecutive threads inside the T threads of the block: whole warps or a power-of-two group of lanes (trellis_epi_apply)
    const int rot_out = ggml_get_op_params_i32(op, 3);
    const int radix   = rot_out % 12 == 0 ? 12 : rot_out % 20 == 0 ? 20 : 1;
    const int T       = std::min(rot_out / radix, TRELLIS_ROT_THREADS);
    if (rlen < 0 || (rlen > 0 && (T % rlen != 0 || (rlen >= WARP_SIZE ? rlen % WARP_SIZE != 0 : WARP_SIZE % rlen != 0)))) {
        return false;
    }
    return true;
}

// the token epilogue (trellis_epi_tok_kernel): threads per block, most tokens
#define TRELLIS_EPI_TOK_THREADS 128
#define TRELLIS_EPI_TOK_MAX     8

bool ggml_cuda_trellis_epi_tok_supported(const ggml_tensor * op, int rlen) {
    // a dense group member at 2 .. TRELLIS_EPI_TOK_MAX tokens, output [C, T] contiguous in whole blocks of channels, rows of rlen channels a power of two up to the block
    if (op->op != GGML_OP_TRELLIS_MM || op->type != GGML_TYPE_F32 || op->src[7] != nullptr || !ggml_is_contiguous(op) ||
        op->ne[2] != 1 || op->ne[3] != 1 || op->ne[1] < 2 || op->ne[1] > TRELLIS_EPI_TOK_MAX ||
        op->ne[0] % TRELLIS_EPI_TOK_THREADS != 0 || op->ne[0] > INT32_MAX/TRELLIS_EPI_TOK_MAX) {
        return false;
    }
    return rlen == 0 || (rlen > 0 && rlen <= TRELLIS_EPI_TOK_THREADS && (rlen & (rlen - 1)) == 0);
}

bool ggml_cuda_trellis_epi_grouped_supported(const ggml_tensor * op, int group) {
    if (op->op != GGML_OP_TRELLIS_MM || op->type != GGML_TYPE_F32 || op->src[7] == nullptr) {
        return false;
    }
    const int m       = ggml_get_op_params_i32(op, 0);
    const int n_part  = ggml_get_op_params_i32(op, 1);
    const int rot_out = ggml_get_op_params_i32(op, 3);
    const int n_used  = (int) op->ne[1];

    // the tokens of an MoE matmul (one, or the drafted tokens of a verify step), a block per slot (situ) or per token (combine)
    if (op->ne[0] != (int64_t) m*n_part || op->ne[3] != 1 || !ggml_is_contiguous(op)) {
        return false;
    }
    // the parts of a slot (gate and up) or the slots of the token in one block of at most 512 threads
    const int G = group == GGML_CUDA_TRELLIS_EPI_SITU ? 2 : group == GGML_CUDA_TRELLIS_EPI_COMBINE ? n_used : 0;
    if ((group == GGML_CUDA_TRELLIS_EPI_SITU && n_part != 2) || (group == GGML_CUDA_TRELLIS_EPI_COMBINE && n_part != 1) ||
        (G != 2 && G != 4 && G != 8)) {
        return false;
    }
    // rotation blocks of 12 * 2^k values, one value of each radix row per thread (the grouped kernels)
    if (rot_out <= 1 || rot_out > TRELLIS_MAX_ROT || m % rot_out != 0 || rot_out % 12 != 0) {
        return false;
    }
    const int p2 = rot_out / 12;
    return (p2 & (p2 - 1)) == 0 && p2 >= WARP_SIZE && p2 <= TRELLIS_ROT_THREADS && G*p2 <= 512;
}

void ggml_cuda_op_trellis_mm_epi(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_trellis_epi & epi) {
    GGML_ASSERT(epi.group ? ggml_cuda_trellis_epi_grouped_supported(dst, epi.group) :
                              ggml_cuda_trellis_epi_supported(dst, 0));
    GGML_ASSERT(epi.out != nullptr && epi.rlen == 0 && !epi.gate && !epi.kv && epi.K >= 0 && epi.K <= GGML_CUDA_SHORT_CONV_MAX_K && epi.K != 1);
    GGML_ASSERT(epi.group != GGML_CUDA_TRELLIS_EPI_COMBINE || epi.ew != nullptr);
    // the conv of the sum (K > 0) is per token: the past of a later token is this step's sum of an earlier one
    GGML_ASSERT(dst->ne[2] == 1 || epi.K == 0);
    trellis_mm_impl(ctx, dst, &epi);
}

// a group member: a dense matmul of one token (lean decode) or of 2 .. TRELLIS_LEANMC_SLOTS (multi-column, a verify step), input rotation blocks of 12*p2 with p2 in 32 .. 256
bool ggml_cuda_trellis_group_supported(const ggml_tensor * op) {
    if (!trellis_dense_rot_out_supported(op, TRELLIS_LEANMC_SLOTS)) {
        return false;
    }
    const ggml_tensor * x = op->src[6];
    const int rot_in = ggml_get_op_params_i32(op, 2);
    const int p2_in  = rot_in % 12 == 0 ? rot_in/12 : 0;
    const int n      = (int) x->ne[0];
    return ggml_is_contiguous(x) && x->type == GGML_TYPE_F32 && (p2_in == 32 || p2_in == 64 || p2_in == 128 || p2_in == 256) &&
        n % rot_in == 0 && n % 16 == 0 && ggml_get_op_params_i32(op, 0) % 16 == 0;
}

bool ggml_cuda_trellis_pending_done(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    for (const auto & pd : ctx.trellis_pending) {
        if (pd.dst == dst) {
            return pd.done;
        }
    }
    return false;
}

// the token epilogue: the dense epilogue of a group's members at 2 .. TRELLIS_EPI_TOK_MAX tokens, one launch after the group's output launch, a thread per channel and the tokens in order (the conv window stays in registers)
// each token's arithmetic is the one-token epilogue's, and all operands are read before the first store, so out may be the plain output, the residual or the gate itself
struct trellis_epi_tok_member {
    ggml_cuda_trellis_epi e;
    const float         * src;     // [C, n_tok], the plain output
    int                   C;
    int                   blocks;  // C/TRELLIS_EPI_TOK_THREADS
};

struct trellis_epi_tok_args {
    trellis_epi_tok_member m[GGML_CUDA_TRELLIS_GROUP_MAX];
    int                    n;
};

// a token's operands move down one place after the token, so the token loop needs no unrolling and the arrays keep static indices
template <typename V>
static __device__ __forceinline__ void trellis_epi_tok_shift(V (&a)[TRELLIS_EPI_TOK_MAX]) {
#pragma unroll
    for (int k = 0; k < TRELLIS_EPI_TOK_MAX - 1; ++k) {
        a[k] = a[k + 1];
    }
}

static __global__ void __launch_bounds__(TRELLIS_EPI_TOK_THREADS) trellis_epi_tok_kernel(const trellis_epi_tok_args a) {
    constexpr int M  = GGML_CUDA_SHORT_CONV_MAX_K;
    constexpr int NT = TRELLIS_EPI_TOK_THREADS;
    constexpr int TM = TRELLIS_EPI_TOK_MAX;
    __shared__ float sv[NT];

    ggml_cuda_pdl_lc();
    unsigned int b = blockIdx.x;
    int          o = 0;
    while (o + 1 < a.n && b >= (unsigned int) a.m[o].blocks) {
        b -= a.m[o].blocks;
        ++o;
    }
    const trellis_epi_tok_member & mm = a.m[o];
    const ggml_cuda_trellis_epi  & e  = mm.e;
    const int t = threadIdx.x;
    const int c = (int) b*NT + t;
    const int C = mm.C;
    const int T = e.n_tok;
    const int K = e.K;

    // the weights before waiting for the kernels that wrote the operands
    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = K && m >= M - K ? e.cw[c*K + m - (M - K)] : 0.0f;
    }
    const float rwc = e.rlen && e.rw ? e.rw[c % e.rw_n] : 1.0f;

    ggml_cuda_pdl_sync();

    // x[M - K + k] is column k of [past; plain output], the conv's window at the current token
    float x[M];
#pragma unroll
    for (int m = 0; m < M - 1; ++m) {
        const int j = m - (M - K);
        x[m] = K && j >= 0 ? e.past[c*e.past_s1 + j] : 0.0f;
    }
    float   ys[TM];
    float   rs[TM];
    float   gs[TM];
    float   fs[TM];
    int64_t kr[TM];
#pragma unroll
    for (int k = 0; k < TM; ++k) {
        const bool    on = k < T;
        const int64_t i  = (int64_t) k*C + c;
        ys[k] = on ? mm.src[i] : 0.0f;
        rs[k] = on && K && e.res ? e.res[i] : 0.0f;
        gs[k] = on && e.gate ? e.gate[i] : 0.0f;
        fs[k] = on && e.rlen && e.f ? e.f[e.f_tok ? k : 0] : 1.0f;
        kr[k] = !on || !e.kv ? 0 : e.kv_idx32 ? (int64_t) ((const int32_t *) e.kv_idx)[k] : ((const int64_t *) e.kv_idx)[k];
    }

    const int  rlen = e.rlen;
    const bool l2   = e.rop == GGML_CUDA_TRELLIS_EPI_L2_CLIP;
#pragma unroll 1
    for (int tok = 0; tok < T; ++tok) {
        float o = ys[0];
        if (K) {
            x[M - 1] = o;
            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }
            if (e.dyn) {
                const float * d = e.dyn + tok*e.dyn_s1 + (c/e.dyn_hs)*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }
            o = e.cscale*__fadd_rn(x[M - 1], y) + e.cbias;
            if (e.res) {
                o = __fadd_rn(rs[0], o);
            }
#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }
            // x now holds the K - 1 columns that end at this token: the conv state of slot T - 1 - tok, if it is kept
            if (tok >= T - e.kw) {
                float * st = e.state + (T - 1 - tok)*e.state_slot_s + c*e.state_ch_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
        if (e.gate) {
            o = __fmul_rn(gs[0], 1.0f/(1.0f + expf(-o)));
        }

        float v = o;
        if (rlen) {
            // trellis_epi_apply with one value per thread: channel t of the block is its value
            const float vi = e.rw ? o*rwc : o;
            sv[t] = vi;
            if (rlen > WARP_SIZE) {
                __syncthreads();
            }
            float tmp = 0.0f;
            if (rlen <= WARP_SIZE) {
                tmp += vi*vi;
            } else {
                const float * row = sv + (t/rlen)*rlen + t % WARP_SIZE;
                for (int col = 0; col < rlen; col += WARP_SIZE) {
                    const float xi = row[col];
                    tmp += xi*xi;
                }
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                if (offset < rlen) {
                    tmp += __shfl_xor_sync(0xFFFFFFFF, tmp, offset, WARP_SIZE);
                }
            }
            if (l2) {
                const float s  = rsqrtf(fmaxf(tmp, e.eps*e.eps));
                const float yi = e.rscale*(s*vi) + e.rbias;
                v = e.f ? yi*fs[0] : yi;
            } else {
                const float s = rsqrtf(tmp/rlen + e.eps);
                v = s*vi;
            }
            // sv is written again by the next token
            if (rlen > WARP_SIZE) {
                __syncthreads();
            }
        }

        e.out[(int64_t) tok*C + c] = v;
        if (e.kv) {
            char * d = (char *) e.kv + kr[0]*e.kv_nb1;
            if (e.kv_type == GGML_TYPE_F16) {
                ((half *) d)[c] = ggml_cuda_cast<half>(v);
            } else if (e.kv_type == GGML_TYPE_BF16) {
                ((nv_bfloat16 *) d)[c] = ggml_cuda_cast<nv_bfloat16>(v);
            } else {
                ((float *) d)[c] = v;
            }
        }

        trellis_epi_tok_shift(ys);
        trellis_epi_tok_shift(rs);
        trellis_epi_tok_shift(gs);
        trellis_epi_tok_shift(fs);
        trellis_epi_tok_shift(kr);
    }
}

bool ggml_cuda_op_trellis_mm_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * ops, int n_ops,
        const ggml_cuda_trellis_group_out * outs) {
    GGML_ASSERT(n_ops >= 2 && n_ops <= GGML_CUDA_TRELLIS_GROUP_MAX);
    GGML_ASSERT(ctx.trellis_pending.empty() && ctx.trellis_pending_buf == nullptr);

    // the members share the input size, input rotation block, slots and whether they have row-group scales (ggml_cuda_try_group_trellis); the lean decode takes the union of their kinds
    const int n      = (int) ops[0]->src[6]->ne[0];
    const int Nb     = n/16;
    const int rot_in = ggml_get_op_params_i32(ops[0], 2);
    const int n_slot = (int) (ops[0]->ne[1]*ops[0]->ne[2]);
    const bool rbs   = ops[0]->src[8] != nullptr;
    int kinds = 0;
    for (int o = 0; o < n_ops; ++o) {
        GGML_ASSERT(ggml_cuda_trellis_group_supported(ops[o]));
        GGML_ASSERT(ops[o]->src[6]->ne[0] == n && ggml_get_op_params_i32(ops[o], 2) == rot_in && (ops[o]->src[8] != nullptr) == rbs &&
            ops[o]->ne[1]*ops[o]->ne[2] == n_slot);
        const int k = ggml_get_op_params_i32(ops[o], 4);
        kinds = k == 0 || kinds < 0 ? -1 : kinds | k;
    }
    const bool   both = kinds < 0 || (kinds & (1 << GGML_TRELLIS_KIND_VHASH));
    const bool   hash = kinds < 0 || (kinds & ((1 << GGML_TRELLIS_KIND_HASH) | (1 << GGML_TRELLIS_KIND_VHASH)));
    const size_t smax = trellis_lean_smax(both);
    // one slot: the lean decode; 2 .. TRELLIS_LEANMC_SLOTS: the multi-column one, as trellis_mm_impl picks them for one member
    const bool mc = n_slot > 1;
    int r = 0;
    if (hash && !(rbs && both)) {
        r = mc ? trellis_leanmc_r(ctx.device, smax) : trellis_lean_r(ctx.device, smax);
    }
    if (r == 0) {
        return false;  // each member runs on its own
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    cudaStream_t stream = ctx.stream();

    // the column splits for the row groups of all members, as for one launch (trellis_lean_split, trellis_leanmc_split)
    int64_t groups = 0;
    for (int o = 0; o < n_ops; ++o) {
        groups += (ggml_get_op_params_i32(ops[o], 0)/16 + r - 1)/r;
    }
    int    tps     = 0;
    int    n_split = 0;
    int    grid    = 0;
    size_t smem    = 0;
    if (mc) {
        trellis_leanmc_with<true>(r, both, rbs, [&](auto kernel, const int ik) {
            const int occ = trellis_leanmc_occ(kernel, ik, ctx.device, smax);
            n_split = trellis_leanmc_split(Nb, groups, (int64_t) nsm*occ, tps);
            smem    = smax;
            grid    = (int) std::min<int64_t>(groups*n_split, (int64_t) nsm*occ);
        });
    } else {
        trellis_lean_with<true>(r, both, rbs, [&](auto kernel, const int ik, const int threads) {
            const int occ = trellis_lean_occ(kernel, ik, ctx.device, smax, threads);
            n_split = trellis_lean_split(Nb, groups, (int64_t) nsm*occ, tps);
            smem    = both ? smax : TRELLIS_LEAN_V1_TAB + (size_t) tps*16*sizeof(float);
            grid    = (int) std::min<int64_t>(groups*n_split, (int64_t) nsm*occ);
        });
    }

    // Attention does not need the gate until the final product. The group
    // conflict check permits an early output only if it is safe to move it
    // past the intervening nodes. Leave fused epilogues on the main stream.
    const int cc   = ggml_cuda_info().devices[ctx.device].cc;
    const int last = n_ops - 1;
    const bool split_gate = (cc == GGML_CUDA_CC_HOPPER || cc == GGML_CUDA_CC_BLACKWELL_SM100) &&
            ggml_cuda_inkling_fast_path(cc) && !mc && !both && !rbs && ctx.curr_stream_no == 0 &&
            n == 2304 && rot_in == 768 && n_split >= 2 && n_split <= 4 && n_ops >= 3 &&
            outs && outs[last].on && !outs[last].epi_on &&
            ggml_get_op_params_i32(ops[last], 0) == 3072 && ggml_get_op_params_i32(ops[last], 3) == 3072;
    const int gate_r = cc == GGML_CUDA_CC_HOPPER ? 4 : 3;

    // Match the grouped row count to a single wave, retaining both the original
    // column splits and the offsets of each member in the split-sum buffer.
    if (!mc && r == 2 && !both && !rbs && groups*n_split > grid && !(split_gate && cc == GGML_CUDA_CC_HOPPER) &&
            (cc == GGML_CUDA_CC_HOPPER || cc == GGML_CUDA_CC_BLACKWELL_SM100)) {
        const int strips = cc == GGML_CUDA_CC_BLACKWELL_SM100 && n_split == 3 ? 4 : 3;
        int64_t rows = 0;
        for (int o = 0; o < n_ops; ++o) {
            rows += (ggml_get_op_params_i32(ops[o], 0)/16 + strips - 1)/strips;
        }
        if (rows*n_split > 2*nsm && rows*n_split <= 3*nsm) {
            r = strips;
            trellis_lean_with<true>(r, both, rbs, [&](auto kernel, const int ik, const int threads) {
                const int occ = trellis_lean_occ(kernel, ik, ctx.device, smax, threads);
                grid = (int) std::min<int64_t>(rows*n_split, (int64_t) nsm*occ);
            });
        }
    }

    // Keep the gate's rotated input with the split sums until the streams
    // join at the last member. The other inputs can be freed on return.
    // Moving one vector preserves the total allocation and all sum offsets.
    int64_t z_len = 0;
    for (int o = 0; o < n_ops; ++o) {
        z_len += (int64_t) n_split*n_slot*ggml_get_op_params_i32(ops[o], 0);
    }
    size_t z_size = 0;
    float * zbuf = (float *) ctx.pool().alloc((z_len + (split_gate ? n : 0))*sizeof(float), &z_size);
    ctx.trellis_pending_buf  = zbuf;
    ctx.trellis_pending_size = z_size;
    ggml_cuda_pool_alloc<float> xrb(ctx.pool(), (size_t) n*n_slot*(split_gate ? last : n_ops));

    trellis_group_in_args   gi = {};
    trellis_group_lean_args ga = {};
    trellis_group_lean_args gate = {};
    float * z = zbuf;
    for (int o = 0; o < n_ops; ++o) {
        const ggml_tensor * op  = ops[o];
        const ggml_tensor * io  = op->src[9];
        const ggml_tensor * rb  = op->src[8];
        const int m     = ggml_get_op_params_i32(op, 0);
        const int rbs_g = rb ? (int) rb->ne[0] : 1;

        const bool is_gate = split_gate && o == last;
        float * xr = is_gate ? zbuf + z_len : xrb.get() + (int64_t) o*n*n_slot;
        trellis_group_in_op & q = gi.op[gi.n_ops++];
        q.x      = (const float *) op->src[6]->data;
        q.xr     = xr;
        q.desc   = (const int32_t *) op->src[1]->data;
        q.signs  = (const uint8_t *) op->src[3]->data;
        q.io     = io ? (const float *) io->data : nullptr;
        q.blocks = n/rot_in;

        const int strips = is_gate ? gate_r : r;
        trellis_group_lean_args & group = is_gate ? gate : ga;
        trellis_group_lean_op & a = group.op[group.n_ops++];
        a.codes   = (const uint16_t *) op->src[0]->data;
        a.desc    = (const int32_t *) op->src[1]->data;
        a.gamma   = (const half *) op->src[2]->data;
        a.lut     = (const half *) op->src[5]->data;
        a.rbs     = rb ? (const float *) rb->data : nullptr;
        a.xr      = xr;
        a.z       = z;
        a.m       = m;
        a.rbs_g   = rbs_g;
        a.inv_gw  = rb ? 1.0f/(float) (n/rbs_g) : 1.0f;
        a.blocks  = (m/16 + strips - 1)/strips*n_split;
        group.n_items += a.blocks;

        ctx.trellis_pending.push_back({ op, z, n_split, outs && outs[o].on });
        z += (int64_t) n_split*n_slot*m;
    }

    // Issue one item per block for the four-strip, hash-only group kernel.
    if (!mc && r == 4 && !both) {
        grid = ga.n_items;
    } else if (split_gate) {
        grid = std::min(grid, ga.n_items);
    }

    // the input phases as trellis_rot_launch runs them (radix 12, shared memory past a warp); slot s (grid z) reads x + s*n and writes xr + s*n
    if (!mc && rot_in == 768 && cc == GGML_CUDA_CC_BLACKWELL_SM100 && ggml_cuda_inkling_fast_path(cc)) {
        ggml_cuda_kernel_launch(trellis_rotate_in_kernel<false, true>, {dim3(n/rot_in, n_ops), dim3(768), 0, stream},
            (const float *) nullptr, (float *) nullptr, (const int32_t *) nullptr, (int64_t) 0,
            (const int32_t *) nullptr, (const uint8_t *) nullptr, (int64_t) 0, (const float *) nullptr, (int64_t) 0,
            n, (const float *) nullptr, (const float *) nullptr, gi);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const int T = rot_in/12;
        const ggml_cuda_trellis_epi none = {};
        ggml_cuda_kernel_launch(trellis_rot_kernel<12, 1, false, false, 1, true>,
            {dim3(n_ops*(n/rot_in), 1, n_slot), dim3((unsigned) T), (T > WARP_SIZE ? rot_in : 0)*sizeof(float), stream},
            (const float *) nullptr, (float *) nullptr, (const int32_t *) nullptr, (const int32_t *) nullptr,
            (const uint8_t *) nullptr, (const float *) nullptr, (const float *) nullptr, (int64_t) 0, 0, n, rot_in,
            1, n_slot, n_slot, 1, (int64_t) 0, (int64_t) 0, (int64_t) 0, 0, (int64_t) n, (int64_t) 0, (int64_t) 0, (int64_t) 0,
            (int64_t) 0, none, gi, (const uint8_t *) nullptr, (const float *) nullptr);
        CUDA_CHECK(cudaGetLastError());
    }

    // Both streams need the shared input launch. Queue the main projection
    // and its output first so attention can start while the gate is in flight.
    cudaStream_t gate_stream = split_gate ? ggml_cuda_internal_async_projection(ctx, ops[last]) : nullptr;
    auto launch_decode = [&](const trellis_group_lean_args & args, int strips, int blocks, cudaStream_t target) {
        trellis_lean_with<true>(strips, both, rbs, [&](auto kernel, int, const int threads) {
            ggml_cuda_kernel_launch(kernel, {dim3(blocks), dim3(threads), smem, target},
                (const uint16_t *) nullptr, (const int32_t *) nullptr, (const half *) nullptr, (const half *) nullptr,
                (const float *) nullptr, (float *) nullptr, (const float *) nullptr, (const int32_t *) nullptr, (int64_t) 0,
                (int64_t) 0, 1, 0, n, 1, 1, n_split, tps, 1, 1.0f, args);
        });
    };
    if (mc) {
        trellis_leanmc_with<true>(r, both, rbs, [&](auto kernel, int) {
            ggml_cuda_kernel_launch(kernel, {dim3(grid), TRELLIS_LEAN_THREADS, smem, stream},
                (const uint16_t *) nullptr, (const int32_t *) nullptr, (const half *) nullptr, (const half *) nullptr,
                (const float *) nullptr, (float *) nullptr, (const float *) nullptr, (const int32_t *) nullptr, (int64_t) 0,
                (int64_t) 0, 1, 0, n, 1, n_slot, n_split, tps, 1, 1.0f, ga);
        });
    } else {
        launch_decode(ga, r, grid, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    // Each output phase uses one block per value slot of a rotation block.
    if (outs) {
        trellis_group_out_args go = {};
        int    threads = 0;
        size_t shm     = 0;
        int    blocks  = 0;
        z = zbuf;
        for (int o = 0; o < n_ops; ++o) {
            const ggml_tensor * op = ops[o];
            const int m = ggml_get_op_params_i32(op, 0);
            if (outs[o].on) {
                const ggml_tensor * io    = op->src[9];
                const int           rot   = ggml_get_op_params_i32(op, 3);
                const int           radix = rot % 12 == 0 ? 12 : rot % 20 == 0 ? 20 : 1;
                const int           p2    = rot / radix;
                const int           T     = std::min(p2, TRELLIS_ROT_THREADS);
                const int           Q     = p2 / T;
                GGML_ASSERT(rot > 1 && m % rot == 0 && T % WARP_SIZE == 0);
                trellis_group_out_op & q = go.op[go.n_ops++];
                q.z        = z;
                q.dst      = (float *) op->data;
                q.desc     = (const int32_t *) op->src[1]->data;
                q.signs    = (const uint8_t *) op->src[3]->data;
                q.scale    = (const float *) op->src[4]->data;
                q.io       = io ? (const float *) io->data : nullptr;
                q.io_s1    = io ? io->nb[1]/sizeof(float) : 0;
                q.signs_s1 = op->src[3]->nb[1];
                q.split_s  = (int64_t) n_slot*m;
                q.io_off   = n;
                q.sign_off = n/8;
                q.len      = m;
                q.L        = rot;
                q.T        = T;
                q.variant  = radix*100 + Q;
                q.n_slot   = n_slot;
                q.n_split  = n_split;
                q.blocks   = m/rot*n_slot*(rot/T);
                q.epi_on   = outs[o].epi_on && n_slot == 1;
                q.epi      = q.epi_on ? outs[o].epi : ggml_cuda_trellis_epi{};
                const size_t n_epi = q.epi_on ? (size_t) trellis_epi_ops_layout(q.epi, T).n : 0;
                threads = std::max(threads, T);
                shm     = std::max(shm, ((T > WARP_SIZE || q.epi_on ? T : 0) + n_epi)*sizeof(float));
                blocks += q.blocks;
            }
            z += (int64_t) n_split*n_slot*m;
        }
        if (go.n_ops > 0) {
            GGML_ASSERT(shm <= ggml_cuda_info().devices[ctx.device].smpbo);
            bool rows = ggml_cuda_inkling_fast_path(cc) && n_slot == 1 && n_split >= 2 && n_split <= 4;
            for (int i = 0; rows && i < go.n_ops; ++i) {
                const auto & op = go.op[i];
                const auto & e  = op.epi;
                const int    v  = op.variant;
                rows = (v == 1201 || v == 101 || v == 102 || v == 104) && op.T % WARP_SIZE == 0 &&
                       !e.gate && !e.dyn && (e.K == 0 || e.K == 4) &&
                       (e.rlen == 0 || e.rlen == 16 || e.rlen == 128) && (!e.rlen || op.T % e.rlen == 0);
            }
            auto kernel = trellis_rot_out_slot_group_kernel;
            if (rows) {
                shm = threads*sizeof(float);
                switch (n_split) {
                    case 2: kernel = trellis_group_rows<2>; break;
                    case 3: kernel = trellis_group_rows<3>; break;
                    case 4: kernel = trellis_group_rows<4>; break;
                }
            }
            if (shm > 48*1024) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
            }
            auto launch_output = [&](const trellis_group_out_args & args, int count, cudaStream_t target) {
                ggml_cuda_kernel_launch(kernel, {dim3(count), dim3((unsigned) threads), shm, target}, args);
                CUDA_CHECK(cudaGetLastError());
            };
            if (split_gate) {
                trellis_group_out_args gate_out = {};
                gate_out.n_ops = 1;
                gate_out.op[0] = go.op[--go.n_ops];
                const int gate_blocks = gate_out.op[0].blocks;
                if (go.n_ops > 0) {
                    launch_output(go, blocks - gate_blocks, stream);
                }
                launch_decode(gate, gate_r, gate.n_items, gate_stream);
                CUDA_CHECK(cudaGetLastError());
                launch_output(gate_out, gate_blocks, gate_stream);
            } else {
                launch_output(go, blocks, stream);
            }
        }

        // more than one token: the members' epilogues in one more launch (trellis_epi_tok_kernel)
        trellis_epi_tok_args ta = {};
        int tblocks = 0;
        for (int o = 0; o < n_ops && n_slot > 1; ++o) {
            if (outs[o].on && outs[o].epi_on) {
                GGML_ASSERT(outs[o].epi.n_tok == n_slot && ggml_cuda_trellis_epi_tok_supported(ops[o], outs[o].epi.rlen));
                trellis_epi_tok_member & tm = ta.m[ta.n++];
                tm.e      = outs[o].epi;
                tm.src    = (const float *) ops[o]->data;
                tm.C      = (int) ops[o]->ne[0];
                tm.blocks = tm.C/TRELLIS_EPI_TOK_THREADS;
                tblocks  += tm.blocks;
            }
        }
        if (ta.n > 0) {
            ggml_cuda_kernel_launch(trellis_epi_tok_kernel, {dim3((unsigned) tblocks), dim3(TRELLIS_EPI_TOK_THREADS), 0, stream}, ta);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return true;
}

void ggml_cuda_trellis_pending_release(ggml_backend_cuda_context & ctx) {
    if (ctx.trellis_pending_buf) {
        ctx.pool().free(ctx.trellis_pending_buf, ctx.trellis_pending_size);
    }
    ctx.trellis_pending.clear();
    ctx.trellis_pending_buf  = nullptr;
    ctx.trellis_pending_size = 0;
}

bool ggml_cuda_trellis_situ_next(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_up, const ggml_tensor * out,
        const ggml_tensor * next, ggml_cuda_trellis_epi & epi) {
    if (ctx.trellis_in_buf != nullptr || epi.group != GGML_CUDA_TRELLIS_EPI_SITU || next == nullptr ||
        next->op != GGML_OP_TRELLIS_MM) {
        return false;
    }
    const ggml_tensor * x   = next->src[6];
    const ggml_tensor * ids = next->src[7];
    const int m      = ggml_get_op_params_i32(gate_up, 0);
    const int rot    = ggml_get_op_params_i32(gate_up, 3);
    const int n_used = (int) gate_up->ne[1];
    const int n_tok  = (int) gate_up->ne[2];
    // next reads out as its input with the same ids, one part and the situ's rotation blocks, so situ block (bx, slot) holds exactly next's input block (bx, slot); one token or a verify step
    if (x != out || ids == nullptr || ids != gate_up->src[7] || ggml_get_op_params_i32(next, 1) != 1 ||
        ggml_get_op_params_i32(next, 2) != rot || x->ne[0] != m || x->ne[1] != n_used || x->ne[2] != n_tok ||
        !ggml_is_contiguous(x) || next->ne[1] != n_used || next->ne[2] != n_tok || n_tok > 8 || rot % 12 != 0 ||
        rot/12 > TRELLIS_ROT_THREADS) {
        return false;
    }
    const size_t size = (size_t) m*n_used*n_tok*sizeof(float);
    ctx.trellis_in_buf  = ctx.pool().alloc(size, &ctx.trellis_in_size);
    ctx.trellis_in_dst  = next;
    const ggml_tensor * io = next->src[9];
    epi.nx_xr       = (float *) ctx.trellis_in_buf;
    epi.nx_desc     = (const int32_t *) next->src[1]->data;
    epi.nx_signs    = (const uint8_t *) next->src[3]->data;
    epi.nx_signs_s1 = next->src[3]->nb[1];
    epi.nx_io       = io ? (const float *) io->data : nullptr;
    epi.nx_io_s1    = io ? io->nb[1]/sizeof(float) : 0;
    return true;
}

void ggml_cuda_trellis_situ_next_release(ggml_backend_cuda_context & ctx) {
    if (ctx.trellis_in_buf) {
        ctx.pool().free(ctx.trellis_in_buf, ctx.trellis_in_size);
    }
    ctx.trellis_in_dst  = nullptr;
    ctx.trellis_in_buf  = nullptr;
    ctx.trellis_in_size = 0;
}

// one block per token: decode the n/chunk streams, DCT-III across chunks, Walsh-Hadamard within each chunk, signs
static __global__ void trellis_get_rows_kernel(
        const uint16_t * __restrict__ codes, const int32_t * __restrict__ rows, const int32_t * __restrict__ desc,
        const half * __restrict__ scale, const uint8_t * __restrict__ signs, const half * __restrict__ lut,
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int n, const int chunk,
        const int64_t ids_s0, const int64_t dst_s1) {
    extern __shared__ float smem[];
    const int n_chunk = n/chunk;
    float * hat = smem;
    float * y   = hat + n;
    float * dct = y + n;

    const int t = blockIdx.x;
    const int v = ids[t*ids_s0];
    const int32_t * ri = rows + 2*v;
    const int32_t * d  = desc + ri[1]*GGML_TRELLIS_DESC;
    const int      bits = d[1];
    const uint32_t nw   = (uint32_t) (chunk*bits/16);
    const uint32_t a0   = (uint32_t) d[4];
    const uint32_t a1   = (uint32_t) d[5];
    const half   * tb   = lut + (uint32_t) d[3];
    const float    rs   = __half2float(scale[v]);
    const uint16_t * w  = codes + (uint32_t) ri[0];

    for (int idx = threadIdx.x; idx < n; idx += blockDim.x) {
        const int c = idx / chunk;
        const int i = idx % chunk;
        const uint16_t * wc = w + (int64_t) c*nw;
        const uint32_t pb = (uint32_t) (i*bits);
        const uint32_t wi = pb >> 4;
        const uint32_t win = ((uint32_t) __ldg(wc + wi) << 16) | __ldg(wc + (wi + 1 == nw ? 0 : wi + 1));
        const uint32_t st = (win >> (16 - (pb & 15))) & 0xFFFF;
        hat[idx] = __half2float(tb[(((st*a0) & 0xFFFF) >> 10) + (((st*a1) & 0xFFFF) >> 10)])*rs;
    }
    for (int idx = threadIdx.x; idx < n_chunk*n_chunk; idx += blockDim.x) {
        const int k = idx / n_chunk;
        const int i = idx % n_chunk;
        const double ck = k == 0 ? sqrt(1.0/n_chunk) : sqrt(2.0/n_chunk);
        dct[idx] = (float) (ck*cos(acos(-1.0)*k*(i + 0.5)/n_chunk));
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < n; idx += blockDim.x) {
        const int j = idx / chunk;
        const int i = idx % chunk;
        float acc = 0.0f;
        for (int k = 0; k < n_chunk; ++k) {
            acc += dct[k*n_chunk + j]*hat[k*chunk + i];
        }
        y[idx] = acc;
    }
    __syncthreads();

    trellis_fwht_smem(y, hat, n, chunk);

    float * o = dst + t*dst_s1;
    for (int idx = threadIdx.x; idx < n; idx += blockDim.x) {
        o[idx] = y[idx]*trellis_sign(signs, idx);
    }
}

void ggml_cuda_op_trellis_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * codes = dst->src[0];
    const ggml_tensor * rows  = dst->src[1];
    const ggml_tensor * desc  = dst->src[2];
    const ggml_tensor * scale = dst->src[3];
    const ggml_tensor * signs = dst->src[4];
    const ggml_tensor * lut   = dst->src[5];
    const ggml_tensor * ids   = dst->src[6];

    const int n       = ggml_get_op_params_i32(dst, 0);
    const int chunk   = ggml_get_op_params_i32(dst, 1);
    const int n_chunk = n/chunk;
    const int n_tok   = (int) ids->ne[0];
    if (n_tok == 0) {
        return;
    }

    const size_t shm = (2*(size_t) n + (size_t) n_chunk*n_chunk)*sizeof(float);
    trellis_get_rows_kernel<<<n_tok, 256, shm, ctx.stream()>>>(
        (const uint16_t *) codes->data, (const int32_t *) rows->data, (const int32_t *) desc->data,
        (const half *) scale->data, (const uint8_t *) signs->data, (const half *) lut->data,
        (const int32_t *) ids->data, (float *) dst->data, n, chunk, ids->nb[0]/sizeof(int32_t), dst->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

// the model loader asks with only src[0] set to place the weights
bool ggml_cuda_trellis_supported(const ggml_tensor * op) {
    if (op->op == GGML_OP_TRELLIS_MM) {
        const ggml_tensor * x = op->src[6];
        if (x == nullptr) {
            return true;
        }
        const int rot_in  = ggml_get_op_params_i32(op, 2);
        const int rot_out = ggml_get_op_params_i32(op, 3);
        // at most 4096 matrices: trellis_lists_kernel keeps two ints per expert in shared memory
        return x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 && x->nb[2] % sizeof(float) == 0 &&
            rot_in <= TRELLIS_MAX_ROT && rot_out <= TRELLIS_MAX_ROT && op->src[1]->ne[1] <= 4096;
    }
    if (op->op == GGML_OP_TRELLIS_GET_ROWS) {
        const int n       = ggml_get_op_params_i32(op, 0);
        const int chunk   = ggml_get_op_params_i32(op, 1);
        if (op->src[6] == nullptr || chunk <= 0) {
            return true;
        }
        const int n_chunk = n/chunk;
        return (2*(size_t) n + (size_t) n_chunk*n_chunk)*sizeof(float) <= 48*1024;
    }
    return false;
}

#else

void ggml_cuda_op_trellis_mm(ggml_backend_cuda_context &, ggml_tensor * dst) {
    GGML_LOG_ERROR("%s: trellis ops need CUDA\n", ggml_op_desc(dst));
}

bool ggml_cuda_trellis_epi_supported(const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_trellis_epi_tok_supported(const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_trellis_epi_grouped_supported(const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_op_trellis_mm_epi(ggml_backend_cuda_context &, ggml_tensor * dst, const ggml_cuda_trellis_epi &) {
    GGML_LOG_ERROR("%s: trellis ops need CUDA\n", ggml_op_desc(dst));
}

bool ggml_cuda_trellis_group_supported(const ggml_tensor *) {
    return false;
}

bool ggml_cuda_trellis_pending_done(const ggml_backend_cuda_context &, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_op_trellis_mm_group(ggml_backend_cuda_context &, ggml_tensor * const *, int, const ggml_cuda_trellis_group_out *) {
    return false;
}

void ggml_cuda_trellis_pending_release(ggml_backend_cuda_context &) {
}

bool ggml_cuda_trellis_situ_next(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_cuda_trellis_epi &) {
    return false;
}

void ggml_cuda_trellis_situ_next_release(ggml_backend_cuda_context &) {
}

void ggml_cuda_op_trellis_get_rows(ggml_backend_cuda_context &, ggml_tensor * dst) {
    GGML_LOG_ERROR("%s: trellis ops need CUDA\n", ggml_op_desc(dst));
}

bool ggml_cuda_trellis_supported(const ggml_tensor *) {
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
