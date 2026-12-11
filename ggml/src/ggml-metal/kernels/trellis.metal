#include "common.h"

// slots per unit, at most GGML_METAL_TRELLIS_NS
constant int  FC_trellis_ns    [[function_constant(FC_TRELLIS + 0)]];
// the ops of the output rotation after the matmul, GGML_METAL_TRELLIS_EPI_* bits
constant int  FC_trellis_epi   [[function_constant(FC_TRELLIS + 1)]];
// the decode paths of a one-token matmul pipeline, GGML_METAL_TRELLIS_PATH_* bits
constant int  FC_trellis_paths [[function_constant(FC_TRELLIS + 2)]];

#define TRELLIS_KIND_HASH  0
#define TRELLIS_KIND_NVFP4 2
#define TRELLIS_KIND_VHASH 3

// rows of the radix-12 and radix-20 Hadamard factors, bit j set = +1
constant uint ktrellis_h12[12] = {
    0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45, 0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5,
};
constant uint ktrellis_h20[20] = {
    0xffffd, 0x55554, 0x0c3f7, 0xa6951, 0x30cdf, 0x9a645, 0xc307f, 0x69a15, 0x0fd0f, 0xa54a5,
    0x33733, 0x99199, 0xc1fc3, 0x68569, 0xf430f, 0x529a5, 0xdcc33, 0x46699, 0x7f0c3, 0x15a69,
};

static inline float trellis_sign(device const uchar * bits, int i) {
    return (bits[i >> 3] >> (7 - (i & 7))) & 1 ? 1.0f : -1.0f;
}

template <int R>
static inline void trellis_radix(threadgroup float * y, int p2, float s, constant uint * H) {
    float v[R];
    FOR_UNROLL (int c = 0; c < R; ++c) {
        v[c] = y[c*p2];
    }
    FOR_UNROLL (int a = 0; a < R; ++a) {
        const uint h = H[a];
        float acc = 0.0f;
        FOR_UNROLL (int c = 0; c < R; ++c) {
            acc += (h >> c) & 1 ? v[c] : -v[c];
        }
        y[a*p2] = acc*s;
    }
}

// orthonormal Walsh-Hadamard transform of x[0, len) in blocks of blk (2^k, 12*2^k or 20*2^k), s = 1/sqrt(blk); x must be synchronized before the call and is after it
static void trellis_fwht_tg(threadgroup float * x, int len, int blk, float s, ushort tid, ushort nth) {
    const int radix = blk % 12 == 0 ? 12 : blk % 20 == 0 ? 20 : 1;
    const int p2    = blk/radix;
    for (int h = 1; h < p2; h <<= 1) {
        for (int i = tid; i < len/2; i += nth) {
            const int j = ((i & ~(h - 1)) << 1) | (i & (h - 1));
            const float a = x[j];
            const float b = x[j + h];
            x[j]     = a + b;
            x[j + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (radix == 12) {
        for (int i = tid; i < len/12; i += nth) {
            trellis_radix<12>(x + (i/p2)*blk + i%p2, p2, s, ktrellis_h12);
        }
    } else if (radix == 20) {
        for (int i = tid; i < len/20; i += nth) {
            trellis_radix<20>(x + (i/p2)*blk + i%p2, p2, s, ktrellis_h20);
        }
    } else {
        for (int i = tid; i < len; i += nth) {
            x[i] *= s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline int trellis_expert(constant ggml_metal_kargs_trellis_mm & args, device const char * ids, int slot) {
    if (!args.has_ids) {
        return 0;
    }
    return *(device const int32_t *) (ids + (slot % args.n_used)*args.nb_ids0 + (slot / args.n_used)*args.nb_ids1);
}

// the 32 bits of a lane's stream window that start at bit o of word hi (words MSB first, lo follows hi)
static inline uint trellis_win(uint hi, uint lo, uint o) {
    return (hi << o) | ((lo >> 1) >> (31 - o));
}

// kind 0: the 8 weights of a lane from its 64-bit window A:B, state k at bit k*B0
template <int B0>
static inline void trellis_hash8(uint A, uint B, uint a0, uint a1, threadgroup const float * sl, thread float4 & wa, thread float4 & wb) {
    const uint M = (A << 16) | (B >> 16);
    float w[8];
    FOR_UNROLL (int k = 0; k < 8; ++k) {
        const int    t = k*B0;
        const ushort s = (ushort) (t <= 16 ? A >> (16 - t) : M >> (32 - t));
        w[k] = sl[((ushort) (s*(ushort) a0) >> 10) + ((ushort) (s*(ushort) a1) >> 10)];
    }
    wa = float4(w[0], w[1], w[2], w[3]);
    wb = float4(w[4], w[5], w[6], w[7]);
}

// slot lists of the experts in use, cut into units of at most ns slots: [n_units, 3 pad, units (e, first, count, 0), sorted slots]
kernel void kernel_trellis_map(
        constant ggml_metal_kargs_trellis_mm & args,
        device const char * ids,
        device       char * scr,
        threadgroup  int  * shm [[threadgroup(0)]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int n_exp  = args.n_exp;
    threadgroup atomic_int * cnt = (threadgroup atomic_int *) shm;
    threadgroup atomic_int * cur = (threadgroup atomic_int *) (shm + n_exp);
    device int  * mp    = (device int *) (scr + args.o_map);
    device int4 * units = (device int4 *) (mp + 4);
    device int  * order = mp + 4 + 4*args.n_slot;

    for (int e = tid; e < n_exp; e += nth) {
        atomic_store_explicit(cnt + e, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = tid; s < args.n_slot; s += nth) {
        atomic_fetch_add_explicit(cnt + trellis_expert(args, ids, s), 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int off = 0;
        int nu  = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = atomic_load_explicit(cnt + e, memory_order_relaxed);
            for (int i = 0; i < c; i += args.ns) {
                units[nu++] = int4(e, off + i, min(args.ns, c - i), 0);
            }
            atomic_store_explicit(cur + e, off, memory_order_relaxed);
            off += c;
        }
        mp[0] = nu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = tid; s < args.n_slot; s += nth) {
        order[atomic_fetch_add_explicit(cur + trellis_expert(args, ids, s), 1, memory_order_relaxed)] = s;
    }
}

// xr = H_in(su * in * x) per slot and part, one block of the rotation per threadgroup; with a gate, x = sigmoid(x)*xb
kernel void kernel_trellis_rot_in(
        constant ggml_metal_kargs_trellis_mm & args,
        device const int32_t * desc,
        device const uchar   * signs,
        device const char    * x,
        device const char    * ids,
        device const float   * io,
        device       char    * scr,
        device const float   * xb,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int n    = args.n;
    const int m    = args.m;
    const int slot = tgpig.y / args.n_part;
    const int p    = tgpig.y % args.n_part;
    const int e    = trellis_expert(args, ids, slot);
    const int im   = e*args.n_part + p;
    const int blk  = args.blk_in;
    const int c0   = tgpig.x*blk;
    const bool rot = desc[im*8] != TRELLIS_KIND_NVFP4;

    device const float * xs = (device const float *) (x + (slot % args.n_used % args.n_x)*args.nb_x1 + (slot / args.n_used)*args.nb_x2);
    device const float * si = io + (int64_t) e*(n + m*args.n_part);
    device const uchar * su = signs + (int64_t) im*(n/8 + m/8);
    device       float * xo = (device float *) (scr + args.o_xr) + ((int64_t) slot*args.n_part + p)*n;

    if (!rot || args.rot_in <= 1) {
        for (int c = c0 + tid; c < min(c0 + blk, n); c += nth) {
            float v = xs[c];
            if (args.gate_in) {
                v = (1.0f/(1.0f + exp(-v)))*xb[c];
            }
            if (args.has_io) {
                v *= si[c];
            }
            xo[c] = rot ? v*trellis_sign(su, c) : v;
        }
        return;
    }
    for (int i = tid; i < blk; i += nth) {
        const int c = c0 + i;
        float v = xs[c];
        if (args.gate_in) {
            v = (1.0f/(1.0f + exp(-v)))*xb[c];
        }
        if (args.has_io) {
            v *= si[c];
        }
        shm[i] = v*trellis_sign(su, c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    trellis_fwht_tg(shm, blk, blk, args.s_in, tid, nth);
    for (int i = tid; i < blk; i += nth) {
        xo[c0 + i] = shm[i];
    }
}

// the epilogue of a one-token matmul on the values v = shm[0, blk) of channels r0 + i, written to out
static void trellis_epi_apply(
        constant ggml_metal_kargs_trellis_epi & e,
        threadgroup float * shm, int blk, int r0,
        device       float * out,
        device const float * past,
        device const float * cw,
        device const float * dyn,
        device const float * res,
        device const float * gate,
        device const float * rw,
        device const float * f,
        device       float * state,
        ushort tid, ushort nth) {
    const int  F    = FC_trellis_epi;
    const bool rows = (F & (GGML_METAL_TRELLIS_EPI_L2 | GGML_METAL_TRELLIS_EPI_RMS)) != 0;

    for (int i = tid; i < blk; i += nth) {
        const int c = r0 + i;
        float o = shm[i];
        if (F & GGML_METAL_TRELLIS_EPI_CONV) {
            const int K = e.K;
            float x[GGML_METAL_TRELLIS_EPI_MAX_K];
            for (int j = 0; j < K - 1; ++j) {
                x[j] = past[c*e.past_s1 + j];
            }
            x[K - 1] = o;
            float y = 0.0f;
            for (int j = 0; j < K; ++j) {
                y += x[j]*cw[c*K + j];
            }
            if (F & GGML_METAL_TRELLIS_EPI_DYN) {
                device const float * d = dyn + (c/e.dyn_hs)*K;
                for (int lag = 0; lag < K; ++lag) {
                    y += x[K - 1 - lag]*d[lag];
                }
            }
            o = e.cscale*(o + y) + e.cbias;
            if (F & GGML_METAL_TRELLIS_EPI_RES) {
                o = res[c] + o;
            }
            for (int j = 0; j < K - 1; ++j) {
                state[c*e.state_s1 + j] = x[j + 1];
            }
        }
        if (F & GGML_METAL_TRELLIS_EPI_GATE) {
            o = gate[c]*(1.0f/(1.0f + exp(-o)));
        }
        if (!rows) {
            out[c] = o;
        } else {
            shm[i] = (F & GGML_METAL_TRELLIS_EPI_RW) ? o*rw[c % e.rw_n] : o;
        }
    }
    if (!rows) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // rows of rlen channels, one simdgroup per row
    const int   rlen = e.rlen;
    const int   lane = tid % 32;
    const int   nsg  = nth/32;
    const float fc   = (F & GGML_METAL_TRELLIS_EPI_F) ? f[0] : 1.0f;
    for (int row = tid/32; row < blk/rlen; row += nsg) {
        threadgroup const float * v = shm + row*rlen;
        float sum = 0.0f;
        for (int j = lane; j < rlen; j += 32) {
            sum += v[j]*v[j];
        }
        sum = simd_sum(sum);
        const float s = (F & GGML_METAL_TRELLIS_EPI_L2) ? rsqrt(max(sum, e.eps*e.eps)) : rsqrt(sum/rlen + e.eps);
        for (int j = lane; j < rlen; j += 32) {
            float y = s*v[j];
            if (F & GGML_METAL_TRELLIS_EPI_L2) {
                y = (e.rscale*y + e.rbias)*fc;
            }
            out[r0 + row*rlen + j] = y;
        }
    }
}

// where the output rotation of one slot and part reads z and its signs, scale and io
struct trellis_out_src {
    device const float * zo;
    device const uchar * sv;
    device const float * so;
    float sc;
    bool  rot;
};

static inline trellis_out_src trellis_out_at(
        constant ggml_metal_kargs_trellis_mm & args,
        device const int32_t * desc,
        device const uchar   * signs,
        device const float   * scale,
        device const char    * ids,
        device const float   * io,
        device const char    * scr,
        int slot, int p) {
    const int e  = trellis_expert(args, ids, slot);
    const int im = e*args.n_part + p;

    trellis_out_src o;
    o.zo  = (device const float *) (scr + args.o_z) + ((int64_t) slot*args.n_part + p)*args.m;
    o.sv  = signs + (int64_t) im*(args.n/8 + args.m/8) + args.n/8;
    o.so  = io + (int64_t) e*(args.n + args.m*args.n_part) + args.n + p*args.m;
    o.sc  = scale[im];
    o.rot = desc[im*8] != TRELLIS_KIND_NVFP4;
    return o;
}

// row r of the output, y = its block after the Hadamard transform
static inline float trellis_out_val(constant ggml_metal_kargs_trellis_mm & args, thread const trellis_out_src & o, threadgroup const float * y, int i, int r) {
    float v = o.rot ? o.sc*(args.rot_out > 1 ? y[i] : o.zo[r])*trellis_sign(o.sv, r) : o.sc*o.zo[r];
    if (args.has_io) {
        v *= o.so[r];
    }
    return v;
}

// a threadgroup per block of the rotation and: one part of one slot, both parts of a slot (situ) or every slot (combine)
kernel void kernel_trellis_rot_out(
        constant ggml_metal_kargs_trellis_mm  & args,
        constant ggml_metal_kargs_trellis_epi & epi,
        device const int32_t * desc,
        device const uchar   * signs,
        device const float   * scale,
        device const char    * ids,
        device const float   * io,
        device const char    * scr,
        device       char    * dst,
        device const float   * past,
        device const float   * cw,
        device const float   * dyn,
        device const float   * res,
        device const float   * gate,
        device const float   * rw,
        device const float   * f,
        device       float   * state,
        device const float   * ew,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int  F    = FC_trellis_epi;
    const bool situ = (F & GGML_METAL_TRELLIS_EPI_SITU) != 0;
    const bool comb = (F & GGML_METAL_TRELLIS_EPI_COMB) != 0;
    const int  m    = args.m;
    const int  blk  = args.blk_out;
    const int  r0   = tgpig.x*blk;
    const int  nb   = situ ? args.n_part : comb ? args.n_used : 1;
    const int  sl   = situ ? (int) tgpig.y : (int) tgpig.y / args.n_part;
    const int  p1   = situ || comb ? 0 : (int) tgpig.y % args.n_part;

    // block b: part b of slot sl (situ), slot b (combine) or part p1 of slot sl
    #define TRELLIS_OUT_AT(b) trellis_out_at(args, desc, signs, scale, ids, io, scr, comb ? (b) : sl, situ ? (b) : p1)

    if (args.rot_out > 1 && (nb > 1 || TRELLIS_OUT_AT(0).rot)) {
        for (int b = 0; b < nb; ++b) {
            device const float * zo = TRELLIS_OUT_AT(b).zo;
            for (int i = tid; i < blk; i += nth) {
                shm[b*blk + i] = zo[r0 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        trellis_fwht_tg(shm, nb*blk, blk, args.s_out, tid, nth);
    }

    if (situ) {
        const trellis_out_src og = TRELLIS_OUT_AT(0);
        const trellis_out_src ou = TRELLIS_OUT_AT(1);
        device float * out = (device float *) dst + (int64_t) sl*m;
        for (int i = tid; i < blk; i += nth) {
            const int   r = r0 + i;
            const float g = trellis_out_val(args, og, shm, i, r);
            const float u = trellis_out_val(args, ou, shm + blk, i, r);
            const float a = epi.ss[1]*precise::tanh(epi.ss[0]*g + epi.sb[0]) + epi.sb[1];
            const float c = epi.ss[3]*precise::tanh(epi.ss[2]*u + epi.sb[2]) + epi.sb[3];
            out[r] = (a*(1.0f/(1.0f + exp(-g))))*c;
        }
        return;
    }

    if (comb) {
        for (int i = tid; i < blk; i += nth) {
            const int r = r0 + i;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const float v = trellis_out_val(args, TRELLIS_OUT_AT(b), shm + b*blk, i, r)*ew[b*epi.ew_s1];
                acc = b == 0 ? v : acc + v;
            }
            shm[i] = acc;
        }
    } else {
        const trellis_out_src o = TRELLIS_OUT_AT(0);
        device float * yo = (device float *) (dst + (sl % args.n_used)*args.nb_d1 + (sl / args.n_used)*args.nb_d2) + p1*m;
        for (int i = tid; i < blk && r0 + i < m; i += nth) {
            const float v = trellis_out_val(args, o, shm, i, r0 + i);
            if (F) {
                shm[i] = v;
            } else {
                yo[r0 + i] = v;
            }
        }
    }
    #undef TRELLIS_OUT_AT

    if (F) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        trellis_epi_apply(epi, shm, blk, r0, (device float *) dst, past, cw, dyn, res, gate, rw, f, state, tid, nth);
    }
}

// z = T xr for more than one token: one simdgroup per 16-row strip and k-split, a lane takes row lane/2 and 8 columns of each tile
kernel void kernel_trellis_mm(
        constant ggml_metal_kargs_trellis_mm & args,
        device const uint    * codes,
        device const int32_t * desc,
        device const half    * gamma,
        device const half    * lut,
        device const char    * ids,
        device const float   * rbs,
        device       char    * scr,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int NS = FC_trellis_ns;
    const int n  = args.n;
    const int m  = args.m;
    const int Mb = m/16;
    const int Nb = n/16;
    const int np = args.n_part;
    const int p  = tgpig.z;
    const int u  = tgpig.y;

    device const int * mp = (device const int *) (scr + args.o_map);

    int e   = 0;
    int cnt = 1;
    int slot[GGML_METAL_TRELLIS_NS];
    if (args.mapped) {
        if (u >= mp[0]) {
            return;
        }
        const int4 un = ((device const int4 *) (mp + 4))[u];
        device const int * order = mp + 4 + 4*args.n_slot;
        e   = un.x;
        cnt = un.z;
        FOR_UNROLL (int j = 0; j < NS; ++j) {
            slot[j] = order[un.y + min(j, cnt - 1)];
        }
    } else if (args.has_ids) {
        e = trellis_expert(args, ids, u);
        FOR_UNROLL (int j = 0; j < NS; ++j) {
            slot[j] = u;
        }
    } else {
        cnt = min(NS, args.n_slot - u*NS);
        FOR_UNROLL (int j = 0; j < NS; ++j) {
            slot[j] = u*NS + min(j, cnt - 1);
        }
    }

    const int im = e*np + p;
    device const int32_t * d = desc + im*8;
    const int  kind = d[0];
    const int  bits = d[1];
    const uint a0   = d[4];
    const uint a1   = d[5];
    const bool colg = d[6] == 1;

    threadgroup float * sl = shm;
    threadgroup float * sr = shm + 256;

    if (kind == TRELLIS_KIND_HASH || kind == TRELLIS_KIND_VHASH) {
        device const half * t = lut + (uint) d[3];
        for (int i = tid; i < (kind == TRELLIS_KIND_HASH ? 127 : 256); i += nth) {
            sl[i] = (float) t[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int  rsi    = sgitg % args.rs;
    const int  ksi    = sgitg / args.rs;
    const int  a      = tgpig.x*args.rs + rsi;
    const bool active = a < Mb;
    const int  b0     = ksi*Nb/args.ks;
    const int  b1     = (ksi + 1)*Nb/args.ks;
    const int  ri     = lane >> 1;
    const int  ci     = (lane & 1)*8;

    float acc[GGML_METAL_TRELLIS_NS];
    FOR_UNROLL (int j = 0; j < NS; ++j) {
        acc[j] = 0.0f;
    }

    device const float * xd[GGML_METAL_TRELLIS_NS];
    FOR_UNROLL (int j = 0; j < NS; ++j) {
        xd[j] = (device const float *) (scr + args.o_xr) + ((int64_t) slot[j]*np + p)*n + ci;
    }

    device const half  * g   = gamma + (int64_t) im*(Mb + Nb);
    device const uint  * cw  = codes + ((uint) d[2] >> 1);
    device const float * rbr = rbs + (int64_t) (a*16 + ri)*args.n_rbs;
    const int gw = args.n_rbs ? n/args.n_rbs : 1;

// acc[j] += gs * <(wa, wb), x[16 b + ci, +8)> for the unit's slots
#define TRELLIS_ACC(wa, wb, gs, b)                                                            \
    FOR_UNROLL (int j = 0; j < NS; ++j) {                                                    \
        if (j < cnt) {                                                                       \
            const float4 xa = *(device const float4 *) (xd[j] + 16*(b));                    \
            const float4 xb = *(device const float4 *) (xd[j] + 16*(b) + 4);                \
            acc[j] += (gs)*(dot((wa), xa) + dot((wb), xb));                                  \
        }                                                                                    \
    }

// the tile scale: wave or column gamma, times the row-group scale
#define TRELLIS_GS(b) ((float) g[colg ? (b) : (a + (b) <= Nb - 1 ? Mb + Nb - 1 - (a + (b)) : Mb + Nb - 2 - (a + (b)))]* \
        (args.n_rbs ? rbr[(16*(b))/gw] : 1.0f))

    if (active && kind == TRELLIS_KIND_VHASH) {
        const int W32 = 2*bits;
        const int pb  = 2*lane*bits;
        const int j0  = pb >> 5;
        const int j1  = j0 + 1 == W32 ? 0 : j0 + 1;
        const uint o  = pb & 31;
        device const uint * tw = cw + (int64_t) a*Nb*W32 + lane;
        uint vn = lane < W32 ? tw[b0*W32] : 0;
        for (int b = b0; b < b1; ++b) {
            uint v = vn;
            if (b + 1 < b1 && lane < W32) {
                vn = tw[(b + 1)*W32];
            }
            v = (v << 16) | (v >> 16);
            const uint hi = simd_shuffle(v, (ushort) j0);
            const uint lo = simd_shuffle(v, (ushort) j1);
            const uint A  = trellis_win(hi, lo, o);
            const uint s0 = A >> 16;
            const uint s1 = (A >> (16 - bits)) & 0xFFFF;
            const uint h0 = ((s0*a0) >> 16) | ((s0*a1) & 0xFFFF0000u);
            const uint h1 = ((s1*a0) >> 16) | ((s1*a1) & 0xFFFF0000u);
            const float4 wa = float4(sl[h0 & 255], sl[(h0 >> 8) & 255], sl[(h0 >> 16) & 255], sl[h0 >> 24]);
            const float4 wb = float4(sl[h1 & 255], sl[(h1 >> 8) & 255], sl[(h1 >> 16) & 255], sl[h1 >> 24]);
            const float gs = TRELLIS_GS(b);
            TRELLIS_ACC(wa, wb, gs, b);
        }
    } else if (active && kind == TRELLIS_KIND_HASH && bits <= 4) {
        const int W32 = 8*bits;
        const int pb  = 8*lane*bits;
        const int j0  = pb >> 5;
        const int j1  = j0 + 1 == W32 ? 0 : j0 + 1;
        const uint o  = pb & 31;
        device const uint * tw = cw + (int64_t) a*Nb*W32 + lane;
        uint vn = lane < W32 ? tw[b0*W32] : 0;
// one tile loop per state width, the state offsets are constants
#define TRELLIS_HASH_LOOP(B0)                                                                \
        for (int b = b0; b < b1; ++b) {                                                      \
            uint v = vn;                                                                     \
            if (b + 1 < b1 && lane < W32) {                                                  \
                vn = tw[(b + 1)*W32];                                                        \
            }                                                                                \
            v = (v << 16) | (v >> 16);                                                       \
            const uint hi = simd_shuffle(v, (ushort) j0);                                    \
            const uint lo = simd_shuffle(v, (ushort) j1);                                    \
            float4 wa, wb;                                                                   \
            trellis_hash8<B0>(trellis_win(hi, lo, o), lo << o, a0, a1, sl, wa, wb);          \
            const float gs = TRELLIS_GS(b);                                                  \
            TRELLIS_ACC(wa, wb, gs, b);                                                      \
        }
        switch (bits) {
            case 1:  TRELLIS_HASH_LOOP(1); break;
            case 2:  TRELLIS_HASH_LOOP(2); break;
            case 3:  TRELLIS_HASH_LOOP(3); break;
            default: TRELLIS_HASH_LOOP(4); break;
        }
#undef TRELLIS_HASH_LOOP
    } else if (active && kind == TRELLIS_KIND_HASH) {
        const int W16 = 16*bits;
        for (int b = b0; b < b1; ++b) {
            device const ushort * tw = (device const ushort *) (cw + ((int64_t) a*Nb + b)*8*bits);
            float w[8];
            FOR_UNROLL (int k = 0; k < 8; ++k) {
                const int  q  = (8*lane + k)*bits;
                const int  wi = q >> 4;
                const uint ww = ((uint) tw[wi] << 16) | tw[wi + 1 == W16 ? 0 : wi + 1];
                const uint s  = (ww >> (16 - (q & 15))) & 0xFFFF;
                w[k] = sl[((s*a0 & 0xFFFF) >> 10) + ((s*a1 & 0xFFFF) >> 10)];
            }
            const float4 wa = float4(w[0], w[1], w[2], w[3]);
            const float4 wb = float4(w[4], w[5], w[6], w[7]);
            const float gs = TRELLIS_GS(b);
            TRELLIS_ACC(wa, wb, gs, b);
        }
    } else if (active && kind == TRELLIS_KIND_NVFP4) {
        device const uchar * q8 = (device const uchar *) cw;
        const int64_t rb = (int64_t) (a*16 + ri)*n;
        for (int b = b0; b < b1; ++b) {
            const int64_t c  = rb + 16*b + ci;
            const uint    qv = *(device const uint *) (q8 + c/2);
            const float   sc = f8_e4m3_to_fp32(q8[(int64_t) m*n/2 + c/16]);
            const float4 wa = sc*float4(kvalues_mxfp4_f[qv & 15], kvalues_mxfp4_f[(qv >> 4) & 15],
                                        kvalues_mxfp4_f[(qv >> 8) & 15], kvalues_mxfp4_f[(qv >> 12) & 15]);
            const float4 wb = sc*float4(kvalues_mxfp4_f[(qv >> 16) & 15], kvalues_mxfp4_f[(qv >> 20) & 15],
                                        kvalues_mxfp4_f[(qv >> 24) & 15], kvalues_mxfp4_f[qv >> 28]);
            TRELLIS_ACC(wa, wb, 1.0f, b);
        }
    }

#undef TRELLIS_GS
#undef TRELLIS_ACC

    FOR_UNROLL (int j = 0; j < NS; ++j) {
        acc[j] += simd_shuffle_xor(acc[j], 1);
    }

    device float * z = (device float *) (scr + args.o_z);
    if (args.ks == 1) {
        if (active && (lane & 1) == 0) {
            FOR_UNROLL (int j = 0; j < NS; ++j) {
                if (j < cnt) {
                    z[((int64_t) slot[j]*np + p)*m + a*16 + ri] = acc[j];
                }
            }
        }
        return;
    }
    if ((lane & 1) == 0) {
        FOR_UNROLL (int j = 0; j < NS; ++j) {
            sr[((ksi*args.rs + rsi)*NS + j)*16 + ri] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < args.rs*NS*16; i += nth) {
        const int r  = i % 16;
        const int j  = (i/16) % NS;
        const int rr = i/(16*NS);
        const int aa = tgpig.x*args.rs + rr;
        if (aa >= Mb || j >= cnt) {
            continue;
        }
        float sum = 0.0f;
        for (int k = 0; k < args.ks; ++k) {
            sum += sr[((k*args.rs + rr)*NS + j)*16 + r];
        }
        int sj = slot[0];
        FOR_UNROLL (int jj = 1; jj < NS; ++jj) {
            sj = jj == j ? slot[jj] : sj;
        }
        z[((int64_t) sj*np + p)*m + aa*16 + r] = sum;
    }
}

// rows per group of a tile: the fewest rows whose bits fill whole words, so every bit offset in a group is a constant
constexpr int trellis_mv_rg(int row_bits) {
    int g = 1;
    while ((g*row_bits) % 32 != 0) {
        g++;
    }
    return g;
}

// one tile at one token, V weights per state at B bits (kind 0: V = 1, the 4-wide kind: V = 4), a row group at a time:
// the scaled sum of row r times x goes to red[r*ntp]
template <int V, int B>
static inline void trellis_mv_tile(threadgroup float * red, int ntp, bool first, device const uint * wt, thread const float4 * xq,
        float gt, device const float * rbr, int n_rbs, int rc, uint a0, uint a1, threadgroup const float * sl) {
    constexpr int SPR = 16/V;
    constexpr int RB  = SPR*B;
    constexpr int RG  = trellis_mv_rg(RB);
    constexpr int WPG = RG*RB/32;
    constexpr int NG  = 16/RG;
    for (int g = 0; g < NG; ++g) {
        // w[k]: word k of the group, stream order; m[k]: the 32 stream bits from the middle of w[k] to that of w[k + 1]
        uint v[WPG + 1];
        uint w[WPG + 1];
        uint m[WPG];
        FOR_UNROLL (int k = 0; k <= WPG; ++k) {
            v[k] = wt[k < WPG || g < NG - 1 ? g*WPG + k : 0];
            w[k] = (v[k] << 16) | (v[k] >> 16);
        }
        FOR_UNROLL (int k = 0; k < WPG; ++k) {
            m[k] = (v[k] & 0xFFFF0000u) | (v[k + 1] & 0xFFFFu);
        }
        FOR_UNROLL (int j = 0; j < RG; ++j) {
            float p = 0.0f;
            FOR_UNROLL (int q = 0; q < SPR; ++q) {
                const int  P = j*RB + q*B;
                const int  o = P & 31;
                const uint s = o <= 16 ? extract_bits(w[P >> 5], 16 - o, 16) : extract_bits(m[P >> 5], 32 - o, 16);
                if (V == 4) {
                    const uint m0 = s*a0;
                    const uint m1 = s*a1;
                    p += dot(float4(sl[extract_bits(m0, 16, 8)], sl[extract_bits(m0, 24, 8)],
                                    sl[extract_bits(m1, 16, 8)], sl[extract_bits(m1, 24, 8)]), xq[q]);
                } else {
                    p += sl[extract_bits(s*a0, 10, 6) + extract_bits(s*a1, 10, 6)]*xq[q >> 2][q & 3];
                }
            }
            const int   r = g*RG + j;
            const float v = p*gt*(n_rbs ? rbr[r*n_rbs + rc] : 1.0f);
            red[r*ntp] = first ? v : red[r*ntp] + v;
        }
    }
}

// a tile of any other width or kind: runtime bit offsets
static inline void trellis_mv_tile_any(threadgroup float * red, int ntp, bool first, device const uint * wt, thread const float4 * xq,
        float gt, device const float * rbr, int n_rbs, int rc, int kind, int bits, uint a0, uint a1, threadgroup const float * sl) {
    device const ushort * tw = (device const ushort *) wt;
    const int W16 = kind == TRELLIS_KIND_VHASH ? 4*bits : 16*bits;
    for (int r = 0; r < 16; ++r) {
        float p = 0.0f;
        if (kind == TRELLIS_KIND_VHASH) {
            FOR_UNROLL (int q = 0; q < 4; ++q) {
                const int  b  = (4*r + q)*bits;
                const int  wi = b >> 4;
                const uint ww = ((uint) tw[wi] << 16) | tw[wi + 1 == W16 ? 0 : wi + 1];
                const uint s  = (ww >> (16 - (b & 15))) & 0xFFFF;
                const uint m0 = s*a0;
                const uint m1 = s*a1;
                p += dot(float4(sl[(m0 >> 16) & 255], sl[m0 >> 24], sl[(m1 >> 16) & 255], sl[m1 >> 24]), xq[q]);
            }
        } else {
            FOR_UNROLL (int q = 0; q < 16; ++q) {
                const int  b  = (16*r + q)*bits;
                const int  wi = b >> 4;
                const uint ww = ((uint) tw[wi] << 16) | tw[wi + 1 == W16 ? 0 : wi + 1];
                const uint s  = (ww >> (16 - (b & 15))) & 0xFFFF;
                p += sl[((s*a0 & 0xFFFF) >> 10) + ((s*a1 & 0xFFFF) >> 10)]*xq[q >> 2][q & 3];
            }
        }
        const float v = p*gt*(n_rbs ? rbr[r*n_rbs + rc] : 1.0f);
        red[r*ntp] = first ? v : red[r*ntp] + v;
    }
}

// z = T xr at one token per unit: a thread decodes whole 16 x 16 tiles b = lt, lt + tpb, ... of its band and keeps
// each row's partial in threadgroup memory, the threadgroup sums the partials of a row; args.rs bands of 16 rows per
// threadgroup, args.ks threads per band; units whose decode path the pipeline was not compiled for return at once
kernel void kernel_trellis_mv(
        constant ggml_metal_kargs_trellis_mm & args,
        device const uint    * codes,
        device const int32_t * desc,
        device const half    * gamma,
        device const half    * lut,
        device const char    * ids,
        device const float   * rbs,
        device       char    * scr,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int nth = ntg3.x;
    const int n   = args.n;
    const int m   = args.m;
    const int Mb  = m/16;
    const int Nb  = n/16;
    const int np  = args.n_part;
    const int p   = tgpig.z;
    const int u   = tgpig.y;
    const int nbd = args.rs;
    const int tpb = args.ks;
    const int ntp = tpb + 1;
    const int nch = max(1, nth/(nbd*16));

    const int e  = trellis_expert(args, ids, u);
    const int im = e*np + p;
    device const int32_t * d = desc + im*8;
    const int  kind = d[0];
    const int  bits = d[1];
    const uint a0   = d[4];
    const uint a1   = d[5];
    const bool colg = d[6] == 1;
    const int  pc   = kind == TRELLIS_KIND_VHASH && bits >= 2 && bits <= 10 ? 64 + bits :
                      kind == TRELLIS_KIND_HASH  && bits >= 1 && bits <= 4  ? bits : 0;
    const int  PM   = FC_trellis_paths;
    if (!(PM & (pc >= 64 ? GGML_METAL_TRELLIS_PATH_VHASH : pc > 0 ? GGML_METAL_TRELLIS_PATH_HASH : GGML_METAL_TRELLIS_PATH_ANY))) {
        return;
    }

    threadgroup float * sl  = shm;
    threadgroup float * red = shm + 256;
    threadgroup float * ws  = red + nbd*16*ntp;

    if (kind == TRELLIS_KIND_HASH || kind == TRELLIS_KIND_VHASH) {
        device const half * t = lut + (uint) d[3];
        for (int i = tid; i < (kind == TRELLIS_KIND_HASH ? 127 : 256); i += nth) {
            sl[i] = (float) t[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int  bl   = tid/tpb;
    const int  lt   = tid%tpb;
    const int  a    = tgpig.x*nbd + bl;
    const bool live = bl < nbd && a < Mb;

    if (live) {
        threadgroup float * rr = red + bl*16*ntp + lt;
        device const half  * g   = gamma + (int64_t) im*(Mb + Nb);
        device const uint  * cw  = codes + ((uint) d[2] >> 1);
        device const float * xr  = (device const float *) (scr + args.o_xr) + ((int64_t) u*np + p)*n;
        device const float * rbr = rbs + (int64_t) (a*16)*args.n_rbs;
        const int gw = args.n_rbs ? n/args.n_rbs : 1;
        const int W  = kind == TRELLIS_KIND_VHASH ? 2*bits : 8*bits;
        for (int b = lt; b < Nb; b += tpb) {
            const bool first = b == lt;
            device const float4 * x4 = (device const float4 *) (xr + 16*b);
            const float4 xq[4] = { x4[0], x4[1], x4[2], x4[3] };
            if ((PM & GGML_METAL_TRELLIS_PATH_ANY) && kind == TRELLIS_KIND_NVFP4) {
                device const uchar * q8 = (device const uchar *) cw;
                for (int r = 0; r < 16; ++r) {
                    const int64_t c  = (int64_t) (a*16 + r)*n + 16*b;
                    const uint2   qv = *(device const uint2 *) (q8 + c/2);
                    const float   sc = f8_e4m3_to_fp32(q8[(int64_t) m*n/2 + c/16]);
                    float s = 0.0f;
                    FOR_UNROLL (int h = 0; h < 2; ++h) {
                        const uint v = h ? qv.y : qv.x;
                        s += dot(float4(kvalues_mxfp4_f[v & 15], kvalues_mxfp4_f[(v >> 4) & 15],
                                        kvalues_mxfp4_f[(v >> 8) & 15], kvalues_mxfp4_f[(v >> 12) & 15]), xq[2*h]);
                        s += dot(float4(kvalues_mxfp4_f[(v >> 16) & 15], kvalues_mxfp4_f[(v >> 20) & 15],
                                        kvalues_mxfp4_f[(v >> 24) & 15], kvalues_mxfp4_f[v >> 28]), xq[2*h + 1]);
                    }
                    rr[r*ntp] = first ? sc*s : rr[r*ntp] + sc*s;
                }
                continue;
            }
            const float gt = (float) g[colg ? b : (a + b <= Nb - 1 ? Mb + Nb - 1 - (a + b) : Mb + Nb - 2 - (a + b))];
            const int   rc = (16*b)/gw;
            device const uint * wt = cw + ((int64_t) a*Nb + b)*W;
            switch (pc) {
                case 1:      if (PM & GGML_METAL_TRELLIS_PATH_HASH) trellis_mv_tile<1, 1> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 2:      if (PM & GGML_METAL_TRELLIS_PATH_HASH) trellis_mv_tile<1, 2> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 3:      if (PM & GGML_METAL_TRELLIS_PATH_HASH) trellis_mv_tile<1, 3> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 4:      if (PM & GGML_METAL_TRELLIS_PATH_HASH) trellis_mv_tile<1, 4> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 2: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 2> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 3: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 3> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 4: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 4> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 5: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 5> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 6: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 6> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 7: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 7> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 8: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 8> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 9: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 9> (rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                case 64 + 10: if (PM & GGML_METAL_TRELLIS_PATH_VHASH) trellis_mv_tile<4, 10>(rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, a0, a1, sl); break;
                default:     if (PM & GGML_METAL_TRELLIS_PATH_ANY) trellis_mv_tile_any(rr, ntp, first, wt, xq, gt, rbr, args.n_rbs, rc, kind, bits, a0, a1, sl); break;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // each row's partials summed in nch chunks, then the chunks
    const int per = (tpb + nch - 1)/nch;
    for (int i = tid; i < nbd*16*nch; i += nth) {
        const int r  = i/nch;
        const int c0 = (i%nch)*per;
        threadgroup const float * rp = red + (r/16)*16*ntp + (r%16)*ntp;
        float s = 0.0f;
        for (int c = c0; c < min(c0 + per, tpb); ++c) {
            s += rp[c];
        }
        ws[i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float * z = (device float *) (scr + args.o_z) + ((int64_t) u*np + p)*m;
    for (int i = tid; i < nbd*16; i += nth) {
        const int aa = tgpig.x*nbd + i/16;
        if (aa >= Mb) {
            continue;
        }
        float s = 0.0f;
        for (int c = 0; c < nch; ++c) {
            s += ws[i*nch + c];
        }
        z[aa*16 + i%16] = s;
    }
}

// one token per threadgroup: chunk states per stream, scale, DCT-III across chunks, Walsh-Hadamard within each chunk, signs
kernel void kernel_trellis_get_rows(
        constant ggml_metal_kargs_trellis_get_rows & args,
        device const ushort  * codes,
        device const int32_t * rows,
        device const int32_t * desc,
        device const half    * scale,
        device const uchar   * signs,
        device const half    * lut,
        device const int32_t * ids,
        device const float   * dct,
        device       char    * dst,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int n     = args.n;
    const int chunk = args.chunk;
    const int nc    = n/chunk;
    const int v     = *(device const int32_t *) ((device const char *) ids + tgpig.x*args.nb_ids0);

    device const int32_t * ri = rows + 2*v;
    device const int32_t * d  = desc + ri[1]*8;
    const int  bits = d[1];
    const uint a0   = d[4];
    const uint a1   = d[5];
    const int  W16  = chunk*bits/16;
    const float rs  = (float) scale[v];
    device const half * t = lut + (uint) d[3];

    threadgroup float * hat = shm;
    threadgroup float * y   = shm + n;

    for (int i = tid; i < n; i += nth) {
        const int c = i / chunk;
        const int k = i % chunk;
        device const ushort * w = codes + (uint) ri[0] + (int64_t) c*W16;
        const int  q  = k*bits;
        const int  wi = q >> 4;
        const uint ww = ((uint) w[wi] << 16) | w[wi + 1 == W16 ? 0 : wi + 1];
        const uint s  = (ww >> (16 - (q & 15))) & 0xFFFF;
        hat[i] = (float) t[((s*a0 & 0xFFFF) >> 10) + ((s*a1 & 0xFFFF) >> 10)]*rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < n; i += nth) {
        const int j = i / chunk;
        const int k = i % chunk;
        float acc = 0.0f;
        for (int c = 0; c < nc; ++c) {
            acc += dct[c*nc + j]*hat[c*chunk + k];
        }
        y[i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    trellis_fwht_tg(y, n, chunk, args.s_chunk, tid, nth);
    device float * yo = (device float *) (dst + tgpig.x*args.nb_d1);
    for (int i = tid; i < n; i += nth) {
        yo[i] = y[i]*trellis_sign(signs, i);
    }
}

// get_rows of rows of one float (a permutation of a vector), a thread per row
kernel void kernel_trellis_gather(
        constant ggml_metal_kargs_get_rows & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int i = tgpig.x*ntg3.x + tid;
    if (i < args.ne10) {
        const int32_t r = *((device const int32_t *) (src1 + i*args.nb10));
        *((device float *) (dst + i*args.nb1)) = *((device const float *) (src0 + r*args.nb01));
    }
}

// loop controller, first half: down = wd [rms_norm(cur); rms_norm(msg)], a simdgroup per output, the normalized input in
// threadgroup memory
kernel void kernel_loop_ctrl_down(
        constant ggml_metal_kargs_loop_ctrl & args,
        device const float * cur,
        device const float * msg,
        device const float * wd,
        device       float * down,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    n    = args.n;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;

    threadgroup float * g   = shm;
    threadgroup float * red = shm + 2*n;

    float sc = 0.0f;
    float sm = 0.0f;
    for (int k = tid; k < n; k += nth) {
        const float c = cur[k*args.cs];
        const float v = msg[k*args.ms];
        g[k]     = c;
        g[n + k] = v;
        sc += c*c;
        sm += v*v;
    }
    sc = simd_sum(sc);
    sm = simd_sum(sm);
    if (lane == 0) {
        red[sg]      = sc;
        red[32 + sg] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sc = 0.0f;
    sm = 0.0f;
    for (int s = 0; s < nsg; ++s) {
        sc += red[s];
        sm += red[32 + s];
    }
    const float rc = 1.0f/sqrt(sc/n + args.eps);
    const float rm = 1.0f/sqrt(sm/n + args.eps);
    for (int k = tid; k < n; k += nth) {
        g[k]     *= rc;
        g[n + k] *= rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int j = tgpig.x*nsg + sg;
    if (j >= args.r) {
        return;
    }
    device const float * w = wd + (int64_t) j*2*n;
    float acc = 0.0f;
    if (n % 2 == 0) {
        device const float4 * w4 = (device const float4 *) w;
        threadgroup const float4 * g4 = (threadgroup const float4 *) g;
        float4 a0 = 0.0f;
        float4 a1 = 0.0f;
        int k = lane;
        for (; k + 32 < n/2; k += 64) {
            a0 += w4[k]*g4[k];
            a1 += w4[k + 32]*g4[k + 32];
        }
        if (k < n/2) {
            a0 += w4[k]*g4[k];
        }
        a0 += a1;
        acc = (a0.x + a0.y) + (a0.z + a0.w);
    } else {
        for (int k = lane; k < 2*n; k += 32) {
            acc += w[k]*g[k];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        down[j] = acc;
    }
}

// loop controller, second half: dst = cur - tanh(wf down)*cur + tanh(wg down)*msg, a simdgroup per output row, 4 rows per
// simdgroup
kernel void kernel_loop_ctrl_up(
        constant ggml_metal_kargs_loop_ctrl & args,
        device const float * cur,
        device const float * msg,
        device const float * wf,
        device const float * wg,
        device const float * down,
        device       float * dst,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    r    = args.r;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;

    for (int j = tid; j < r; j += nth) {
        shm[j] = down[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int i1 = min(args.n, (int) (tgpig.x + 1)*nsg*4);
    for (int i = tgpig.x*nsg*4 + sg; i < i1; i += nsg) {
        device const float * f = wf + (int64_t) i*r;
        device const float * h = wg + (int64_t) i*r;
        float af = 0.0f;
        float ag = 0.0f;
        for (int j = lane; j < r; j += 32) {
            af += f[j]*shm[j];
            ag += h[j]*shm[j];
        }
        af = simd_sum(af);
        ag = simd_sum(ag);
        if (lane == 0) {
            const float c = cur[i*args.cs];
            dst[i] = (c - precise::tanh(af)*c) + precise::tanh(ag)*msg[i*args.ms];
        }
    }
}

// depth mix: states = [stack; rms_norm(cur) or cur], dst[i*Q + q] = sum_b softmax_b(scale states_b . query_q) states_b[i],
// with one query and tail rms_norm(that)*w; a threadgroup per chunk of nth channels in three steps over a scratch scr of
// n_tg*(NS + 1) floats: the partial scores of each chunk, the mix of each chunk with its sum of squares, the norm
#define DEPTH_MIX_NS (GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q + 1)

// the partial scores (b, q) at b*Q + q and the sum of squares of cur at NS - 1 of chunk tgpig.x
kernel void kernel_depth_mix_part(
        constant ggml_metal_kargs_depth_mix & args,
        device const float * stack,
        device const float * cur,
        device const float * query,
        device       float * scr,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    n    = args.n;
    const int    B0   = args.B - 1;
    const int    Q    = args.Q;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;
    const int    NS   = DEPTH_MIX_NS;
    const int    i    = tgpig.x*nth + tid;

    float acc[NS];
    FOR_UNROLL (int k = 0; k < NS; ++k) {
        acc[k] = 0.0f;
    }
    if (i < n) {
        const float c = cur[i];
        acc[NS - 1] = c*c;
        FOR_UNROLL (int q = 0; q < GGML_METAL_DEPTH_MIX_MAX_Q; ++q) if (q < Q) {
            const float qv = query[q*n + i];
            FOR_UNROLL (int b = 0; b < GGML_METAL_DEPTH_MIX_MAX_B; ++b) if (b <= B0) {
                acc[b*GGML_METAL_DEPTH_MIX_MAX_Q + q] = (b == B0 ? c : stack[b*n + i])*qv;
            }
        }
    }
    FOR_UNROLL (int k = 0; k < NS; ++k) {
        const int kb = k/GGML_METAL_DEPTH_MIX_MAX_Q;
        const int kq = k%GGML_METAL_DEPTH_MIX_MAX_Q;
        if ((kb <= B0 && kq < Q) || k == NS - 1) {
            const float v = simd_sum(acc[k]);
            if (lane == 0) {
                shm[(k == NS - 1 ? NS - 1 : kb*Q + kq)*nsg + sg] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NS) {
        float v = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            v += shm[tid*nsg + s];
        }
        scr[tgpig.x*NS + tid] = v;
    }
}

// the scores from the partials of every chunk, their softmax and the mix of chunk tgpig.x; with tail its sum of squares
kernel void kernel_depth_mix_out(
        constant ggml_metal_kargs_depth_mix & args,
        device const float * stack,
        device const float * cur,
        device       float * scr,
        device       float * dst,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    n    = args.n;
    const int    B    = args.B;
    const int    Q    = args.Q;
    const int    B0   = B - 1;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;
    const int    NS   = DEPTH_MIX_NS;
    const int    i    = tgpig.x*nth + tid;

    threadgroup float * tot = shm;
    if (tid < NS) {
        float v = 0.0f;
        for (int g = 0; g < args.n_tg; ++g) {
            v += scr[g*NS + tid];
        }
        tot[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // softmax over the rows per query, the score of cur scaled by its norm
    const float rc = args.norm ? 1.0f/sqrt(tot[NS - 1]/n + args.eps) : 1.0f;
    if (tid < Q) {
        const int q = tid;
        float mx = -INFINITY;
        for (int b = 0; b < B; ++b) {
            const float v = args.scale*(b == B0 ? rc*tot[b*Q + q] : tot[b*Q + q]);
            tot[b*Q + q] = v;
            mx = max(mx, v);
        }
        float sum = 0.0f;
        for (int b = 0; b < B; ++b) {
            const float e = exp(tot[b*Q + q] - mx);
            tot[b*Q + q] = e;
            sum += e;
        }
        for (int b = 0; b < B; ++b) {
            tot[b*Q + q] /= sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sq = 0.0f;
    if (i < n) {
        const float c = rc*cur[i];
        for (int q = 0; q < Q; ++q) {
            float o = 0.0f;
            for (int b = 0; b < B0; ++b) {
                o += tot[b*Q + q]*stack[b*n + i];
            }
            o += tot[B0*Q + q]*c;
            dst[i*Q + q] = o;
            sq += o*o;
        }
    }
    if (!args.tail) {
        return;
    }
    sq = simd_sum(sq);
    threadgroup float * part = shm + NS;
    if (lane == 0) {
        part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            v += part[s];
        }
        scr[args.n_tg*NS + tgpig.x] = v;
    }
}

// the tail: the rms norm of the one-query mix from the sums of squares of every chunk, times w
kernel void kernel_depth_mix_norm(
        constant ggml_metal_kargs_depth_mix & args,
        device const float * w,
        device const float * scr,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int i = tgpig.x*ntg3.x + tid;
    float sq = 0.0f;
    for (int g = 0; g < args.n_tg; ++g) {
        sq += scr[args.n_tg*DEPTH_MIX_NS + g];
    }
    if (i < args.n) {
        dst[i] = (dst[i]*(1.0f/sqrt(sq/args.n + args.eps_tail)))*w[i];
    }
}

// one-token attention of the R query heads of kv head g over the cells c*C .. c*C + C, the bias of a cell taken from a
// table at its relative position or, with rb, computed as w[pos]*rr - rs (0 - rs past the n_pw rows of w); one chunk
// writes the output, more write partial sums for kernel_rel_attn_merge
kernel void kernel_rel_attn(
        constant ggml_metal_kargs_rel_attn & args,
        device const char    * q,
        device const char    * k,
        device const char    * v,
        device const char    * tab,
        device const int32_t * pos,
        device const float   * mask,
        device const float   * sinks,
        device       float   * dst,
        device       float   * part,
        device       float   * fill,
        device const char    * w,
        device const float   * rr,
        device const float   * rs,
        device const float   * kcur,
        device const int64_t * kidx,
        device const float   * vcur,
        device const int64_t * vidx,
        device       char    * kc,
        device       char    * vc,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int    c    = tgpig.x;
    const int    g    = tgpig.y;
    const ushort nth  = ntg3.x;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;
    const int    D    = args.D;
    const int    R    = args.R;
    const int    C    = args.C;
    const int    DL   = D/32;
    const int    j0   = c*C;
    const int    n    = min(C, args.n_kv - j0);
    const bool   one  = args.n_c == 1;

    if (args.fill_n > 0 && c == 0 && g == 0) {
        for (int i = tid; i < args.fill_n; i += nth) {
            fill[i] = args.fill;
        }
    }

    // with sr, the new cell of kv head g into the K and V caches first, by the chunk that reads it (or the last one)
    if (args.sr) {
        const int64_t pk = kidx[0];
        if (c == min((int) (pk/C), args.n_c - 1)) {
            device half * kd = (device half *) (kc + pk*args.nb_k1) + g*D;
            for (int e = tid; e < D; e += nth) {
                kd[e] = (half) kcur[g*D + e];
            }
        }
        if (args.v_rows) {
            const int64_t pv = vidx[0];
            if (c == min((int) (pv/C), args.n_c - 1)) {
                device half * vd = (device half *) (vc + pv*args.sv_nb1) + g*D;
                for (int e = tid; e < D; e += nth) {
                    vd[e] = (half) vcur[g*D + e];
                }
            }
        } else {
            const int64_t pv = (vidx[g*D]*(int64_t) args.sv_nb1 + args.sv_off - g*(int64_t) args.nb_v2)/2;
            if (c == min((int) (pv/C), args.n_c - 1)) {
                for (int d = tid; d < D; d += nth) {
                    *((device half *) (vc + vidx[g*D + d]*args.sv_nb1)) = (half) vcur[g*D + d];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    float qr[GGML_METAL_REL_ATTN_MAX_R][8];
    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
        device const float * qh = (device const float *) (q + (g*R + h)*args.nb_q2) + lane*DL;
        FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
            qr[h][e] = qh[e];
        }
    }

    float rh[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
    if (args.rb && lane < args.n_rel) {
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            rh[h] = rr[(g*R + h)*args.n_rel + lane];
        }
    }

    // the scores, one cell per simdgroup at a time: kq*scale + (bias + mask)
    threadgroup float * sc  = shm;
    threadgroup float * red = shm + R*C;
    for (int jj = sg; jj < n; jj += nsg) {
        const int j = j0 + jj;
        const int p = pos[j];
        device const half * kr = (device const half *) (k + j*args.nb_k1 + g*args.nb_k2) + lane*DL;
        float s[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
        FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
            const float kv = kr[e];
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                s[h] += kv*qr[h][e];
            }
        }
        float t[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
        if (args.rb) {
            const float wv = p < args.n_pw && lane < args.n_rel ? ((device const float *) (w + p*args.nb_w1))[lane] : 0.0f;
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                t[h] = simd_sum(wv*rh[h]);
            }
        }
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            s[h] = simd_sum(s[h]);
        }
        if (lane == 0) {
            const float m = mask[j];
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                const float b = args.rb ? t[h] - rs[g*R + h] : *((device const float *) (tab + (g*R + h)*args.nb_t0 + p*args.nb_t1));
                sc[h*C + jj] = s[h]*args.scale + (b + m);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // softmax: the sinks join the max and the sum when one chunk has every cell; a chunk with every cell masked sums 0
    float mx[GGML_METAL_REL_ATTN_MAX_R];
    float sum[GGML_METAL_REL_ATTN_MAX_R];
    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
        mx[h] = -INFINITY;
        for (int jj = tid; jj < n; jj += nth) {
            mx[h] = max(mx[h], sc[h*C + jj]);
        }
        mx[h] = simd_max(mx[h]);
        if (lane == 0) {
            red[sg*R + h] = mx[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
        const float sk = args.sinks_fill ? args.fill : sinks[g*R + h];
        mx[h] = one ? sk : -INFINITY;
        for (int s = 0; s < nsg; ++s) {
            mx[h] = max(mx[h], red[s*R + h]);
        }
        sum[h] = 0.0f;
        const float m0 = mx[h] == -INFINITY ? 0.0f : mx[h];
        for (int jj = tid; jj < n; jj += nth) {
            const float e = exp(sc[h*C + jj] - m0);
            sc[h*C + jj] = e;
            sum[h] += e;
        }
        sum[h] = simd_sum(sum[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
        if (lane == 0) {
            red[sg*R + h] = sum[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
        sum[h] = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            sum[h] += red[s*R + h];
        }
        if (one) {
            sum[h] += exp((args.sinks_fill ? args.fill : sinks[g*R + h]) - mx[h]);
            const float inv = 1.0f/sum[h];
            for (int jj = tid; jj < n; jj += nth) {
                sc[h*C + jj] *= inv;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the values of rows of cells: one cell per simdgroup at a time and the dims over the lanes, then the sum of the
    // simdgroups
    if (args.v_rows) {
        float o[GGML_METAL_REL_ATTN_MAX_R][8] = { { 0.0f } };
        for (int jj = sg; jj < n; jj += nsg) {
            device const half * vr = (device const half *) (v + (j0 + jj)*args.nb_v0 + g*args.nb_v2) + lane*DL;
            FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
                const float vv = vr[e];
                FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                    o[h][e] += sc[h*C + jj]*vv;
                }
            }
        }
        threadgroup float * ov = red + nsg*R;
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
                ov[(sg*R + h)*D + lane*DL + e] = o[h][e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < R*D; i += nth) {
            float t = 0.0f;
            for (int s = 0; s < nsg; ++s) {
                t += ov[s*R*D + i];
            }
            const int h = i/D;
            const int d = i - h*D;
            if (one) {
                dst[(g*R + h)*D + d] = t;
            } else {
                part[((g*R + h)*args.n_c + c)*(D + 2) + d] = t;
            }
        }
    }

    // the values of transposed V: one dim per simdgroup at a time and the cells over the lanes
    for (int d = sg; d < D && !args.v_rows; d += nsg) {
        device const half * vr = (device const half *) (v + d*args.nb_v1 + g*args.nb_v2) + j0;
        float o[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
        for (int jj = lane; jj < n; jj += 32) {
            const float vv = vr[jj];
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                o[h] += sc[h*C + jj]*vv;
            }
        }
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            o[h] = simd_sum(o[h]);
        }
        if (lane == 0) {
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                if (one) {
                    dst[(g*R + h)*D + d] = o[h];
                } else {
                    part[((g*R + h)*args.n_c + c)*(D + 2) + d] = o[h];
                }
            }
        }
    }
    if (!one && tid == 0) {
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            part[((g*R + h)*args.n_c + c)*(D + 2) + D]     = mx[h];
            part[((g*R + h)*args.n_c + c)*(D + 2) + D + 1] = sum[h];
        }
    }
}

// the output of a query head from the partial sums of its chunks and its sink
kernel void kernel_rel_attn_merge(
        constant ggml_metal_kargs_rel_attn & args,
        device const float * sinks,
        device const float * part,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int D   = args.D;
    const int hh  = tgpig.x;
    const int n_c = args.n_c;
    device const float * ph = part + hh*n_c*(D + 2);

    const float sk = args.sinks_fill ? args.fill : sinks[hh];
    float m = sk;
    for (int c = 0; c < n_c; ++c) {
        m = max(m, ph[c*(D + 2) + D]);
    }
    float l = exp(sk - m);
    for (int c = 0; c < n_c; ++c) {
        l += ph[c*(D + 2) + D + 1]*exp(ph[c*(D + 2) + D] - m);
    }
    for (int d = tid; d < D; d += ntg3.x) {
        float o = 0.0f;
        for (int c = 0; c < n_c; ++c) {
            o += ph[c*(D + 2) + d]*exp(ph[c*(D + 2) + D] - m);
        }
        dst[hh*D + d] = o/l;
    }
}
