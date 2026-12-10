#include "common.h"

// the LUT rows are scale*z with z in [-5, 4]: read them from the packed 4-bit book
constant bool FC_mach1_lat [[function_constant(FC_MACH1 + 0)]];

#define N_MACH1_TT 8

// Hadamard matrices of order 12 and 20, for transform sizes 12*2^k and 20*2^k
constant char kmach1_h12[144] = {
     1, -1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    -1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,
     1,  1,  1, -1,  1,  1, -1, -1, -1, -1,  1,  1,
     1, -1, -1, -1,  1, -1, -1,  1, -1,  1,  1, -1,
     1,  1,  1,  1,  1, -1,  1,  1, -1, -1, -1, -1,
     1, -1,  1, -1, -1, -1,  1, -1, -1,  1, -1,  1,
     1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,
     1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,
     1,  1, -1, -1, -1, -1,  1,  1,  1, -1,  1,  1,
     1, -1, -1,  1, -1,  1,  1, -1, -1, -1,  1, -1,
     1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1, -1,
     1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1, -1
};

constant char kmach1_h20[400] = {
     1, -1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    -1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,
     1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1,
     1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1,
     1,  1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
     1, -1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1, -1,  1,
     1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1,  1,  1,
     1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,
     1,  1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1,
     1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1,  1, -1,  1,
     1,  1, -1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,
     1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1,  1,
     1,  1, -1, -1, -1, -1,  1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,
     1, -1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,
     1,  1,  1,  1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,  1,
     1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1,  1, -1,
     1,  1, -1, -1,  1,  1, -1, -1, -1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,
     1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1,
     1,  1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1,  1,  1,  1,  1,  1,  1,  1, -1,
     1, -1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1, -1
};

// in-place orthonormal Hadamard transform of d values in threadgroup memory
static void mach1_da_fwht_tg(threadgroup float * sh, const int d, const ushort tid, const ushort wg) {
    int radix = 1;
    if ((d & (d - 1)) != 0) {
        const int m12 = d/12;
        radix = (d % 12 == 0 && (m12 & (m12 - 1)) == 0) ? 12 : 20;
    }
    const int M = d/radix;
    for (int span = 1; span < M; span <<= 1) {
        for (int b = tid; b < d/2; b += wg) {
            const int base = (b/span)*(span << 1) + (b % span);
            const float a0 = sh[base];
            const float a1 = sh[base + span];
            sh[base]        = a0 + a1;
            sh[base + span] = a0 - a1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float scm = sqrt((float) M);
    for (int i = tid; i < d; i += wg) {
        sh[i] = sh[i]/scm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (radix > 1) {
        const float rs = sqrt((float) radix);
        for (int b = tid; b < M; b += wg) {
            float t[20];
            for (int a = 0; a < radix; ++a) {
                float acc = 0.0f;
                for (int c = 0; c < radix; ++c) {
                    const float hv = radix == 12 ? (float) kmach1_h12[a*12 + c]
                                                 : (float) kmach1_h20[a*20 + c];
                    acc += hv*sh[c*M + b];
                }
                t[a] = acc/rs;
            }
            for (int a = 0; a < radix; ++a) {
                sh[a*M + b] = t[a];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// pack each 8-value LUT row into 8 4-bit codes (z + 5)
kernel void kernel_mach1_da_pack(
        constant ggml_metal_kargs_mach1_da_pack & args,
        device const float * tlut,
        device       uint  * pbook,
        uint gid[[thread_position_in_grid]]) {
    if ((int) gid >= args.rows) {
        return;
    }
    uint w = 0;
    for (int c = 0; c < 8; ++c) {
        const int z = (int) rint(tlut[gid*8 + c]/args.scale);
        w |= (uint)(z + 5) << (4*c);
    }
    pbook[gid] = w;
}

// u = H(su*x) for each token and expert block
kernel void kernel_mach1_da_ustage(
        constant ggml_metal_kargs_mach1_da_ustage & args,
        device const float * x,
        device const half  * su,
        device       float * scr_u,
        threadgroup float  * sh [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int ex = tgpig.x;
    const int t  = tgpig.y;
    const int e  = args.e0 + ex;
    const ushort tid = tpitg.x;
    const ushort wg  = ntg.x;

    device const float * xc = x + (int64_t) t*args.n + (args.split == 1 ? (int64_t) e*args.nb : 0);
    for (int i = tid; i < args.nb; i += wg) {
        sh[i] = (float) su[(int64_t) e*args.nb + i] * xc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mach1_da_fwht_tg(sh, args.nb, tid, wg);
    device float * u = scr_u + ((int64_t) ex*args.nt + t)*args.nb;
    for (int i = tid; i < args.nb; i += wg) {
        u[i] = sh[i];
    }
}

// decode the 16x16 weight tiles of one row block from the trellis and compute p = W*u for up to 8 tokens
kernel void kernel_mach1_da_walk(
        constant ggml_metal_kargs_mach1_da_walk & args,
        device const ushort * trellis,
        device const half   * gm,
        device const float  * tlut,
        device const uint   * pbook,
        device const float  * scr_u,
        device       float  * scr_p,
        threadgroup float   * tg_u [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8][16];

    const int rb  = tgpig.x;
    const int tt0 = tgpig.y*N_MACH1_TT;
    const int ex  = tgpig.z;
    const int e   = args.e0 + ex;
    const int ntt = min((int) N_MACH1_TT, args.nt - tt0);

    const int Mb    = args.Mb;
    const int Nb    = args.Nb;
    const int words = args.words;
    const int lane  = tiisg;
    const int step  = words/2;
    const int b     = step*lane;
    const int wi0   = b >> 4;
    const int o     = b & 15;
    const int ri    = lane >> 1;
    const int ci    = (8*lane) & 15;

    device const ushort * tr = trellis + (int64_t) e*Mb*Nb*words;

    const int depth = (Nb + 7)/8;
    const int cb0   = sgitg*depth;
    const int cbe   = min(cb0 + depth, Nb);

    if (args.stage != 0) {
        device const float * u = scr_u + ((int64_t)(ex*args.nt + tt0))*args.nb;
        for (int i = sgitg*32 + tiisg; i < args.nb; i += 256) {
            tg_u[i] = u[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float acc[N_MACH1_TT] = {0.0f};

    for (int cbb = cb0; cbb < cbe; cbb += 4) {
        const int nq = min(4, cbe - cbb);
        float gsc[4];
        uint  ngq[4];
        uint  pk [4];
        uint  rww[4];
        for (int q = 0; q < 4; ++q) {
            const int cb = cbb + (q < nq ? q : 0);
            const int s  = rb + cb;
            const int wv = s <= Nb - 1 ? Mb + Nb - 1 - s : Mb + Nb - 2 - s;
            gsc[q] = (float) gm[(int64_t) e*args.gl + wv];
            device const ushort * tw = tr + ((int64_t) rb*Nb + cb)*words;
            const uint w2  = ((uint) tw[wi0] << 16) | (uint) tw[wi0 + 1 < words ? wi0 + 1 : 0];
            const uint rg  = (w2 >> (16 - o)) & 0xFFFFu;
            const uint p   = rg*(rg + 1);
            const uint row = (args.mode != 0 ? p >> 1 : p) & 0x7FFFu;
            ngq[q] = (p >> (args.mode != 0 ? 16 : 15)) & 1u;
            if (FC_mach1_lat) {
                pk[q] = pbook[row];
            } else {
                rww[q] = row;
            }
        }
        for (int q = 0; q < nq; ++q) {
            float ws[8];
            if (FC_mach1_lat) {
                const uint v = pk[q];
                for (int c = 0; c < 8; ++c) {
                    ws[c] = args.scale*(float)((int)((v >> (4*c)) & 15u) - 5);
                }
            } else {
                for (int c = 0; c < 8; ++c) {
                    ws[c] = tlut[rww[q]*8 + c];
                }
            }
            if (ngq[q] != 0) {
                ws[0] = -ws[0];
            }
            const float gs = gsc[q];
            for (int c = 0; c < 8; ++c) {
                ws[c] = (float)(half)(ws[c]*gs);
            }

            const int uo = (cbb + q)*16 + ci;
            if (args.stage != 0) {
                threadgroup const float4 * u = (threadgroup const float4 *)(tg_u + uo);
                const float4 u0 = u[0];
                const float4 u1 = u[1];
                acc[0] += ws[0]*u0.x + ws[1]*u0.y + ws[2]*u0.z + ws[3]*u0.w
                        + ws[4]*u1.x + ws[5]*u1.y + ws[6]*u1.z + ws[7]*u1.w;
            } else {
                for (int t = 0; t < ntt; ++t) {
                    device const float4 * u = (device const float4 *)(scr_u + ((int64_t)(ex*args.nt + tt0 + t))*args.nb + uo);
                    const float4 u0 = u[0];
                    const float4 u1 = u[1];
                    acc[t] += ws[0]*u0.x + ws[1]*u0.y + ws[2]*u0.z + ws[3]*u0.w
                            + ws[4]*u1.x + ws[5]*u1.y + ws[6]*u1.z + ws[7]*u1.w;
                }
            }
        }
    }

    for (int t = 0; t < ntt; ++t) {
        const float sred = acc[t] + simd_shuffle_xor(acc[t], 1);
        if ((lane & 1) == 0) {
            red[sgitg][ri] = sred;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && lane < 16) {
            float s2 = 0.0f;
            for (int w = 0; w < 8; ++w) {
                s2 += red[w][lane];
            }
            scr_p[(((int64_t)(ex*args.nt + tt0 + t))*Mb + rb)*16 + lane] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// one token, 4 row blocks per threadgroup
kernel void kernel_mach1_da_walk_mr(
        constant ggml_metal_kargs_mach1_da_walk & args,
        device const ushort * trellis,
        device const half   * gm,
        device const float  * tlut,
        device const uint   * pbook,
        device const float  * scr_u,
        device       float  * scr_p,
        threadgroup float   * tg_u [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8][16];

    const int rb0 = tgpig.x*4;
    const int ex  = tgpig.z;
    const int e   = args.e0 + ex;

    const int Mb    = args.Mb;
    const int Nb    = args.Nb;
    const int words = args.words;
    const int lane  = tiisg;
    const int step  = words/2;
    const int b     = step*lane;
    const int wi0   = b >> 4;
    const int o     = b & 15;
    const int ri    = lane >> 1;
    const int ci    = (8*lane) & 15;

    device const ushort * tr = trellis + (int64_t) e*Mb*Nb*words;

    const int depth = (Nb + 7)/8;
    const int cb0   = sgitg*depth;
    const int cbe   = min(cb0 + depth, Nb);

    {
        device const float * u = scr_u + (int64_t) ex*args.nt*args.nb;
        for (int i = sgitg*32 + tiisg; i < args.nb; i += 256) {
            tg_u[i] = u[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float acc[4] = {0.0f};

    for (int cb = cb0; cb < cbe; ++cb) {
        float4 u0, u1;
        {
            threadgroup const float4 * u = (threadgroup const float4 *)(tg_u + cb*16 + ci);
            u0 = u[0];
            u1 = u[1];
        }
        for (int r = 0; r < 4; ++r) {
            const int rb = rb0 + r;
            device const ushort * tw = tr + ((int64_t) rb*Nb + cb)*words;
            const int s  = rb + cb;
            const int wv = s <= Nb - 1 ? Mb + Nb - 1 - s : Mb + Nb - 2 - s;
            const float gs = (float) gm[(int64_t) e*args.gl + wv];
            const uint w2  = ((uint) tw[wi0] << 16) | (uint) tw[wi0 + 1 < words ? wi0 + 1 : 0];
            const uint rg  = (w2 >> (16 - o)) & 0xFFFFu;
            const uint p   = rg*(rg + 1);
            const uint row = (args.mode != 0 ? p >> 1 : p) & 0x7FFFu;
            const uint ng  = (p >> (args.mode != 0 ? 16 : 15)) & 1u;
            float ws[8];
            if (FC_mach1_lat) {
                const uint v = pbook[row];
                for (int c = 0; c < 8; ++c) {
                    ws[c] = args.scale*(float)((int)((v >> (4*c)) & 15u) - 5);
                }
            } else {
                for (int c = 0; c < 8; ++c) {
                    ws[c] = tlut[row*8 + c];
                }
            }
            if (ng != 0) {
                ws[0] = -ws[0];
            }
            for (int c = 0; c < 8; ++c) {
                ws[c] = (float)(half)(ws[c]*gs);
            }
            acc[r] += ws[0]*u0.x + ws[1]*u0.y + ws[2]*u0.z + ws[3]*u0.w
                    + ws[4]*u1.x + ws[5]*u1.y + ws[6]*u1.z + ws[7]*u1.w;
        }
    }

    for (int r = 0; r < 4; ++r) {
        const float sred = acc[r] + simd_shuffle_xor(acc[r], 1);
        if ((lane & 1) == 0) {
            red[sgitg][ri] = sred;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && lane < 16) {
            float s2 = 0.0f;
            for (int w = 0; w < 8; ++w) {
                s2 += red[w][lane];
            }
            scr_p[((int64_t) ex*args.nt*Mb + (int64_t)(rb0 + r))*16 + lane] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// y = sv*H(p); omode 0: store, 1: add to dst, 2: store per expert block
kernel void kernel_mach1_da_redout(
        constant ggml_metal_kargs_mach1_da_redout & args,
        device const float * scr_p,
        device const half  * sv,
        device       float * dst,
        threadgroup float  * sh [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int ex = tgpig.x;
    const int t  = tgpig.y;
    const int e  = args.e0 + ex;
    const ushort tid = tpitg.x;
    const ushort wg  = ntg.x;

    device const float * v = scr_p + ((int64_t) ex*args.nt + t)*args.mb;
    for (int i = tid; i < args.mb; i += wg) {
        sh[i] = v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mach1_da_fwht_tg(sh, args.mb, tid, wg);
    if (args.omode == 2) {
        device float * y = dst + ((int64_t) t*args.E + e)*args.mb;
        for (int i = tid; i < args.mb; i += wg) {
            y[i] = sh[i]*(float) sv[(int64_t) e*args.mb + i];
        }
    } else {
        device float * y = dst + (int64_t) t*args.m + (args.split == 2 ? (int64_t) e*args.mb : 0);
        for (int i = tid; i < args.mb; i += wg) {
            const float val = sh[i]*(float) sv[(int64_t) e*args.mb + i];
            y[i] = args.omode == 1 ? y[i] + val : val;
        }
    }
}

kernel void kernel_mach1_da_outsum(
        constant ggml_metal_kargs_mach1_da_outsum & args,
        device const float * scr_y,
        device       float * dst,
        uint gid[[thread_position_in_grid]]) {
    if ((int) gid >= args.total) {
        return;
    }
    const int t = gid/args.mb;
    const int i = gid % args.mb;
    float s = 0.0f;
    for (int e = 0; e < args.E; ++e) {
        s += scr_y[((int64_t) t*args.E + e)*args.mb + i];
    }
    dst[gid] = s;
}

// one butterfly stage in device memory, for transforms larger than threadgroup memory
kernel void kernel_mach1_da_bfly(
        constant ggml_metal_kargs_mach1_da_bfly & args,
        device float * scr_p,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int p = tgpig.x*256 + tpitg.x;
    if (p >= args.d/2) {
        return;
    }
    const int span = args.span;
    const int base = (p/span)*(span << 1) + (p % span);
    device float * v = scr_p + (int64_t) tgpig.y*args.d;
    const float a0 = v[base];
    const float a1 = v[base + span];
    v[base]        = a0 + a1;
    v[base + span] = a0 - a1;
}

// last stage of the device memory transform: normalize, radix mix, scale by sv
kernel void kernel_mach1_da_rradix(
        constant ggml_metal_kargs_mach1_da_rradix & args,
        device const float * scr_p,
        device const half  * sv,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int b = tgpig.x*256 + tpitg.x;
    if (b >= args.M) {
        return;
    }
    const int vidx = tgpig.y;
    const int ex   = vidx/args.nt;
    const int t    = vidx % args.nt;
    const int e    = args.e0 + ex;
    const int radix = args.d/args.M;
    const float scm = sqrt((float) args.M);

    device const float * v = scr_p + (int64_t) vidx*args.d;
    device       float * y = dst + (int64_t) t*args.m + (args.split == 2 ? (int64_t) e*args.d : 0);

    if (radix == 1) {
        y[b] = (v[b]/scm)*(float) sv[(int64_t) e*args.d + b];
        return;
    }
    float vals[20];
    for (int c = 0; c < radix; ++c) {
        vals[c] = v[c*args.M + b]/scm;
    }
    const float rs = sqrt((float) radix);
    for (int a = 0; a < radix; ++a) {
        float acc = 0.0f;
        for (int c = 0; c < radix; ++c) {
            const float hv = radix == 12 ? (float) kmach1_h12[a*radix + c]
                                         : (float) kmach1_h20[a*radix + c];
            acc += hv*vals[c];
        }
        const int i = a*args.M + b;
        y[i] = (acc/rs)*(float) sv[(int64_t) e*args.d + i];
    }
}

// exception rows: dense BF16 rows that replace rows of the trellis output
kernel void kernel_mach1_da_exc(
        constant ggml_metal_kargs_mach1_da_exc & args,
        device const int    * eid,
        device const ushort * erows,
        device const float  * x,
        device       float  * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int wid = (tgpig.x*256 + tpitg.x)/32;
    if (wid >= args.n_exc*args.nt) {
        return;
    }
    const int j   = wid % args.n_exc;
    const int tok = wid / args.n_exc;
    device const ushort * er = erows + (int64_t) j*args.n;
    device const float  * xc = x + (int64_t) tok*args.n;
    float acc = 0.0f;
    for (int i = tiisg; i < args.n; i += 32) {
        acc += as_type<float>((uint) er[i] << 16)*xc[i];
    }
    for (ushort sh = 16; sh > 0; sh >>= 1) {
        acc += simd_shuffle_xor(acc, sh);
    }
    if (tiisg == 0) {
        dst[(int64_t) tok*args.m + (eid[j] - args.exc_base)] = acc;
    }
}

kernel void kernel_mach1_da_embed_mask(
        constant ggml_metal_kargs_mach1_da_embed_mask & args,
        device const int   * ids,
        device       float * mask,
        uint gid[[thread_position_in_grid]]) {
    if ((int) gid >= args.E) {
        return;
    }
    float used = 0.0f;
    for (int t = 0; t < args.nt; ++t) {
        if (ids[t]/args.mb == (int) gid) {
            used = 1.0f;
            break;
        }
    }
    mask[gid] = used;
}

// decode one expert block of an embedding to a dense F32 matrix
kernel void kernel_mach1_da_dec(
        constant ggml_metal_kargs_mach1_da_dec & args,
        device const ushort * trellis,
        device const half   * gm,
        device const float  * tlut,
        device const uint   * pbook,
        device const float  * mask,
        device       float  * wbuf,
        uint gid[[thread_position_in_grid]]) {
    if ((int) gid >= args.total) {
        return;
    }
    if (mask[args.e] == 0.0f) {
        return;
    }
    const int td = gid >> 5;
    const int i  = gid & 31;

    const int Mb = args.Mb;
    const int Nb = args.Nb;
    const int rb = td / Nb;
    const int cb = td % Nb;
    const int s  = rb + cb;
    const int wv = s <= Nb - 1 ? Mb + Nb - 1 - s : Mb + Nb - 2 - s;
    const float gs = (float) gm[(int64_t) args.e*args.gl + wv];

    device const ushort * tw = trellis + (int64_t) args.e*Mb*Nb*args.words + (int64_t) td*args.words;
    const int step = args.words/2;
    const int b    = step*i;
    const int wi   = b >> 4;
    const int o    = b & 15;
    const uint w2  = ((uint) tw[wi] << 16) | (uint) tw[wi + 1 < args.words ? wi + 1 : 0];
    const uint rg  = (w2 >> (16 - o)) & 0xFFFFu;
    const uint p   = rg*(rg + 1);
    const uint row = (args.mode != 0 ? p >> 1 : p) & 0x7FFFu;
    const uint ng  = (p >> (args.mode != 0 ? 16 : 15)) & 1u;

    float ws[8];
    if (FC_mach1_lat) {
        const uint v = pbook[row];
        for (int c = 0; c < 8; ++c) {
            ws[c] = args.scale*(float)((int)((v >> (4*c)) & 15u) - 5);
        }
    } else {
        for (int c = 0; c < 8; ++c) {
            ws[c] = tlut[row*8 + c];
        }
    }
    if (ng != 0) {
        ws[0] = -ws[0];
    }
    const int ri = (8*i) >> 4;
    const int ci = (8*i) & 15;
    const int nbd = Nb*16;
    device float * w = wbuf + (int64_t)(rb*16 + ri)*nbd + cb*16 + ci;
    for (int c = 0; c < 8; ++c) {
        w[c] = (float)(half)(ws[c]*gs);
    }
}

// transform each row (or column) of the decoded matrix in place and apply the scale vector
kernel void kernel_mach1_da_fwht_sc(
        constant ggml_metal_kargs_mach1_da_fwht_sc & args,
        device const half  * scale,
        device const float * mask,
        device       float * wbuf,
        threadgroup float  * sh [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (mask[0] == 0.0f) {
        return;
    }
    const ushort tid = tpitg.x;
    const ushort wg  = ntg.x;
    device float * v = wbuf + (int64_t) tgpig.x*args.gstride;
    for (int i = tid; i < args.d; i += wg) {
        sh[i] = v[(int64_t) i*args.vstride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mach1_da_fwht_tg(sh, args.d, tid, wg);
    for (int i = tid; i < args.d; i += wg) {
        v[(int64_t) i*args.vstride] = sh[i]*(float) scale[i];
    }
}

kernel void kernel_mach1_da_embed_copy(
        constant ggml_metal_kargs_mach1_da_embed_copy & args,
        device const float * wbuf,
        device const int   * ids,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int j = tgpig.x*256 + tpitg.x;
    if (j >= args.nb) {
        return;
    }
    const int t = tgpig.y;
    const int r = ids[t];
    if (r/args.mb != args.e) {
        return;
    }
    dst[(int64_t) t*args.nb + j] = wbuf[(int64_t)(r - args.e*args.mb)*args.nb + j];
}

// matmul with n-bit weights, min/max per group
kernel void kernel_mach1_int_mm(
        constant ggml_metal_kargs_mach1_int_mm & args,
        device const uchar * qp,
        device const half  * mn,
        device const half  * mx,
        device const float * x,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int r = tgpig.x*128 + tpitg.x;
    if (r >= args.m) {
        return;
    }
    const int jt0 = tgpig.y*8;
    const int njt = min(8, args.ntok - jt0);

    const int   bits      = args.bits;
    const int64_t row_bytes = (int64_t) args.n*bits/8;
    const uint  cmask     = (1u << bits) - 1u;
    const float denom     = (float)((1u << bits) - 1u);

    float accs[8] = {0.0f};

    device const uchar * pb = qp + (int64_t) r*row_bytes;
    for (int j = 0; j < args.n; ++j) {
        const int bp  = j*bits;
        const int by  = bp >> 3;
        const int off = bp & 7;
        uint qv;
        if (off + bits > 8) {
            qv = ((((uint) pb[by] << 8) | (uint) pb[by + 1]) >> (16 - off - bits)) & cmask;
        } else {
            qv = ((uint) pb[by] >> (8 - off - bits)) & cmask;
        }
        const int   g   = j/args.grp;
        const float mnf = (float) mn[(int64_t) r*args.ngr + g];
        const float d   = (float) mx[(int64_t) r*args.ngr + g] - mnf;
        const float s   = max(d, 1e-8f)/denom;
        const float pr  = (float) qv*s;
        const float w   = mnf + pr;
        for (int jt = 0; jt < 8; ++jt) {
            if (jt < njt) {
                accs[jt] += w*x[(int64_t)(jt0 + jt)*args.n + j];
            }
        }
    }
    for (int jt = 0; jt < njt; ++jt) {
        dst[(int64_t)(jt0 + jt)*args.m + r] = accs[jt];
    }
}

#define N_MACH1_D4_TT 8

// u = H(su*x) for each (token, slot) pair
kernel void kernel_mach1_d4_ustage(
        constant ggml_metal_kargs_mach1_d4_stage & args,
        device const float * x,
        device const half  * su,
        device const int   * ids,
        device       float * scr_u,
        threadgroup float  * sh [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int p = tgpig.x;
    const int s = p % args.n_used;
    const int t = p / args.n_used;
    const int e = ids[s*args.ids_nb0 + t*args.ids_nb1];
    const ushort tid = tpitg.x;
    const ushort wg  = ntg.x;
    const int d = args.d;

    device const float * xc = x + (int64_t)(args.xne1 == 1 ? t : p)*d;
    device const half  * se = su + (int64_t) e*d;
    for (int i = tid; i < d; i += wg) {
        sh[i] = (float) se[i]*xc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mach1_da_fwht_tg(sh, d, tid, wg);
    device float * u = scr_u + (int64_t) p*d;
    for (int i = tid; i < d; i += wg) {
        u[i] = sh[i];
    }
}

// sort the (token, slot) pairs by expert: map = [E + 1 offsets, pair ids]
kernel void kernel_mach1_d4_map(
        constant ggml_metal_kargs_mach1_d4_map & args,
        device const int * ids,
        device       int * map,
        threadgroup  int * shm [[threadgroup(0)]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort wg [[threads_per_threadgroup]]) {
    const int E = args.n_expert;
    const int P = args.n_pairs;
    threadgroup int * cnt = shm;
    threadgroup int * chk = shm + E;

    for (int e = tid; e < E; e += wg) {
        cnt[e] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c0 = 0; c0 < P; c0 += wg) {
        const int p = c0 + tid;
        chk[tid] = p < P ? ids[(p % args.n_used)*args.ids_nb0 + (p / args.n_used)*args.ids_nb1] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int nc = min((int) wg, P - c0);
        for (int e = tid; e < E; e += wg) {
            int c = 0;
            for (int k = 0; k < nc; ++k) {
                c += chk[k] == e ? 1 : 0;
            }
            cnt[e] += c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < E; ++e) {
            const int c = cnt[e];
            map[e] = acc;
            cnt[e] = acc;
            acc += c;
        }
        map[E] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c0 = 0; c0 < P; c0 += wg) {
        const int p = c0 + tid;
        chk[tid] = p < P ? ids[(p % args.n_used)*args.ids_nb0 + (p / args.n_used)*args.ids_nb1] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int nc = min((int) wg, P - c0);
        for (int e = tid; e < E; e += wg) {
            int o = cnt[e];
            for (int k = 0; k < nc; ++k) {
                if (chk[k] == e) {
                    map[E + 1 + o++] = c0 + k;
                }
            }
            cnt[e] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4 weights from one 16-bit state: hash into the 16-entry level table lv, or read table zr when mult == 0
static inline void mach1_d4_levels(uint s, uint mult, ulong lv, device const ushort * zr, thread float * w) {
    if (mult != 0) {
        const uint h = (s*mult) >> 16;
        for (int c = 0; c < 4; ++c) {
            const uint k = (h >> (4*c)) & 15u;
            const int  z = ((int)((uint)(lv >> (4*k)) << 28)) >> 28;
            w[c] = (float) z;
        }
    } else {
        const uint v = zr[s];
        for (int c = 0; c < 4; ++c) {
            w[c] = (float)((int)((v >> (4*c)) & 15u) - 8);
        }
    }
}

// one row block for one expert (grouped) or for one pair
kernel void kernel_mach1_d4_walk(
        constant ggml_metal_kargs_mach1_d4_walk & args,
        device const ushort * trellis,
        device const int    * offs,
        device const float  * gw,
        device const ushort * zt,
        device const float  * units,
        device const int    * ids,
        device const int    * map,
        device const float  * scr_u,
        device       float  * scr_p,
        threadgroup float   * tg_u [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8][16];

    const int rb = tgpig.x;
    const int Mb = args.Mb;
    const int Nb = args.Nb;
    const int n  = args.n;
    const int m  = Mb*16;

    int e, np, pl0;
    if (args.grouped != 0) {
        e   = tgpig.y;
        pl0 = map[e];
        np  = map[e + 1] - pl0;
        if (np == 0) {
            return;
        }
    } else {
        const int p = tgpig.y;
        e   = ids[(p % args.n_used)*args.ids_nb0 + (p / args.n_used)*args.ids_nb1];
        pl0 = p;
        np  = 1;
    }

    const int  K4    = offs[2*e + 1];
    const int  words = 4*K4;
    const int  r     = K4 - 4;
    const float un   = units[r];
    const uint mult  = (uint) args.hash[3*r];
    const ulong lv   = (ulong)(uint) args.hash[3*r + 1] | ((ulong)(uint) args.hash[3*r + 2] << 32);
    device const ushort * zr  = zt + (int64_t) r*65536;
    device const ushort * tr  = trellis + (int64_t) offs[2*e] + (int64_t) rb*Nb*words;
    device const float  * gwe = gw + (int64_t) e*(Mb + Nb);

    const int lane = tiisg;
    const int b0   = 2*lane*K4;
    const int wi   = b0 >> 4;
    const int o    = b0 & 15;
    const int wi1  = wi + 1 < words ? wi + 1 : wi + 1 - words;
    const int wi2  = wi + 2 < words ? wi + 2 : wi + 2 - words;
    const int ri   = lane >> 1;
    const int ci   = (8*lane) & 15;

    const int depth = (Nb + 7)/8;
    const int cb0   = sgitg*depth;
    const int cbe   = min(cb0 + depth, Nb);

    if (args.stage != 0) {
        device const float * u = scr_u + (int64_t) pl0*n;
        for (int i = sgitg*32 + tiisg; i < n; i += 256) {
            tg_u[i] = u[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int k0 = 0; k0 < np; k0 += N_MACH1_D4_TT) {
        const int ntt = min((int) N_MACH1_D4_TT, np - k0);
        int pk[N_MACH1_D4_TT];
        for (int k = 0; k < N_MACH1_D4_TT; ++k) {
            pk[k] = args.grouped != 0 ? (k < ntt ? map[args.n_expert + 1 + pl0 + k0 + k] : 0) : pl0;
        }
        float acc[N_MACH1_D4_TT] = {0.0f};

        for (int cb = cb0; cb < cbe; ++cb) {
            device const ushort * tw = tr + (int64_t) cb*words;
            const ulong w48 = ((ulong) tw[wi] << 32) | ((ulong) tw[wi1] << 16) | (ulong) tw[wi2];
            const uint s0 = (uint)(w48 >> (32 - o)) & 0xFFFFu;
            const uint s1 = (uint)(w48 >> (32 - o - K4)) & 0xFFFFu;
            float ws[8];
            mach1_d4_levels(s0, mult, lv, zr, ws);
            mach1_d4_levels(s1, mult, lv, zr, ws + 4);

            const int a  = rb;
            const int wv = a + cb <= Nb - 1 ? Mb + Nb - 1 - (a + cb) : Mb + Nb - 2 - (a + cb);
            const float sc = un*gwe[wv];
            const int uo = cb*16 + ci;

            if (args.stage != 0) {
                threadgroup const float4 * u = (threadgroup const float4 *)(tg_u + uo);
                const float4 u0 = u[0];
                const float4 u1 = u[1];
                acc[0] += sc*(ws[0]*u0.x + ws[1]*u0.y + ws[2]*u0.z + ws[3]*u0.w
                            + ws[4]*u1.x + ws[5]*u1.y + ws[6]*u1.z + ws[7]*u1.w);
            } else {
                for (int k = 0; k < ntt; ++k) {
                    device const float4 * u = (device const float4 *)(scr_u + (int64_t) pk[k]*n + uo);
                    const float4 u0 = u[0];
                    const float4 u1 = u[1];
                    acc[k] += sc*(ws[0]*u0.x + ws[1]*u0.y + ws[2]*u0.z + ws[3]*u0.w
                                + ws[4]*u1.x + ws[5]*u1.y + ws[6]*u1.z + ws[7]*u1.w);
                }
            }
        }

        for (int k = 0; k < ntt; ++k) {
            const float sred = acc[k] + simd_shuffle_xor(acc[k], 1);
            if ((lane & 1) == 0) {
                red[sgitg][ri] = sred;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == 0 && lane < 16) {
                float s2 = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    s2 += red[w][lane];
                }
                scr_p[(int64_t) pk[k]*m + rb*16 + lane] = s2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void kernel_mach1_d4_redout(
        constant ggml_metal_kargs_mach1_d4_stage & args,
        device const float * scr_p,
        device const half  * sv,
        device const int   * ids,
        device       float * dst,
        threadgroup float  * sh [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int p = tgpig.x;
    const int s = p % args.n_used;
    const int t = p / args.n_used;
    const int e = ids[s*args.ids_nb0 + t*args.ids_nb1];
    const ushort tid = tpitg.x;
    const ushort wg  = ntg.x;
    const int d = args.d;

    device const float * v = scr_p + (int64_t) p*d;
    for (int i = tid; i < d; i += wg) {
        sh[i] = v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mach1_da_fwht_tg(sh, d, tid, wg);
    device const half * se = sv + (int64_t) e*d;
    device float * y = dst + (int64_t) p*d;
    for (int i = tid; i < d; i += wg) {
        y[i] = sh[i]*(float) se[i];
    }
}

// sign bit masks of the order 12 and 20 radix matrices
constant uint kmach1_q12[12] = {
    4094, 1140, 2280, 466, 932, 1864, 3728, 3362, 2630, 1166, 2332, 570
};
constant uint kmach1_q20[20] = {
    1048574, 398820, 797640, 546706, 44838, 89676, 179352, 358704, 717408, 386242,
    772484, 496394, 992788, 937002, 825430, 602286, 155998, 311996, 623992, 199410
};

static void mach1_rt_qmix(thread const float * col, thread float * out, const int r,
                          const bool tr, const float sc) {
    constant uint * H = r == 12 ? kmach1_q12 : kmach1_q20;
    for (int a = 0; a < r; ++a) {
        float acc = 0.0f;
        for (int c = 0; c < r; ++c) {
            const uint neg = tr ? (H[c] >> a) & 1u : (H[a] >> c) & 1u;
            acc = neg != 0u ? acc - col[c] : acc + col[c];
        }
        out[a] = acc/sc;
    }
}

static int mach1_rt_radix(const int d) {
    if ((d & (d - 1)) == 0) {
        return 1;
    }
    const int m12 = d/12;
    return (d % 12 == 0 && (m12 & (m12 - 1)) == 0) ? 12 : 20;
}

// in-place Hadamard transform with the bit mask radix stage, tr selects the transpose
static void mach1_rt_had_tg(threadgroup float * sh, const int d, const ushort tid, const ushort wg,
                            const bool tr) {
    const int r = mach1_rt_radix(d);
    if (r == 1) {
        mach1_da_fwht_tg(sh, d, tid, wg);
        return;
    }
    const int M = d/r;
    for (int span = 1; span < M; span <<= 1) {
        for (int b = tid; b < d/2; b += wg) {
            const int base = (b/span)*(span << 1) + (b % span);
            const float a0 = sh[base];
            const float a1 = sh[base + span];
            sh[base]        = a0 + a1;
            sh[base + span] = a0 - a1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sc = sqrt((float) d);
    for (int b = tid; b < M; b += wg) {
        float col[20];
        float out[20];
        for (int c = 0; c < r; ++c) {
            col[c] = sh[c*M + b];
        }
        mach1_rt_qmix(col, out, r, tr, sc);
        for (int a = 0; a < r; ++a) {
            sh[a*M + b] = out[a];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// last radix stage of the device memory transform
kernel void kernel_mach1_rt_qfin(
        constant ggml_metal_kargs_mach1_rt_qfin & args,
        device       float * v,
        device const float * sv,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int b = tgpig.x*256 + tpitg.x;
    const int M = args.M;
    if (b >= M) {
        return;
    }
    const int r = args.d/M;
    const int64_t o = (int64_t) tgpig.y*args.d;
    float col[20];
    float out[20];
    for (int c = 0; c < r; ++c) {
        col[c] = v[o + c*M + b];
    }
    mach1_rt_qmix(col, out, r, args.tr != 0, sqrt((float) args.d));
    for (int a = 0; a < r; ++a) {
        const int i = a*M + b;
        if (args.omode != 0) {
            dst[o + i] = out[a]*sv[i];
        } else {
            v[o + i] = out[a];
        }
    }
}

// u = H^T(su*x), or only su*x when the transform runs in device memory (omode 1)
kernel void kernel_mach1_rt_ustage(
        constant ggml_metal_kargs_mach1_rt_stage & args,
        device const float * x,
        device const float * su,
        device       float * scr_u,
        threadgroup float  * sh [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int t = tgpig.x;
    const ushort tid = tpitg.x;
    const ushort wg  = ntg.x;
    const int d = args.d;
    device const float * xr = x + (int64_t) t*d;
    device       float * u  = scr_u + (int64_t) t*d;
    if (args.omode != 0) {
        for (int i = tid; i < d; i += wg) {
            u[i] = su[i]*xr[i];
        }
        return;
    }
    for (int i = tid; i < d; i += wg) {
        sh[i] = su[i]*xr[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mach1_rt_had_tg(sh, d, tid, wg, true);
    for (int i = tid; i < d; i += wg) {
        u[i] = sh[i];
    }
}

kernel void kernel_mach1_rt_fin(
        constant ggml_metal_kargs_mach1_rt_stage & args,
        device       float * v,
        device const float * sv,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int i = tgpig.x*256 + tpitg.x;
    if (i >= args.d) {
        return;
    }
    const int64_t o = (int64_t) tgpig.y*args.d + i;
    const float val = v[o]/sqrt((float) args.d);
    if (args.omode != 0) {
        dst[o] = val*sv[i];
    } else {
        v[o] = val;
    }
}

// 2 weights per 16-bit state from a 512-entry F16 pair LUT, p = W*u for up to 8 tokens
kernel void kernel_mach1_rt_walk(
        constant ggml_metal_kargs_mach1_rt_walk & args,
        device const ushort * trellis,
        device const half   * tlut,
        device const float  * scr_u,
        device       float  * scr_p,
        threadgroup float   * tg_u [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8][16];

    const int rb  = tgpig.x;
    const int tt0 = tgpig.y*N_MACH1_D4_TT;
    const int ntt = min((int) N_MACH1_D4_TT, args.nt - tt0);
    const int Mb  = args.Mb;
    const int Nb  = args.Nb;
    const int n   = args.n;
    const int m   = Mb*16;

    const int lane = tiisg;
    const int wi   = 2*lane;
    const int wi2  = wi + 2 < 64 ? wi + 2 : 0;
    const int ri   = lane >> 1;
    const int ci   = (8*lane) & 15;

    device const ushort * tr = trellis + (int64_t) rb*Nb*64;

    const int depth = (Nb + 7)/8;
    const int cb0   = sgitg*depth;
    const int cbe   = min(cb0 + depth, Nb);

    if (args.stage != 0) {
        device const float * u = scr_u + (int64_t) tt0*n;
        for (int i = sgitg*32 + tiisg; i < n; i += 256) {
            tg_u[i] = u[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float acc[N_MACH1_D4_TT] = {0.0f};

    for (int cb = cb0; cb < cbe; ++cb) {
        device const ushort * tw = tr + (int64_t) cb*64;
        const ulong w48 = ((ulong) tw[wi] << 32) | ((ulong) tw[wi + 1] << 16) | (ulong) tw[wi2];
        float ws[8];
        for (int q = 0; q < 4; ++q) {
            const uint reg = (uint)(w48 >> (32 - 8*q)) & 0xFFFFu;
            const uint p   = reg*(reg + 1);
            const uint row = (p >> 6) & 511u;
            const float v0 = (float) tlut[2*row + 0];
            ws[2*q + 0] = (p & 0x8000u) ? -v0 : v0;
            ws[2*q + 1] = (float) tlut[2*row + 1];
        }
        const int uo = cb*16 + ci;
        if (args.stage != 0) {
            threadgroup const float4 * u = (threadgroup const float4 *)(tg_u + uo);
            const float4 u0 = u[0];
            const float4 u1 = u[1];
            acc[0] += ws[0]*u0.x + ws[1]*u0.y + ws[2]*u0.z + ws[3]*u0.w
                    + ws[4]*u1.x + ws[5]*u1.y + ws[6]*u1.z + ws[7]*u1.w;
        } else {
            for (int k = 0; k < ntt; ++k) {
                device const float4 * u = (device const float4 *)(scr_u + (int64_t)(tt0 + k)*n + uo);
                const float4 u0 = u[0];
                const float4 u1 = u[1];
                acc[k] += ws[0]*u0.x + ws[1]*u0.y + ws[2]*u0.z + ws[3]*u0.w
                        + ws[4]*u1.x + ws[5]*u1.y + ws[6]*u1.z + ws[7]*u1.w;
            }
        }
    }

    for (int k = 0; k < ntt; ++k) {
        const float sred = acc[k] + simd_shuffle_xor(acc[k], 1);
        if ((lane & 1) == 0) {
            red[sgitg][ri] = sred;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && lane < 16) {
            float s2 = 0.0f;
            for (int w = 0; w < 8; ++w) {
                s2 += red[w][lane];
            }
            scr_p[(int64_t)(tt0 + k)*m + rb*16 + lane] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_mach1_rt_redout(
        constant ggml_metal_kargs_mach1_rt_stage & args,
        device const float * scr_p,
        device const float * sv,
        device       float * dst,
        threadgroup float  * sh [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int t = tgpig.x;
    const ushort tid = tpitg.x;
    const ushort wg  = ntg.x;
    const int d = args.d;
    device const float * v = scr_p + (int64_t) t*d;
    for (int i = tid; i < d; i += wg) {
        sh[i] = v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mach1_rt_had_tg(sh, d, tid, wg, false);
    device float * y = dst + (int64_t) t*d;
    for (int i = tid; i < d; i += wg) {
        y[i] = sh[i]*sv[i];
    }
}

// 8 5-bit codes per 40-bit block, one F16 scale per 64 weights
kernel void kernel_mach1_head_mm(
        constant ggml_metal_kargs_mach1_head_mm & args,
        device const uchar * qp,
        device const half  * gs,
        device const float * x,
        device       float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int r = tgpig.x*8 + sgitg;
    if (r >= args.m) {
        return;
    }
    const int tt0 = tgpig.y*N_MACH1_D4_TT;
    const int ntt = min((int) N_MACH1_D4_TT, args.nt - tt0);
    const int n   = args.n;
    const int nbk = n/8;

    device const uchar * pb = qp + (int64_t) r*nbk*5;
    device const half  * gr = gs + (int64_t) r*(n/64);

    float acc[N_MACH1_D4_TT] = {0.0f};
    for (int blk = tiisg; blk < nbk; blk += 32) {
        device const uchar * b = pb + blk*5;
        const ulong word = (ulong) b[0] | ((ulong) b[1] << 8) | ((ulong) b[2] << 16) |
                           ((ulong) b[3] << 24) | ((ulong) b[4] << 32);
        const float g = (float) gr[blk >> 3];
        float w[8];
        for (int i = 0; i < 8; ++i) {
            w[i] = (float)((int)((word >> (5*i)) & 31u) - 16)*g;
        }
        for (int k = 0; k < ntt; ++k) {
            device const float4 * xv = (device const float4 *)(x + (int64_t)(tt0 + k)*n + blk*8);
            const float4 x0 = xv[0];
            const float4 x1 = xv[1];
            acc[k] += w[0]*x0.x + w[1]*x0.y + w[2]*x0.z + w[3]*x0.w
                    + w[4]*x1.x + w[5]*x1.y + w[6]*x1.z + w[7]*x1.w;
        }
    }
    for (int k = 0; k < ntt; ++k) {
        const float s = simd_sum(acc[k]);
        if (tiisg == 0) {
            dst[(int64_t)(tt0 + k)*args.m + r] = s;
        }
    }
}

// embedding rows from 4-bit codes and a 16-entry BF16 LUT per 64 values
kernel void kernel_mach1_embed_gather(
        constant ggml_metal_kargs_mach1_embed_gather & args,
        device const uchar  * codes,
        device const ushort * lut,
        device const int    * ids,
        device       float  * dst,
        uint gid[[thread_position_in_grid]]) {
    if ((int64_t) gid >= (int64_t) args.n*args.nt) {
        return;
    }
    const int t = gid / args.n;
    const int j = gid % args.n;
    const int64_t r = ids[t];
    const uint c = codes[r*(args.n/2) + (j >> 1)];
    const uint q = (j & 1) ? (c >> 4) : (c & 15u);
    const uint bits = (uint) lut[(r*(args.n/64) + (j >> 6))*16 + q] << 16;
    dst[gid] = as_type<float>(bits);
}
