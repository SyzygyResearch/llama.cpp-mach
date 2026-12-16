#pragma once

#include "common.cuh"

// fused op chains of the Inkling 2 graph

// Match the target of the scheduled kernels, including when building fat binaries.
// Ampere-class covers the consumer RTX 30 and RTX 40 cards as well as A100.
static inline bool ggml_cuda_inkling_fast_path(const int cc) {
    return (GGML_CUDA_CC_IS_AMPERE_CLASS(cc) || cc == GGML_CUDA_CC_HOPPER || cc == GGML_CUDA_CC_BLACKWELL_SM100) &&
           ggml_cuda_highest_compiled_arch(cc) == cc;
}

// largest conv width and stack depth the fused kernels handle
#define GGML_CUDA_SHORT_CONV_MAX_K   8
#define GGML_CUDA_DEPTH_MIX_MAX_ROWS 16

// the most tokens the fused loop controller handles, larger batches use the matrix multiplications
#define GGML_CUDA_LOOP_CTRL_MAX_TOKENS 8

// the longest relative-position vector the fused bias kernel handles, Inkling 2's n_relative
#define GGML_CUDA_REL_BIAS_MAX_K 16
#define GGML_CUDA_REL_BIAS_SINK_MAX_T 16 // the most tokens the sink logits are folded into the rel bias for

// situ(g, u) = (s1*tanh(s0*g + b0) + b1)*sigmoid(g)*(s3*tanh(s2*u + b2) + b3), with s and b of the four SCALE nodes
void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst);

// causal short conv: x = [past; cur^T], y = conv(x, w) (+ input-dependent taps per head), dst = s*(cur + y) + b (+ res)
// the K - 1 columns of x that end at token Ts - 1 - slot are the conv state of slot, for the last kw slots (kw = 1 without rollback)
// each thread does `run` tokens of a sequence in order, run == Ts lets dst be cur
struct ggml_cuda_short_conv_args {
    const float * past;    // [K - 1, C, S], strides in elements
    int64_t       past_s1;
    int64_t       past_s2;
    const float * cur;     // [C, Ts*S], contiguous
    const float * w;       // [K, C], contiguous
    const float * dyn;     // [K*H, Ts*S] taps or nullptr
    int64_t       dyn_s1;
    int           n_heads;
    const float * res;     // [C, Ts*S], contiguous, or nullptr
    float       * dst;     // [C, Ts*S], contiguous
    float       * state;    // [K - 1, slot, C, S], strides in elements
    int64_t       state_slot_s;
    int64_t       state_ch_s;
    int64_t       state_seq_s;
    int           kw;
    int           run;
    int           C;
    int           K;
    int           Ts;
    int           S;
    float         scale;
    float         bias;
};

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & args);

// depth mix: states = [stack; rms_norm(cur)], p = softmax(scale*(states . query)), dst = p . states, written as [Q, n, T]
// norm_cur false: cur is already normalized
void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst);

// depth mix followed by rms_norm(.)*w (Q == 1): dst = rms_norm(p . states, out_eps)*w, written as [n, T]
void ggml_cuda_op_depth_mix_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, const ggml_tensor * norm_w, float out_eps,
        ggml_tensor * dst);
bool ggml_cuda_depth_mix_norm_supported(const ggml_tensor * stack, const ggml_tensor * cur, const ggml_tensor * query,
        const ggml_tensor * norm_w, const ggml_tensor * dst);

// loop controller: gate = w_down . [rms_norm(cur); rms_norm(msg)], dst = cur - tanh(w_forget . gate)*cur + tanh(w_gain . gate)*msg
void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst);

// 1 to GGML_CUDA_LOOP_CTRL_GROUP_MAX loop controllers (such as the Q, K and V ones of a layer visit) of one token, each optionally followed by rms_norm(dst)*nw
// Down and up products, followed by normalization (in the up kernel or a separate pass).
// cur and msg are read with an element stride, so a strided view needs no copy.
#define GGML_CUDA_LOOP_CTRL_GROUP_MAX 4

struct ggml_cuda_loop_ctrl_unit {
    const float * cur;   // channel i at cur[i*cur_s]
    int64_t       cur_s;
    const float * msg;
    int64_t       msg_s;
    const float * wd;    // [2n, rank], contiguous
    const float * wg;    // [rank, n], contiguous
    const float * wf;    // [rank, n], contiguous
    float         eps;   // of the rms_norm of [cur; msg]
    const float * nw;    // [n] or nullptr: no norm, out = dst
    float         neps;
    float       * out;   // [n], contiguous
};

struct ggml_cuda_loop_ctrl_group {
    ggml_cuda_loop_ctrl_unit u[GGML_CUDA_LOOP_CTRL_GROUP_MAX];
    int  n_units;
    int  n;
    int  rank;
    bool shared_tail;  // an output overlaps an input of the group
};

bool ggml_cuda_loop_ctrl_group_supported(int n, int rank);
void ggml_cuda_op_loop_ctrl_group(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctrl_group & grp);

// relative-position bias: dst[j, c] = w[:, j] . r[:, c] - s[c] for the rows j of w, -s[c] for the zero rows padded after them
void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * s,
        ggml_tensor * dst);

// the same with s the sink logits, s[h + t*n_head] = sw[:, h] . x[:, t] (sw [n_embd, n_head] F32/F16/BF16, x [n_embd, T]), if ggml_cuda_rel_bias_sink_supported
bool ggml_cuda_rel_bias_sink_supported(const ggml_tensor * sw, const ggml_tensor * x, const ggml_tensor * dst);
void ggml_cuda_op_rel_bias_sink(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * sw,
        const ggml_tensor * x, ggml_tensor * dst);
