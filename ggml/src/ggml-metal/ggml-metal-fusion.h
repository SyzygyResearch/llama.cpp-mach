// single source of truth for the fusions supported by the Metal backend
//
// every fusable subgraph is declared exactly once as a ggml_metal_fusion entry in
// the table in ggml-metal-fusion.cpp. both the graph optimizer (ggml_metal_fusion_max)
// and the op encoders (ggml_metal_fusion_next) consult this same table with the same device
// properties. a check that passes in FULL mode also passes in STRUCTURAL mode, so the encoders
// fuse only groups that the optimizer may pack.

#pragma once

#include "ggml-impl.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_metal_device_props;

// the maximum number of nodes that can be fused in a single kernel
// (also the maximum length of a packed fusion group during graph optimization)
#define GGML_METAL_FUSION_MAX 16

typedef enum ggml_metal_fusion_mode {
    // structural checks for the graph optimizer, which runs before the graph tensors are allocated (weights
    // already are); a check may skip conditions that differ between batch sizes, and so accept more than FULL
    GGML_METAL_FUSION_STRUCTURAL = 0,
    // full checks, including buffer placement; used by the op encoders
    GGML_METAL_FUSION_FULL,
} ggml_metal_fusion_mode;

// identifier of each fusion pattern so the op encoders know which kernel to use
typedef enum ggml_metal_fusion_id {
    GGML_METAL_FUSION_NONE = 0,
    GGML_METAL_FUSION_NORM_MUL,     // NORM/RMS_NORM + MUL
    GGML_METAL_FUSION_NORM_MUL_ADD, // NORM/RMS_NORM + MUL + ADD
    GGML_METAL_FUSION_NORM_SCALE,   // NORM/RMS_NORM + SCALE
    GGML_METAL_FUSION_ADD_CHAIN,    // ADD x N (N in [2, 7])
    GGML_METAL_FUSION_SNAKE,        // MUL + SIN + SQR + MUL + ADD
    GGML_METAL_FUSION_GDN_CACHE,    // GATED_DELTA_NET + CPY (write snapshots into the recurrent cache)
    GGML_METAL_FUSION_TOPK_MOE,     // SOFT_MAX + ARGSORT + GET_ROWS + norm/scale (MoE routing)
    GGML_METAL_FUSION_MOE_REDUCE,   // MUL + expert VIEWs + ADD chain (MoE output reduction)
    GGML_METAL_FUSION_SSM_CONV_SILU, // SSM_CONV + UNARY (silu)
    GGML_METAL_FUSION_MUL_MAT_ADD,  // MUL_MAT + ADD (residual added in the few-row MMA store)
    GGML_METAL_FUSION_TRELLIS_EPI,  // TRELLIS_MM + the ops its output rotation does (ggml_metal_trellis_epi)
    GGML_METAL_FUSION_LOOP_CTRL,    // a loop controller of Inkling 2 at one token (ggml_metal_loop_ctrl)
    GGML_METAL_FUSION_DEPTH_MIX,    // a depth mix of Inkling 2 at one token (ggml_metal_depth_mix)
    GGML_METAL_FUSION_REL_ATTN,     // one-token attention with a relative position bias (ggml_metal_rel_attn)
    GGML_METAL_FUSION_REL_BIAS,     // the bias table of a REL_ATTN that computes it itself (ggml_metal_rel_bias_match)
    GGML_METAL_FUSION_GATE_IN,      // SIGMOID + MUL that the dense trellis matmul after them computes itself (ggml_metal_trellis_gate_in)
} ggml_metal_fusion_id;

struct ggml_metal_fusion; // defined in ggml-metal-fusion.cpp

typedef struct ggml_metal_fusion ggml_metal_fusion;

// access the fusion identifier without exposing the full pattern definition
ggml_metal_fusion_id ggml_metal_fusion_get_id(const struct ggml_metal_fusion * fusion);

// apply any alloc-dependencies required by the fused kernels during graph optimize
void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, struct ggml_tensor *, struct ggml_tensor *),
        struct ggml_cgraph * gf);

// ---- shared fusion info ---------------------------------------------------

// shared fusion debugging context, owned by the device; newly created backend contexts for that
// device register with it so the fusion counters are race-free and accumulate across contexts.
struct ggml_metal_fusion_info; // defined in ggml-metal-fusion.cpp

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug);
void ggml_metal_fusion_info_free(struct ggml_metal_fusion_info * finfo);

bool ggml_metal_fusion_info_enabled(const struct ggml_metal_fusion_info * finfo);
bool ggml_metal_fusion_info_stats  (const struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_debug  (const struct ggml_metal_fusion_info * finfo);

int          ggml_metal_fusion_info_n_fusions(const struct ggml_metal_fusion_info * finfo);
const char * ggml_metal_fusion_info_label    (const struct ggml_metal_fusion_info * finfo, int idx);
uint64_t     ggml_metal_fusion_info_count    (const struct ggml_metal_fusion_info * finfo, int idx);

void ggml_metal_fusion_info_count_fusion(struct ggml_metal_fusion_info * finfo, const struct ggml_metal_fusion * fusion);
void ggml_metal_fusion_info_count_id    (struct ggml_metal_fusion_info * finfo, ggml_metal_fusion_id id);
void ggml_metal_fusion_info_set_enabled (struct ggml_metal_fusion_info * finfo, bool enabled);

void ggml_metal_fusion_info_stats_init (      struct ggml_metal_fusion_info * finfo);
void ggml_metal_fusion_info_stats_reset(      struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_stats_get  (const struct ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n);
void ggml_metal_fusion_info_labels_init(      struct ggml_metal_fusion_info * finfo);

// compute phase: longest fusion starting at idx (a position in node_idxs) that matches in `mode` on a device with
// props. returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes consumed.
const ggml_metal_fusion * ggml_metal_fusion_next(
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out);

// the epilogue of a one-token TRELLIS_MM at raw node i: the nodes after it that its output rotation does (dense: the
// attention gate, a short conv with its state store, an op on rows of the output; MoE: situ, or the weighted sum of the
// slots [+ short conv]), GGML_METAL_TRELLIS_EPI_* flags
typedef struct ggml_metal_trellis_epi {
    int flags;
    int n_raw;                        // raw nodes from the matmul to out
    const struct ggml_tensor * out;
    const struct ggml_tensor * past;  // [K - 1] per channel
    const struct ggml_tensor * cw;    // [K, C]
    const struct ggml_tensor * dyn;   // [K] per head
    const struct ggml_tensor * res;
    const struct ggml_tensor * state; // the new past, [K - 1] per channel
    const struct ggml_tensor * gate;
    const struct ggml_tensor * rw;
    const struct ggml_tensor * f;
    const struct ggml_tensor * ew;    // the router weights of the slots
    int     K;
    int     dyn_hs;
    int     rlen;
    int     rw_n;
    int64_t past_s1;
    int64_t state_s1;
    float   cscale;
    float   cbias;
    float   eps;
    float   rscale;
    float   rbias;
    int     ew_s1;
    float   ss[4];                    // situ: SCALE params of the gate and up chains
    float   sb[4];
} ggml_metal_trellis_epi;

bool ggml_metal_trellis_epi_match(const struct ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_trellis_epi * epi);

// a loop controller at raw node i, one token: [CONT -> RESHAPE -> RESHAPE (cur), VIEW] [CONT -> RESHAPE -> RESHAPE (msg)]
// CONCAT -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur), MUL_MAT(gain) -> TANH ->
// MUL(msg) -> ADD: dst = cur - tanh(forget)*cur + tanh(gain)*msg; cur and msg are read where the CONTs read them
typedef struct ggml_metal_loop_ctrl {
    int n_raw;
    const struct ggml_tensor * cur;  // n values, element stride cs floats
    const struct ggml_tensor * msg;
    const struct ggml_tensor * wd;   // [2n, r]
    const struct ggml_tensor * wf;   // [r, n]
    const struct ggml_tensor * wg;
    const struct ggml_tensor * down; // [r]
    const struct ggml_tensor * dst;  // [n]
    int64_t cs;
    int64_t ms;
    float   eps;
} ggml_metal_loop_ctrl;

bool ggml_metal_loop_ctrl_match(const struct ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_loop_ctrl * lc);

// the loop controllers one after another from raw node i, views between them, that read none of each other's memory: their
// first kernels can run together, then their second kernels; returns their count (0 if there is no controller at i) and
// the raw nodes they span in n_raw
#define GGML_METAL_LOOP_CTRL_MAX 4
int ggml_metal_loop_ctrl_group_match(const struct ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_loop_ctrl * lcs, int * n_raw);

// a depth mix at raw node i, one token: [RMS_NORM(cur) ->] CONCAT(stack, cur) -> MUL_MAT(query) -> SOFT_MAX -> TRANSPOSE ->
// CONT -> MUL_MAT, dst[i*Q + q] = sum_b softmax_b(scale states_b . query_q) states_b[i], with one query the tail
// [VIEW -> CONT ->] RESHAPE -> RMS_NORM -> MUL(w) after it
typedef struct ggml_metal_depth_mix {
    int n_raw;
    const struct ggml_tensor * stack; // [n, B - 1]
    const struct ggml_tensor * cur;   // [n], rms normed by the mix when norm
    const struct ggml_tensor * query; // [n, Q]
    const struct ggml_tensor * w;     // the weight of the tail or NULL
    const struct ggml_tensor * dst;
    const struct ggml_tensor * scr;   // the CONCAT that the kernels skip, their scratch
    int   n_tg;
    int   norm;
    float eps;
    float scale;
    float eps_tail;
} ggml_metal_depth_mix;

bool ggml_metal_depth_mix_match(const struct ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_depth_mix * dm);

// one-token attention with a bias per cell taken from a table at the cell's relative position, at raw node i, in any
// order: CONT(PERMUTE(tab)) -> GET_ROWS(pos) -> RESHAPE -> PERMUTE -> CPY -> ADD(mask), MUL_MAT(k, q),
// SOFT_MAX(kq, bias + mask, sinks) -> MUL_MAT(v) -> PERMUTE -> CONT; views and the FILL of the sinks may sit in between
typedef struct ggml_metal_rel_attn {
    int n_raw;
    const struct ggml_tensor * q;     // [D, 1, H] f32
    const struct ggml_tensor * k;     // [D, n_kv, H_kv] f16
    const struct ggml_tensor * v;     // [n_kv, D, H_kv] f16, its cells contiguous or, with vcont, its dims
    const struct ggml_tensor * tab;   // the bias at (head, position)
    const struct ggml_tensor * pos;   // [n_kv] i32
    const struct ggml_tensor * mask;  // [n_kv] f32
    const struct ggml_tensor * sinks; // [H] f32
    const struct ggml_tensor * fill;  // a FILL of the sinks inside the span, or NULL
    const struct ggml_tensor * part;  // scratch of partial sums when the cells take more than one threadgroup
    const struct ggml_tensor * dst;   // [D*H] f32
    const struct ggml_tensor * rw;    // tab = SUB(MUL_MAT(PAD(rw), rr), rs) computed by the kernel per cell, or NULL
    const struct ggml_tensor * rr;
    const struct ggml_tensor * rs;
    const struct ggml_tensor * rsub;
    const struct ggml_tensor * sk;    // SET_ROWS of the new cell into the K cache before the attention, done by the kernel, or NULL
    const struct ggml_tensor * sv;    // the same into the V cache
    const struct ggml_tensor * vcont; // the CONT of v that the kernel skips, or NULL
    int   C;
    int   n_c;
    float scale;
} ggml_metal_rel_attn;

bool ggml_metal_rel_attn_match(const struct ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_rel_attn * ra);

// PAD -> MUL_MAT -> SUB at raw node i, a bias table read only by a ggml_metal_rel_attn that computes it itself: nothing to run
bool ggml_metal_rel_bias_match(const struct ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode);

// SIGMOID(a) at raw node i -> MUL(sigmoid, b) -> a dense one-token trellis matmul of the product, views between: the matmul
// computes sigmoid(a)*b in its input phase and the two nodes run nothing; returns the raw index of the matmul, -1 if none
int ggml_metal_trellis_gate_in_at(const struct ggml_cgraph * gf, int i, const struct ggml_tensor ** a, const struct ggml_tensor ** b);

// the same from the matmul at raw node i: true if its input is such a product, with a and b
bool ggml_metal_trellis_gate_in(const struct ggml_cgraph * gf, int i, const struct ggml_tensor ** a, const struct ggml_tensor ** b);

// the dense one-token trellis matmuls after the one at raw node i that read only tensors ready before i, up to the first
// other trellis matmul or i_end: their main kernels can run with the one of i; FULL also checks that the nodes from i
// to each of them touch none of its memory; returns their count, raw indices in qs
#define GGML_METAL_TRELLIS_PRE_MAX 8

int ggml_metal_trellis_pre_match(const struct ggml_cgraph * gf, int i, int i_end, ggml_metal_fusion_mode mode, int * qs);

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused on a device with props, chaining patterns back-to-back. returns at least 1.
int ggml_metal_fusion_max(const struct ggml_cgraph * gf, int idx);

// the first node from target on where a command buffer that encodes from i can end: not inside a fusion, nor between a
// trellis matmul and the matmuls whose main kernels it issues early
int ggml_metal_fusion_split(const struct ggml_cgraph * gf, int i, int target);

#ifdef __cplusplus
}
#endif
