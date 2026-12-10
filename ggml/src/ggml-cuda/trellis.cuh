#include "common.cuh"

void ggml_cuda_op_trellis_mm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the ops after a trellis matmul that its output phase does, in order: a causal short conv with its residual, a gate o = gate*sigmoid(o), and on rows of rlen values an L2 clip o = rscale*(o*w/max(|o*w|, eps)) + rbias (times f) or an RMS norm
struct ggml_cuda_trellis_epi {
    // short conv of width K (0: none): y = conv([past; o], cw) (+ the taps of head c/dyn_hs), o = cscale*(o + y) + cbias (+ res)
    const float * past;       // [K - 1] at past + c*past_s1
    int64_t       past_s1;
    const float * cw;         // [K, C]
    const float * dyn;        // [K] per head, or nullptr
    int           dyn_hs;     // channels per head of the taps
    const float * res;        // [C] or nullptr
    float       * state;      // the new past: [K - 1] at state + c*state_ch_s
    int64_t       state_ch_s;
    int           K;
    float         cscale;
    float         cbias;

    const float * gate;       // [C] or nullptr

    int           rlen;       // 0: no row op
    int           rop;        // GGML_CUDA_TRELLIS_EPI_L2_CLIP or GGML_CUDA_TRELLIS_EPI_RMS_NORM
    const float * rw;         // weight w[c % rw_n] or nullptr (L2 clip only)
    int64_t       rw_n;
    float         eps;
    float         rscale;
    float         rbias;
    const float * f;          // one value or nullptr (L2 clip only)

    // the MoE finishes: a block does G units, the 2 parts of a slot or the G = n_used slots of a token (the conv of the sum, K > 0, with one token only)
    int           group;      // 0, GGML_CUDA_TRELLIS_EPI_SITU or GGML_CUDA_TRELLIS_EPI_COMBINE
    float         ss[4];      // situ: act = ss[1]*tanh(ss[0]*g + sb[0]) + sb[1], lin = ss[3]*tanh(ss[2]*u + sb[2]) + sb[3]
    float         sb[4];
    const float * es;         // combine: a scale per slot or nullptr
    const float * ew;         // combine: the router weight per slot
    // combine with out over the ids, es or ew (the allocator may reuse their memory for out): the input phase copies them to the op's pool memory and the output phase reads the copies
    bool          stage;
    int32_t     * stage_ids;  // set by the matmul for its input phase: the copies, [n_slot] experts, [2*n_slot] ew, es
    float       * stage_w;

    float       * out;        // [C] ([m, n_used, n_tokens] for situ, [m, n_tokens] for combine)

    // situ: the input phase of the next trellis matmul (the MoE down) in the same block, from the block's values of out into nx_xr[slot*m + c] (ggml_cuda_trellis_situ_next); nx_xr == nullptr: none
    float         * nx_xr;
    const int32_t * nx_desc;
    const uint8_t * nx_signs;
    const float   * nx_io;
    int64_t         nx_signs_s1;
    int64_t         nx_io_s1;

    // the input phase of a dense op whose input x = sigmoid(in_sig)*in_mul was not made (ggml_backend_cuda_context::trellis_pro_dst): computed from in_sig and in_mul, which have the layout of x (in_sig == nullptr: x itself)
    const float   * in_sig;
    const float   * in_mul;

    // the KV cache store of out (SET_ROWS into row kv_idx[0] of kv, F32/F16/BF16), or kv == nullptr
    void        * kv;
    const void  * kv_idx;     // one I64 (or I32 if kv_idx32) row index
    int64_t       kv_nb1;     // bytes between rows of kv
    int           kv_type;
    bool          kv_idx32;

    // n_tok > 1: the token epilogue of a group's dense member (ggml_cuda_trellis_epi_tok_supported); token t has its values at t*C of out, res and gate, taps at dyn + t*dyn_s1, f[f_tok ? t : 0], KV row kv_idx[t]
    // the conv state after token n_tok - 1 - s goes to slot s at state + s*state_slot_s, for the last kw tokens
    int           n_tok;
    int64_t       dyn_s1;
    int64_t       state_slot_s;
    int           kw;
    bool          f_tok;
};

#define GGML_CUDA_TRELLIS_EPI_L2_CLIP  1
#define GGML_CUDA_TRELLIS_EPI_RMS_NORM 2

#define GGML_CUDA_TRELLIS_EPI_SITU    1
#define GGML_CUDA_TRELLIS_EPI_COMBINE 2

// whether op's output phase in a group at one token can do an epilogue with rows of rlen values (0: no row op)
bool ggml_cuda_trellis_epi_supported(const ggml_tensor * op, int rlen);

// whether a group's dense member op of 2 .. 8 tokens can have the token epilogue with rows of rlen values (0: no row op)
bool ggml_cuda_trellis_epi_tok_supported(const ggml_tensor * op, int rlen);

// whether the output phase of the MoE matmul op can do the grouped epilogue group (situ or combine)
bool ggml_cuda_trellis_epi_grouped_supported(const ggml_tensor * op, int group);

// the MoE trellis matmul dst with its grouped epilogue epi (situ or combine); dst itself is not written
void ggml_cuda_op_trellis_mm_epi(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_trellis_epi & epi);

// a group of up to GGML_CUDA_TRELLIS_GROUP_MAX dense trellis matmuls with ready inputs of one size, rotation block and token count: input phases in one launch, matmuls in one lean (1 token) or multi-column lean (2 .. 8) launch
// members with outs[o].on run their output phases (and epilogues) in one more launch; the others' split sums wait in ctx.trellis_pending for their own node (ggml_cuda_op_trellis_mm)
#define GGML_CUDA_TRELLIS_GROUP_MAX 8

struct ggml_cuda_trellis_group_out {
    bool                  on;      // the output phase runs in the group's launch
    bool                  epi_on;  // with the epilogue epi (one token: ggml_cuda_trellis_epi_supported; more: the token epilogue, ggml_cuda_trellis_epi_tok_supported)
    ggml_cuda_trellis_epi epi;
};

// whether op can be a member of a group
bool ggml_cuda_trellis_group_supported(const ggml_tensor * op);

// false: nothing ran (no lean decode for these kinds on this device), each member runs on its own
bool ggml_cuda_op_trellis_mm_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * ops, int n_ops,
        const ggml_cuda_trellis_group_out * outs = nullptr);

// whether dst is a member of the pending group whose output phase already ran (its node launches nothing)
bool ggml_cuda_trellis_pending_done(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

// frees the split sums of a group (after its last output phase, or at the end of an evaluation that left some)
void ggml_cuda_trellis_pending_release(ggml_backend_cuda_context & ctx);

// whether the situ of gate_up (out = its result) can also run the input phase of next, the MoE down that reads out: if so, sets epi's nx fields to a pool buffer that next's node uses instead of its own input phase
bool ggml_cuda_trellis_situ_next(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_up, const ggml_tensor * out,
        const ggml_tensor * next, ggml_cuda_trellis_epi & epi);

// frees that buffer (at next's node, or at the end of an evaluation that left it)
void ggml_cuda_trellis_situ_next_release(ggml_backend_cuda_context & ctx);

void ggml_cuda_op_trellis_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_trellis_supported(const ggml_tensor * op);
