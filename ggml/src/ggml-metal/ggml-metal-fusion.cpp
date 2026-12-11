#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

static const ggml_tensor * ggml_metal_fusion_base(const ggml_tensor * t) {
    return t->view_src ? t->view_src : t;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// ---- trellis epilogue ------------------------------------------------------

// the output block of a dense trellis matmul that one threadgroup of its output rotation has
static int ggml_metal_trellis_blk_out(const ggml_tensor * tm) {
    const int rot_out = ggml_get_op_params_i32(tm, 3);
    return rot_out > 1 ? rot_out : 256;
}

// a dense one-token matmul whose output rotation can do the ops on rows of rlen channels (rlen 0: elementwise only)
static bool ggml_metal_trellis_epi_supported(const ggml_tensor * tm, int64_t rlen) {
    const int64_t m   = tm->ne[0];
    const int     blk = ggml_metal_trellis_blk_out(tm);

    return tm->src[7] == nullptr && ggml_get_op_params_i32(tm, 1) == 1 && tm->ne[1] == 1 && tm->ne[2] == 1 &&
        tm->src[6]->ne[1] == 1 && tm->type == GGML_TYPE_F32 && m % blk == 0 &&
        (rlen == 0 || (rlen <= blk && blk % rlen == 0));
}

// short conv of the matmul output tm at node k: CONCAT(past, cur^T) -> VIEW, VIEW, CPY (the state store) -> SSM_CONV ->
// RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD(res)], each tap: VIEW -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)],
// VIEW(dyn) -> MUL -> RESHAPE -> ADD; returns the raw node after it, or 0
static int ggml_metal_trellis_match_conv(const ggml_cgraph * gf, int k, const ggml_tensor * cur, ggml_metal_trellis_epi * epi) {
    const int n_nodes = gf->n_nodes;
    if (k + 8 > n_nodes) {
        return 0;
    }

    const ggml_tensor * cc   = gf->nodes[k];
    const ggml_tensor * past = cc->src[0];
    const int64_t       C    = cur->ne[0];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 ||
        past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || !ggml_is_contiguous(cc) || cc->ne[1] != C ||
        cc->ne[2] != 1 || cc->ne[3] != 1 || past->ne[1] != C) {
        return 0;
    }
    const int64_t K1 = past->ne[0];
    const int64_t K  = K1 + 1;
    const ggml_tensor * cur_t = cc->src[1];
    if (K < 2 || K > GGML_METAL_TRELLIS_EPI_MAX_K || cc->ne[0] != K || cur_t->op != GGML_OP_TRANSPOSE || cur_t->ne[0] != 1 ||
        cur_t->src[0]->op != GGML_OP_RESHAPE || cur_t->src[0]->src[0] != cur) {
        return 0;
    }
    k++;

    // the state store: the last K - 1 columns to the cell
    const ggml_tensor * tail = gf->nodes[k];
    const ggml_tensor * cell = gf->nodes[k + 1];
    const ggml_tensor * cpy  = gf->nodes[k + 2];
    if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY || tail->view_src != cc ||
        tail->view_offs != sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C || tail->nb[1] != cc->nb[1] ||
        cpy->src[0] != tail || cpy->src[1] != cell || cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
        cell->ne[0] != K1*C || ggml_nrows(cell) != 1 || ggml_get_op_params_i32(cpy, 0) != 0) {
        return 0;
    }
    k += 3;

    const ggml_tensor * conv = gf->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = gf->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C ||
        out->ne[1] != 1) {
        return 0;
    }
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (gf->nodes[k]->op == GGML_OP_VIEW && gf->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > n_nodes) {
                return 0;
            }
            const ggml_tensor * win = gf->nodes[k];
            const ggml_tensor * tr  = gf->nodes[k + 1];
            const ggml_tensor * ct  = gf->nodes[k + 2];
            const ggml_tensor * wr  = gf->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != 1 ||
                win->ne[1] != C || win->nb[1] != cc->nb[1] || tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = gf->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != 1) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 ||
                    C % n_heads != 0) {
                    return 0;
                }
                k += 1;
            }

            const ggml_tensor * tap  = gf->nodes[k];
            const ggml_tensor * mul  = gf->nodes[k + 1];
            const ggml_tensor * term = gf->nodes[k + 2];
            const ggml_tensor * add  = gf->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != (dyn->view_src ? dyn->view_src : dyn) ||
                tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 || tap->ne[1] != n_heads ||
                tap->nb[1] != dyn->nb[0]*K || wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            k += 4;
            out = add;
        }
    }

    if (k + 2 > n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = gf->nodes[k];
    const ggml_tensor * sc      = gf->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    k += 2;

    // the residual add that follows the attention and FFN output convs
    if (k < n_nodes && gf->nodes[k]->op == GGML_OP_ADD && (gf->nodes[k]->src[0] == sc || gf->nodes[k]->src[1] == sc)) {
        const ggml_tensor * add = gf->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            epi->res    = r;
            epi->flags |= GGML_METAL_TRELLIS_EPI_RES;
            k += 1;
        }
    }

    epi->flags   |= GGML_METAL_TRELLIS_EPI_CONV | (dyn ? GGML_METAL_TRELLIS_EPI_DYN : 0);
    epi->past     = past;
    epi->past_s1  = past->nb[1]/sizeof(float);
    epi->cw       = w;
    epi->dyn      = dyn;
    epi->dyn_hs   = dyn ? (int) (C/n_heads) : 1;
    epi->state    = cell;
    epi->state_s1 = K1;
    epi->K        = (int) K;
    epi->cscale   = ggml_get_op_params_f32(sc, 0);
    epi->cbias    = ggml_get_op_params_f32(sc, 1);

    return k;
}

// the MoE epilogue of the one-token matmul at node i: VIEW(gate) -> situ for gate_up, or MUL(weights) -> one VIEW per
// slot -> ADD chain [-> short conv] for down; returns the raw node after it, or 0
static int ggml_metal_trellis_match_moe(const ggml_cgraph * gf, int i, ggml_metal_trellis_epi * epi, const ggml_tensor ** last) {
    const ggml_tensor * tm = gf->nodes[i];

    const int     n_nodes = gf->n_nodes;
    const int64_t m       = ggml_get_op_params_i32(tm, 0);
    const int     n_part  = ggml_get_op_params_i32(tm, 1);
    const int64_t n_used  = tm->ne[1];
    const int64_t blk     = ggml_metal_trellis_blk_out(tm);
    if (tm->ne[2] != 1 || tm->ne[3] != 1 || tm->type != GGML_TYPE_F32 || m % blk != 0 || tm->ne[0] != m*n_part) {
        return 0;
    }

    if (n_part == 2) {
        // gate = the first m values of a slot, up = the next m: SCALE -> TANH -> SCALE, SIGMOID, MUL, the same on up, MUL
        if (i + 12 > n_nodes || 2*blk*(int64_t) sizeof(float) > 32768) {
            return 0;
        }
        ggml_tensor * const * nd = gf->nodes + i + 1;
        const ggml_op ops[11] = {
            GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
            GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
        };
        for (int j = 0; j < 11; ++j) {
            if (nd[j]->op != ops[j] || nd[j]->type != GGML_TYPE_F32) {
                return 0;
            }
        }
        auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
            return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
        };
        auto is_part = [&](const ggml_tensor * v, int p) {
            return v->src[0] == tm && v->view_src == tm && v->view_offs == (size_t) (p*m)*sizeof(float) && v->ne[0] == m &&
                v->ne[1] == n_used && v->ne[2] == 1 && v->ne[3] == 1 && v->nb[1] == tm->nb[1];
        };
        const ggml_tensor * out = nd[10];
        if (!is_part(nd[0], 0) || !is_part(nd[6], 1) || ggml_get_unary_op(nd[2]) != GGML_UNARY_OP_TANH ||
            ggml_get_unary_op(nd[4]) != GGML_UNARY_OP_SIGMOID || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_TANH ||
            nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != nd[2] || nd[4]->src[0] != nd[0] ||
            !is_mul_of(nd[5], nd[3], nd[4]) || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || nd[9]->src[0] != nd[8] ||
            !is_mul_of(out, nd[5], nd[9]) || !ggml_is_contiguous(out) || out->ne[0] != m || out->ne[1] != n_used ||
            out->ne[2] != 1 || out->ne[3] != 1) {
            return 0;
        }
        const int sk[4] = { 1, 3, 7, 9 };
        for (int j = 0; j < 4; ++j) {
            epi->ss[j] = ggml_get_op_params_f32(nd[sk[j]], 0);
            epi->sb[j] = ggml_get_op_params_f32(nd[sk[j]], 1);
        }
        epi->flags = GGML_METAL_TRELLIS_EPI_SITU;
        *last = out;
        return i + 12;
    }

    if (n_part != 1 || n_used < 2 || n_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS || n_used*blk*(int64_t) sizeof(float) > 32768) {
        return 0;
    }
    std::vector<ggml_op> ops(2*n_used, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    for (int64_t j = n_used + 1; j < 2*n_used; ++j) {
        ops[j] = GGML_OP_ADD;
    }
    ggml_metal_moe_reduce_match rm;
    if (!ggml_metal_fusion_match_moe_reduce(gf, i + 1, ops, &rm) || rm.experts != tm) {
        return 0;
    }
    const ggml_tensor * sum = rm.dst;
    int k = i + 1 + 2*(int) n_used;

    epi->flags = GGML_METAL_TRELLIS_EPI_COMB;
    epi->ew    = rm.weights;
    epi->ew_s1 = (int) (rm.weights->nb[1]/sizeof(float));
    *last = sum;

    // the short conv of the sum, with the view of its past [VIEW] ahead of RESHAPE -> TRANSPOSE -> CONCAT
    int kc = k;
    if (kc < n_nodes && gf->nodes[kc]->op == GGML_OP_VIEW && gf->nodes[kc]->view_src != sum) {
        kc++;
    }
    if (kc + 2 < n_nodes && gf->nodes[kc]->op == GGML_OP_RESHAPE && gf->nodes[kc]->src[0] == sum &&
        gf->nodes[kc + 1]->op == GGML_OP_TRANSPOSE && gf->nodes[kc + 1]->src[0] == gf->nodes[kc] &&
        (kc == k || gf->nodes[kc + 2]->src[0] == gf->nodes[k])) {
        const int k1 = ggml_metal_trellis_match_conv(gf, kc + 2, sum, epi);
        if (k1 > 0) {
            *last = gf->nodes[k1 - 1];
            k     = k1;
        }
    }

    return k;
}

bool ggml_metal_trellis_epi_match(const ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_trellis_epi * epi) {
    const ggml_tensor * tm = gf->nodes[i];
    if (tm->op != GGML_OP_TRELLIS_MM) {
        return false;
    }

    *epi = {};

    const int     n_nodes = gf->n_nodes;
    const int64_t C       = tm->ne[0];
    const ggml_tensor * last = tm;
    int k = i + 1;

    if (tm->src[7]) {
        k = ggml_metal_trellis_match_moe(gf, i, epi, &last);
        if (k == 0) {
            return false;
        }
    } else if (!ggml_metal_trellis_epi_supported(tm, 0)) {
        return false;
    }

    // the attention gate: SIGMOID(tm) -> MUL(a, sigmoid)
    const bool dense = tm->src[7] == nullptr;
    const ggml_tensor * ga;
    const ggml_tensor * gb;
    if (dense && k + 1 < n_nodes && gf->nodes[k]->op == GGML_OP_UNARY && ggml_get_unary_op(gf->nodes[k]) == GGML_UNARY_OP_SIGMOID &&
        gf->nodes[k]->src[0] == tm && gf->nodes[k + 1]->op == GGML_OP_MUL && ggml_metal_trellis_gate_in_at(gf, k, &ga, &gb) < 0) {
        const ggml_tensor * sig = gf->nodes[k];
        const ggml_tensor * mul = gf->nodes[k + 1];
        const ggml_tensor * a   = mul->src[0] == sig ? mul->src[1] : mul->src[0];
        if ((mul->src[0] == sig || mul->src[1] == sig) && a != sig && a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) &&
            ggml_nelements(a) == C && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_nelements(mul) == C &&
            sig->type == GGML_TYPE_F32) {
            epi->gate   = a;
            epi->flags |= GGML_METAL_TRELLIS_EPI_GATE;
            last = mul;
            k += 2;
        }
    }

    // the short conv of tm
    if (dense && !epi->gate && k + 2 < n_nodes && gf->nodes[k]->op == GGML_OP_RESHAPE && gf->nodes[k]->src[0] == tm &&
        gf->nodes[k + 1]->op == GGML_OP_TRANSPOSE && gf->nodes[k + 1]->src[0] == gf->nodes[k] && gf->nodes[k + 1]->ne[0] == 1) {
        const int k1 = ggml_metal_trellis_match_conv(gf, k + 2, tm, epi);
        if (k1 > 0) {
            last = gf->nodes[k1 - 1];
            k    = k1;
        }
    }

    // an op on rows of the [C] value: RESHAPE -> [MUL(w)] -> L2_NORM -> SCALE [-> MUL(f)], or RESHAPE -> RMS_NORM
    if (dense && !epi->gate && k + 1 < n_nodes && gf->nodes[k]->op == GGML_OP_RESHAPE && gf->nodes[k]->src[0] == last &&
        last->type == GGML_TYPE_F32 && ggml_is_contiguous(last)) {
        const ggml_tensor * rs   = gf->nodes[k];
        const int64_t       rlen = rs->ne[0];
        int j = k + 1;

        const ggml_tensor * w = nullptr;
        if (gf->nodes[j]->op == GGML_OP_MUL && gf->nodes[j]->src[0] == rs) {
            w = gf->nodes[j]->src[1];
            if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != rlen ||
                (w->ne[1] != 1 && w->ne[1] != rs->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1 ||
                gf->nodes[j]->type != GGML_TYPE_F32) {
                w = nullptr;
            } else {
                j++;
            }
        }

        const ggml_tensor * prev = w ? gf->nodes[j - 1] : rs;
        int   rop = 0;
        float eps = 0.0f, rscale = 0.0f, rbias = 0.0f;
        const ggml_tensor * f = nullptr;
        if (j + 1 < n_nodes && gf->nodes[j]->op == GGML_OP_L2_NORM && gf->nodes[j]->src[0] == prev &&
            gf->nodes[j + 1]->op == GGML_OP_SCALE && gf->nodes[j + 1]->src[0] == gf->nodes[j] &&
            gf->nodes[j]->type == GGML_TYPE_F32 && gf->nodes[j + 1]->type == GGML_TYPE_F32) {
            rop    = GGML_METAL_TRELLIS_EPI_L2;
            eps    = ggml_get_op_params_f32(gf->nodes[j], 0);
            rscale = ggml_get_op_params_f32(gf->nodes[j + 1], 0);
            rbias  = ggml_get_op_params_f32(gf->nodes[j + 1], 1);
            j += 2;
            const ggml_tensor * fm = j < n_nodes ? gf->nodes[j] : nullptr;
            if (fm && fm->op == GGML_OP_MUL && fm->src[0] == gf->nodes[j - 1] && fm->src[1]->type == GGML_TYPE_F32 &&
                ggml_nelements(fm->src[1]) == 1 && fm->type == GGML_TYPE_F32 && ggml_is_contiguous(fm)) {
                f = fm->src[1];
                j++;
            }
        } else if (!w && gf->nodes[j]->op == GGML_OP_RMS_NORM && gf->nodes[j]->src[0] == rs &&
                   gf->nodes[j]->type == GGML_TYPE_F32) {
            rop = GGML_METAL_TRELLIS_EPI_RMS;
            eps = ggml_get_op_params_f32(gf->nodes[j], 0);
            j += 1;
        }

        const ggml_tensor * dst = gf->nodes[j - 1];
        if (rop && rlen > 0 && ggml_nelements(rs) == C && rs->ne[0]*rs->ne[1] == C && ggml_is_contiguous(dst) &&
            ggml_nelements(dst) == C && ggml_metal_trellis_epi_supported(tm, rlen)) {
            epi->flags |= rop | (w ? GGML_METAL_TRELLIS_EPI_RW : 0) | (f ? GGML_METAL_TRELLIS_EPI_F : 0);
            epi->rlen   = (int) rlen;
            epi->rw     = w;
            epi->rw_n   = w ? (int) ggml_nelements(w) : 1;
            epi->f      = f;
            epi->eps    = eps;
            epi->rscale = rscale;
            epi->rbias  = rbias;
            last = dst;
            k    = j;
        }
    }

    if (k == i + 1) {
        return false;
    }

    // the intermediates are not stored: every node of the span but out and the state store is read inside the span only
    epi->out   = last;
    epi->n_raw = k - i;
    for (int m = i; m < k - 1; ++m) {
        const ggml_tensor * node = gf->nodes[m];
        if (node->op == GGML_OP_CPY && epi->state && node->src[1] == epi->state) {
            continue;
        }
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int u = m + 1; u < k; ++u) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += gf->nodes[u]->src[s] == node;
            }
        }
        if (uses != ggml_node_get_use_count(gf, m)) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    // a thread reads every input of a channel before it writes out and the state: out may be the gate or the residual itself
    // and the state the past itself; any other overlap of an output with an input is rejected
    const ggml_tensor * ins[] = { tm->src[6], tm->src[7], epi->past, epi->cw, epi->dyn, epi->res, epi->gate, epi->rw, epi->f, epi->ew };
    for (const ggml_tensor * in : ins) {
        if (!in) {
            continue;
        }
        const bool exact_out   = in->data == epi->out->data && (in == epi->gate || in == epi->res);
        const bool exact_state = epi->state && in == epi->past && in->data == epi->state->data;
        if ((!exact_out && ggml_metal_fusion_overlap(epi->out, in)) ||
            (epi->state && !exact_state && ggml_metal_fusion_overlap(epi->state, in))) {
            return false;
        }
    }
    if (epi->state && ggml_metal_fusion_overlap(epi->state, epi->out)) {
        return false;
    }

    return true;
}

// ---- loop controller -------------------------------------------------------

// the element stride in floats of a one-token vector of n values: [n] or a column [1, n]
static int64_t ggml_metal_loop_ctrl_stride(const ggml_tensor * t, int64_t n) {
    if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != n) {
        return 0;
    }
    if (t->ne[0] == n && t->nb[0] == sizeof(float)) {
        return 1;
    }
    if (t->ne[0] == 1 && t->ne[1] == n && t->nb[1] % sizeof(float) == 0) {
        return (int64_t) (t->nb[1]/sizeof(float));
    }
    return 0;
}

bool ggml_metal_loop_ctrl_match(const ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_loop_ctrl * lc) {
    static const ggml_op ops[12] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    const int n_nodes = gf->n_nodes;

    // the copies ahead of the CONCAT: none, msg, or cur, the VIEW of msg and msg
    int n_pre = 0;
    if (gf->nodes[i]->op == GGML_OP_CONT) {
        n_pre = i + 3 < n_nodes && gf->nodes[i + 3]->op == GGML_OP_CONCAT ? 3 : i + 7 < n_nodes && gf->nodes[i + 7]->op == GGML_OP_CONCAT ? 7 : 0;
        if (n_pre == 0) {
            return false;
        }
    } else if (gf->nodes[i]->op != GGML_OP_CONCAT) {
        return false;
    }
    const int ic = i + n_pre;
    if (ic + 12 > n_nodes) {
        return false;
    }
    ggml_tensor * const * nd = gf->nodes + ic;
    for (int k = 0; k < 12; ++k) {
        if (nd[k]->op != ops[k] || nd[k]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return false;
    }
    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    const ggml_tensor * dst  = nd[11];
    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur ||
        nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] || nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH ||
        nd[9]->src[0] != nd[8] || nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return false;
    }

    const int64_t n = cur->ne[0];
    const int64_t r = wd->ne[1];
    if (cur->ne[1] != 1 || !ggml_is_contiguous(cur) || !ggml_are_same_shape(cur, msg) || !ggml_is_contiguous(msg) ||
        !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) || !ggml_is_contiguous(down) || down->ne[0] != r ||
        ggml_nelements(down) != r || 2*n*(int64_t) sizeof(float) > 32768 || r > 1024) {
        return false;
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
    }
    if (wd->ne[0] != 2*n || wf->ne[0] != r || wg->ne[0] != r || wf->ne[1] != n || wg->ne[1] != n) {
        return false;
    }

    // a copy: pre[k] = CONT(v), pre[k + 1] = x = RESHAPE(pre[k]), pre[k + 2] = x3, the CONCAT input
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    ggml_tensor * const * pre = gf->nodes + i;
    auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
        return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->src[0] == pre[k] && pre[k + 2] == x3 &&
            ggml_metal_loop_ctrl_stride(pre[k]->src[0], n) > 0;
    };
    if (n_pre > 0) {
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg) {
            return false;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return false;
            }
            cur_src = pre[0]->src[0];
        } else if (cur == pre[0]) {
            return false;
        }
    }

    // nothing but dst is read outside of the controller
    const int i1 = ic + 12;
    for (int m = i; m < i1 - 1; ++m) {
        const ggml_tensor * node = gf->nodes[m];
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int u = m + 1; u < i1; ++u) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += gf->nodes[u]->src[s] == node;
            }
        }
        if (uses != ggml_node_get_use_count(gf, m)) {
            return false;
        }
    }

    lc->n_raw = i1 - i;
    lc->cur   = cur_src;
    lc->msg   = msg_src;
    lc->wd    = wd;
    lc->wf    = wf;
    lc->wg    = wg;
    lc->down  = down;
    lc->dst   = dst;
    lc->cs    = ggml_metal_loop_ctrl_stride(cur_src, n);
    lc->ms    = ggml_metal_loop_ctrl_stride(msg_src, n);
    lc->eps   = ggml_get_op_params_f32(nd[1], 0);
    if (lc->cs == 0 || lc->ms == 0) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    // the second kernel reads down and element i of cur and msg before it writes element i of dst, which may be cur itself
    const bool exact = dst->data == cur_src->data && lc->cs == 1;
    return !ggml_metal_fusion_overlap(down, cur_src) && !ggml_metal_fusion_overlap(down, msg_src) &&
        !ggml_metal_fusion_overlap(dst, down) && !ggml_metal_fusion_overlap(dst, msg_src) &&
        (exact || !ggml_metal_fusion_overlap(dst, cur_src));
}

int ggml_metal_loop_ctrl_group_match(const ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_loop_ctrl * lcs, int * n_raw) {
    int n = 0;
    int j = i;
    while (n < GGML_METAL_LOOP_CTRL_MAX) {
        int j0 = n == 0 ? i : j;
        while (n > 0 && j0 < gf->n_nodes && ggml_op_is_empty(gf->nodes[j0]->op)) {
            j0++;
        }
        if (j0 >= gf->n_nodes || !ggml_metal_loop_ctrl_match(gf, j0, mode, &lcs[n])) {
            break;
        }
        const ggml_metal_loop_ctrl & b = lcs[n];
        bool ok = true;
        for (int k = 0; k < n && ok; ++k) {
            const ggml_metal_loop_ctrl & a = lcs[k];
            const ggml_tensor * dst_a = ggml_metal_fusion_base(a.dst);
            ok = ggml_metal_fusion_base(b.cur) != dst_a && ggml_metal_fusion_base(b.msg) != dst_a;
            if (ok && mode == GGML_METAL_FUSION_FULL) {
                for (const ggml_tensor * x : { a.down, a.dst }) {
                    for (const ggml_tensor * y : { b.cur, b.msg, b.down, b.dst }) {
                        ok = ok && !ggml_metal_fusion_overlap(x, y);
                    }
                }
                for (const ggml_tensor * x : { b.down, b.dst }) {
                    for (const ggml_tensor * y : { a.cur, a.msg }) {
                        ok = ok && !ggml_metal_fusion_overlap(x, y);
                    }
                }
            }
        }
        if (!ok) {
            break;
        }
        j = j0 + lcs[n].n_raw;
        n++;
    }
    *n_raw = j - i;
    return n;
}

// ---- depth mix -------------------------------------------------------------

bool ggml_metal_depth_mix_match(const ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_depth_mix * dm) {
    const int n_nodes = gf->n_nodes;
    const ggml_tensor * node = gf->nodes[i];
    const bool norm = node->op == GGML_OP_RMS_NORM;
    const int  j    = i + (norm ? 1 : 0);
    if ((!norm && node->op != GGML_OP_CONCAT) || j + 5 >= n_nodes) {
        return false;
    }

    ggml_tensor * const * nd = gf->nodes + j;
    const ggml_tensor * cc  = nd[0];
    const ggml_tensor * mm1 = nd[1];
    const ggml_tensor * sm  = nd[2];
    const ggml_tensor * tr  = nd[3];
    const ggml_tensor * ct  = nd[4];
    const ggml_tensor * mm2 = nd[5];
    if (cc->op != GGML_OP_CONCAT || mm1->op != GGML_OP_MUL_MAT || sm->op != GGML_OP_SOFT_MAX || tr->op != GGML_OP_TRANSPOSE ||
        ct->op != GGML_OP_CONT || mm2->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(cc, 0) != 1 ||
        (norm && cc->src[1] != node) || (!norm && cc->src[1]->op != GGML_OP_RMS_NORM) || mm1->src[0] != cc ||
        sm->src[0] != mm1 || sm->src[1] || sm->src[2] || ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc ||
        ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return false;
    }

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = mm1->src[1];
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1] + 1;
    const int64_t Q = query->ne[1];
    for (const ggml_tensor * t : { stack, cur, query, cc, mm1, sm, ct, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    if (!ggml_is_contiguous(cur) || ggml_nelements(cur) != n || !ggml_is_contiguous(stack) || stack->ne[0] != n ||
        stack->ne[2] != 1 || stack->ne[3] != 1 || B > GGML_METAL_DEPTH_MIX_MAX_B || !ggml_is_contiguous(query) ||
        query->ne[0] != n || query->ne[2] != 1 || query->ne[3] != 1 || Q > GGML_METAL_DEPTH_MIX_MAX_Q || mm2->ne[0] != Q ||
        mm2->ne[1] != n || ggml_nelements(mm2) != Q*n || !ggml_is_contiguous(mm2)) {
        return false;
    }

    int k = j + 6;
    const ggml_tensor * dst = mm2;
    const ggml_tensor * w   = nullptr;
    float eps_tail = 0.0f;

    // the norm of a one-query mix: [VIEW -> CONT ->] RESHAPE -> RMS_NORM -> MUL(w)
    if (Q == 1) {
        int t = k;
        const ggml_tensor * x = mm2;
        if (t + 1 < n_nodes && gf->nodes[t]->op == GGML_OP_VIEW && gf->nodes[t]->src[0] == mm2 && gf->nodes[t]->view_offs == 0 &&
            ggml_nelements(gf->nodes[t]) == n && ggml_is_contiguous(gf->nodes[t]) && gf->nodes[t + 1]->op == GGML_OP_CONT && gf->nodes[t + 1]->src[0] == gf->nodes[t]) {
            x = gf->nodes[t + 1];
            t += 2;
        }
        if (t + 2 < n_nodes && gf->nodes[t]->op == GGML_OP_RESHAPE && gf->nodes[t]->src[0] == x &&
            gf->nodes[t + 1]->op == GGML_OP_RMS_NORM && gf->nodes[t + 1]->src[0] == gf->nodes[t] &&
            gf->nodes[t + 1]->type == GGML_TYPE_F32 && gf->nodes[t + 2]->op == GGML_OP_MUL && gf->nodes[t + 2]->type == GGML_TYPE_F32) {
            const ggml_tensor * rn  = gf->nodes[t + 1];
            const ggml_tensor * mul = gf->nodes[t + 2];
            const ggml_tensor * mw  = mul->src[0] == rn ? mul->src[1] : mul->src[0];
            if ((mul->src[0] == rn || mul->src[1] == rn) && mw != rn && mw->type == GGML_TYPE_F32 && ggml_is_contiguous(mw) &&
                ggml_nelements(mw) == n && ggml_nelements(mul) == n && ggml_is_contiguous(mul)) {
                w        = mw;
                dst      = mul;
                eps_tail = ggml_get_op_params_f32(rn, 0);
                k        = t + 3;
            }
        }
    }

    // nothing but dst is read outside of the mix
    for (int m = i; m < k - 1; ++m) {
        const ggml_tensor * t = gf->nodes[m];
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int u = m + 1; u < k; ++u) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += gf->nodes[u]->src[s] == t;
            }
        }
        if (uses != ggml_node_get_use_count(gf, m)) {
            return false;
        }
    }

    dm->n_raw    = k - i;
    dm->stack    = stack;
    dm->cur      = cur;
    dm->query    = query;
    dm->w        = w;
    dm->dst      = dst;
    dm->norm     = norm;
    dm->eps      = norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    dm->scale    = ggml_get_op_params_f32(sm, 0);
    dm->eps_tail = eps_tail;
    dm->scr      = cc;
    dm->n_tg     = (int) ((n + GGML_METAL_DEPTH_MIX_NTH - 1)/GGML_METAL_DEPTH_MIX_NTH);

    // the scratch of the kernels in the memory of the CONCAT that they skip
    if ((size_t) dm->n_tg*(GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q + 2)*sizeof(float) > ggml_nbytes(cc)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    // a step reads the inputs while the steps write dst and the scratch
    for (const ggml_tensor * o : { dst, cc }) {
        for (const ggml_tensor * in : { stack, cur, query, w }) {
            if (in && ggml_metal_fusion_overlap(o, in)) {
                return false;
            }
        }
    }
    return !ggml_metal_fusion_overlap(dst, cc);
}

static int ggml_metal_fusion_use_count(const ggml_cgraph * gf, const ggml_tensor * t) {
    const size_t h = ggml_hash_find(&gf->visited_hash_set, t);
    return h != GGML_HASHSET_FULL && ggml_bitset_get(gf->visited_hash_set.used, h) ? gf->use_counts[h] : 0;
}

bool ggml_metal_rel_attn_match(const ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_rel_attn * ra) {
    const ggml_tensor * node = gf->nodes[i];
    if (node->op != GGML_OP_CONT && node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_SET_ROWS) {
        return false;
    }

    // the softmax a few nodes on, then the rest of the attention from its sources
    const int n_nodes = gf->n_nodes;
    int is = -1;
    for (int j = i + 1; j < std::min(n_nodes, i + 24); ++j) {
        if (gf->nodes[j]->op == GGML_OP_SOFT_MAX) {
            is = j;
            break;
        }
    }
    if (is < 0) {
        return false;
    }
    const ggml_tensor * sm = gf->nodes[is];
    const ggml_tensor * kq = sm->src[0];
    const ggml_tensor * mb = sm->src[1];
    const ggml_tensor * sk = sm->src[2];
    if (kq->op != GGML_OP_MUL_MAT || !mb || mb->op != GGML_OP_ADD || !sk || ggml_get_op_params_f32(sm, 1) != 0.0f) {
        return false;
    }

    const ggml_tensor * cpy  = mb->src[0]->op == GGML_OP_CPY ? mb->src[0] : mb->src[1];
    const ggml_tensor * mask = mb->src[0]->op == GGML_OP_CPY ? mb->src[1] : mb->src[0];
    if (cpy->op != GGML_OP_CPY || cpy->src[0]->op != GGML_OP_PERMUTE || cpy->src[0]->src[0]->op != GGML_OP_RESHAPE) {
        return false;
    }
    const ggml_tensor * pm = cpy->src[0];
    const ggml_tensor * rs = pm->src[0];
    const ggml_tensor * gr = rs->src[0];
    if (gr->op != GGML_OP_GET_ROWS || gr->src[0]->op != GGML_OP_CONT || gr->src[0]->src[0]->op != GGML_OP_PERMUTE) {
        return false;
    }
    const ggml_tensor * ct  = gr->src[0];
    const ggml_tensor * tab = ct->src[0];
    const ggml_tensor * pos = gr->src[1];

    const ggml_tensor * k = kq->src[0];
    const ggml_tensor * q = kq->src[1];

    const int64_t D    = q->ne[0];
    const int64_t H    = q->ne[2];
    const int64_t n_kv = kq->ne[0];
    const int64_t H_kv = k->ne[2];
    if (k->type != GGML_TYPE_F16 || q->type != GGML_TYPE_F32 || k->nb[0] != 2 || q->nb[0] != 4 || q->ne[1] != 1 || q->ne[3] != 1 ||
        k->ne[0] != D || k->ne[1] != n_kv || k->ne[3] != 1 || H_kv == 0 || H % H_kv != 0 || H/H_kv > GGML_METAL_REL_ATTN_MAX_R ||
        D % 32 != 0 || D > 256 || kq->type != GGML_TYPE_F32 || kq->ne[1] != 1 || kq->ne[2] != H ||
        ggml_get_src_scale(kq, 0) || ggml_get_src_scale(kq, 1)) {
        return false;
    }

    // bias(j, h) = tab(h, pos[j]): the rows of the table that GET_ROWS takes, laid out [n_kv, 1, H] by the permute
    if (tab->type != GGML_TYPE_F32 || tab->ne[0] != H || tab->ne[2] != 1 || tab->ne[3] != 1 ||
        ct->type != GGML_TYPE_F32 || !ggml_are_same_shape(ct, tab) || pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) ||
        gr->ne[0] != H || gr->ne[1] != n_kv || gr->ne[2] != 1 || !ggml_is_contiguous(rs) || rs->ne[0] != H || rs->ne[1] != n_kv ||
        pm->ne[0] != n_kv || pm->ne[1] != 1 || pm->ne[2] != H || pm->nb[0] != rs->nb[1] || pm->nb[2] != rs->nb[0] ||
        cpy->type != GGML_TYPE_F32 || !ggml_is_contiguous(cpy) || !ggml_are_same_shape(cpy, kq) ||
        mask->type != GGML_TYPE_F32 || !ggml_is_contiguous(mask) || mask->ne[0] != n_kv || ggml_nelements(mask) != n_kv ||
        mb->type != GGML_TYPE_F32 || !ggml_are_same_shape(mb, kq) || !ggml_is_contiguous(mb) ||
        sm->type != GGML_TYPE_F32 || !ggml_are_same_shape(sm, kq) ||
        sk->type != GGML_TYPE_F32 || ggml_nelements(sk) != H || !ggml_is_contiguous(sk)) {
        return false;
    }

    // the values: MUL_MAT(v, softmax) -> PERMUTE -> CONT, out[d + D*h]
    const ggml_tensor * kqv = nullptr;
    const ggml_tensor * pm2 = nullptr;
    const ggml_tensor * out = nullptr;
    int k_end = -1;
    for (int j = is + 1; j < std::min(n_nodes, is + 8) && !out; ++j) {
        const ggml_tensor * t = gf->nodes[j];
        if (!kqv && t->op == GGML_OP_MUL_MAT && t->src[1] == sm) {
            kqv = t;
        } else if (kqv && !pm2 && t->op == GGML_OP_PERMUTE && t->src[0] == kqv) {
            pm2 = t;
        } else if (pm2 && t->op == GGML_OP_CONT && t->src[0] == pm2) {
            out   = t;
            k_end = j + 1;
        }
    }
    if (!out) {
        return false;
    }
    // a V cache made for flash attention holds rows of cells like K: the kernel reads the transposed view that the CONT
    // copies and keeps its partial sums in the memory of the CONT
    const ggml_tensor * v     = kqv->src[0];
    const ggml_tensor * vcont = nullptr;
    if (v->op == GGML_OP_CONT && v->type == GGML_TYPE_F16 && ggml_is_contiguous(v) && v->src[0]->op == GGML_OP_TRANSPOSE &&
        v->src[0]->view_src) {
        vcont = v;
        v     = v->src[0];
    }
    if (v->type != GGML_TYPE_F16 || v->ne[0] != n_kv || v->ne[1] != D || v->ne[2] != H_kv || v->ne[3] != 1 ||
        (vcont ? v->nb[1] != 2 || v->nb[2] != (size_t) D*2 : v->nb[0] != 2) ||
        ggml_get_src_scale(kqv, 0) || ggml_get_src_scale(kqv, 1) ||
        kqv->type != GGML_TYPE_F32 || kqv->ne[0] != D || kqv->ne[1] != 1 || kqv->ne[2] != H ||
        pm2->ne[0] != D || pm2->ne[1] != H || pm2->nb[0] != kqv->nb[0] || pm2->nb[1] != kqv->nb[2] ||
        out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || ggml_nelements(out) != D*H) {
        return false;
    }

    // the span holds the attention, views, at most the FILL of the sinks and the stores of the new cell into the K and V
    // caches; i is its first node
    const ggml_tensor * own[] = { ct, gr, rs, pm, cpy, mb, kq, sm, kqv, pm2, out, vcont };
    const int n_own_all = vcont ? 12 : 11;
    const ggml_tensor * fill = nullptr;
    const ggml_tensor * st_k = nullptr;
    const ggml_tensor * st_v = nullptr;
    int n_own = 0;
    for (int j = i; j < k_end; ++j) {
        const ggml_tensor * t = gf->nodes[j];
        if (std::find(std::begin(own), std::end(own), t) != std::end(own)) {
            n_own++;
            continue;
        }
        if (t == sk && t->op == GGML_OP_FILL && ggml_is_contiguous(t)) {
            fill = t;
            continue;
        }
        if (t->op == GGML_OP_SET_ROWS && n_own == 0 && t->view_src) {
            if (!st_k && t->view_src == k->view_src) {
                st_k = t;
                continue;
            }
            if (!st_v && t->view_src == v->view_src) {
                st_v = t;
                continue;
            }
        }
        if (!ggml_op_is_empty(t->op)) {
            return false;
        }
    }
    if (n_own != n_own_all || (node != ct && node != kq && node != st_k && node != st_v && node != vcont) ||
        (st_k == nullptr) != (st_v == nullptr)) {
        return false;
    }

    // K: one row of D*H_kv values at the row k_idxs[0] of a cache whose cells are the rows of k; V: the same with vcont,
    // else value e at the element v_idxs[e] of a [1, N] view of a cache of D*H_kv rows of cells, the transposed v
    if (st_k) {
        const ggml_tensor * kcur = st_k->src[0];
        const ggml_tensor * kidx = st_k->src[1];
        const ggml_tensor * vcur = st_v->src[0];
        const ggml_tensor * vidx = st_v->src[1];
        const int64_t n_gqa = D*H_kv;
        if (kcur->type != GGML_TYPE_F32 || !ggml_is_contiguous(kcur) || ggml_nelements(kcur) != n_gqa ||
            kidx->type != GGML_TYPE_I64 || ggml_nelements(kidx) != 1 ||
            st_k->type != GGML_TYPE_F16 || st_k->ne[0] != n_gqa || st_k->nb[1] != k->nb[1] || st_k->view_offs != k->view_offs ||
            k->nb[2] != (size_t) D*k->nb[0] ||
            vcur->type != GGML_TYPE_F32 || !ggml_is_contiguous(vcur) || ggml_nelements(vcur) != n_gqa ||
            vidx->type != GGML_TYPE_I64 || !ggml_is_contiguous(vidx) || st_v->type != GGML_TYPE_F16 ||
            (vcont ? ggml_nelements(vidx) != 1 || st_v->ne[0] != n_gqa || st_v->nb[1] != v->nb[0] || st_v->view_offs != v->view_offs
                   : ggml_nelements(vidx) != n_gqa || st_v->ne[0] != 1 || st_v->ne[2] != 1 || st_v->ne[3] != 1 || st_v->nb[1] != 2 ||
                     v->nb[2] != (size_t) D*v->nb[1]) ||
            ggml_metal_fusion_use_count(gf, st_k) != 0 || ggml_metal_fusion_use_count(gf, st_v) != 0 ||
            ((st_k->flags | st_v->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }

    // nothing but the output is read outside of the span
    for (int j = i; j < k_end - 1; ++j) {
        const ggml_tensor * t = gf->nodes[j];
        if (std::find(std::begin(own), std::end(own), t) == std::end(own)) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int o = 0; o < n_own_all; ++o) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += own[o]->src[s] == t;
            }
        }
        if (uses != ggml_node_get_use_count(gf, j)) {
            return false;
        }
    }

    // a table SUB(MUL_MAT(PAD(w), r), s) that only the attention reads: the kernel computes the bias of a cell itself
    const ggml_tensor * rw = nullptr;
    const ggml_tensor * rr = nullptr;
    const ggml_tensor * rb = nullptr;
    const ggml_tensor * rsub = tab->op == GGML_OP_PERMUTE ? tab->src[0] : nullptr;
    if (rsub && rsub->op == GGML_OP_SUB && rsub->src[0]->op == GGML_OP_MUL_MAT && rsub->src[0]->src[0]->op == GGML_OP_PAD) {
        const ggml_tensor * bm = rsub->src[0];
        const ggml_tensor * pd = bm->src[0];
        const ggml_tensor * w  = pd->src[0];
        const ggml_tensor * r  = bm->src[1];
        const ggml_tensor * sv = rsub->src[1];
        bool pad_ok = ggml_get_op_params_i32(pd, 3) == 1 && ggml_get_op_params_i32(pd, 8) == 0;
        for (int p = 0; p < 8; ++p) {
            pad_ok = pad_ok && (p == 3 || ggml_get_op_params_i32(pd, p) == 0);
        }
        if (pad_ok && w->type == GGML_TYPE_F32 && w->nb[0] == 4 && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] <= 32 &&
            pd->ne[0] == w->ne[0] && pd->ne[1] == w->ne[1] + 1 && pd->type == GGML_TYPE_F32 &&
            r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && r->ne[0] == w->ne[0] && ggml_nelements(r) == w->ne[0]*H &&
            !ggml_get_src_scale(bm, 0) && !ggml_get_src_scale(bm, 1) && bm->type == GGML_TYPE_F32 &&
            bm->ne[0] == pd->ne[1] && bm->ne[1] == H && bm->ne[2] == 1 && bm->ne[3] == 1 &&
            rsub->type == GGML_TYPE_F32 && ggml_are_same_shape(rsub, bm) && ggml_is_contiguous(rsub) &&
            sv->type == GGML_TYPE_F32 && ggml_is_contiguous(sv) && sv->ne[0] == 1 && ggml_nelements(sv) == H &&
            tab->ne[1] == rsub->ne[0] && tab->nb[0] == rsub->nb[1] && tab->nb[1] == rsub->nb[0] &&
            ggml_metal_fusion_use_count(gf, pd) == 1 && ggml_metal_fusion_use_count(gf, bm) == 1 &&
            ggml_metal_fusion_use_count(gf, rsub) == 1 && ggml_metal_fusion_use_count(gf, tab) == 1 &&
            !((pd->flags | bm->flags | rsub->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
            rw = w;
            rr = r;
            rb = sv;
        } else {
            rsub = nullptr;
        }
    } else {
        rsub = nullptr;
    }

    // a threadgroup per kv head and chunk of C cells, the partial sums of more chunks in the memory of vcont, else of the
    // scores; with vcont chunks of 64 cells
    const ggml_tensor * part = vcont ? vcont : kq;
    int64_t C = std::min<int64_t>(n_kv, GGML_METAL_REL_ATTN_C);
    if (vcont) {
        C = std::min<int64_t>(n_kv, 64);
    }
    const int64_t n_c = (n_kv + C - 1)/C;
    if (n_c > 1 && (size_t) (n_c*H*(D + 2))*sizeof(float) > ggml_nbytes(part)) {
        return false;
    }

    ra->n_raw = k_end - i;
    ra->q     = q;
    ra->k     = k;
    ra->v     = v;
    ra->tab   = tab;
    ra->pos   = pos;
    ra->mask  = mask;
    ra->sinks = sk;
    ra->fill  = fill;
    ra->part  = part;
    ra->vcont = vcont;
    ra->dst   = out;
    ra->C     = (int) C;
    ra->n_c   = (int) n_c;
    ra->scale = ggml_get_op_params_f32(sm, 0);
    ra->rw    = rw;
    ra->rr    = rr;
    ra->rs    = rb;
    ra->rsub  = rsub;
    ra->sk    = st_k;
    ra->sv    = st_v;

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    // the kernel reads every input while it writes the output, the partial sums, the FILL and the new cell of the caches
    const ggml_tensor * ins[] = { q, k, v, rw ? nullptr : tab, pos, mask, fill ? nullptr : sk, rw, rr, rb,
        st_k ? st_k->src[0] : nullptr, st_k ? st_k->src[1] : nullptr, st_v ? st_v->src[0] : nullptr, st_v ? st_v->src[1] : nullptr };
    for (const ggml_tensor * o : { st_k, st_v }) {
        for (int j = 0; o && j < (int) (sizeof(ins)/sizeof(ins[0])); ++j) {
            if (ins[j] && ins[j] != k && ins[j] != v && ggml_metal_fusion_overlap(o, ins[j])) {
                return false;
            }
        }
    }
    const ggml_tensor * outs[] = { out, n_c > 1 ? part : nullptr, fill, st_k, st_v };
    for (const ggml_tensor * o : outs) {
        if (!o) {
            continue;
        }
        for (const ggml_tensor * in : ins) {
            if (in && !((o == st_k && in == k) || (o == st_v && in == v)) && ggml_metal_fusion_overlap(o, in)) {
                return false;
            }
        }
    }
    return !(n_c > 1 && ggml_metal_fusion_overlap(out, part)) &&
        !(fill && (ggml_metal_fusion_overlap(fill, out) || (n_c > 1 && ggml_metal_fusion_overlap(fill, part))));
}

bool ggml_metal_rel_bias_match(const ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode) {
    if (i + 3 > gf->n_nodes || gf->nodes[i]->op != GGML_OP_PAD || gf->nodes[i + 1]->op != GGML_OP_MUL_MAT ||
        gf->nodes[i + 1]->src[0] != gf->nodes[i] || gf->nodes[i + 2]->op != GGML_OP_SUB || gf->nodes[i + 2]->src[0] != gf->nodes[i + 1]) {
        return false;
    }
    const ggml_tensor * sub = gf->nodes[i + 2];

    // the attention starts at the CONT of the table or at a CONT, MUL_MAT or SET_ROWS a few nodes before it
    for (int j = i + 3; j < std::min(gf->n_nodes, i + 96); ++j) {
        const ggml_tensor * t = gf->nodes[j];
        const bool ct = t->op == GGML_OP_CONT && t->src[0]->op == GGML_OP_PERMUTE && t->src[0]->src[0] == sub;
        if (t->op != GGML_OP_CONT && t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_SET_ROWS) {
            continue;
        }
        ggml_metal_rel_attn ra;
        if (ggml_metal_rel_attn_match(gf, j, mode, &ra)) {
            return ra.rsub == sub;
        }
        if (ct) {
            break;
        }
    }
    return false;
}

// a dense one-token trellis matmul: the tile kernel, its input rotated into its scratch first
static bool ggml_metal_trellis_pre_ok(const ggml_tensor * t) {
    return t->op == GGML_OP_TRELLIS_MM && t->src[7] == nullptr && t->ne[1] == 1 && t->ne[2] == 1 &&
        t->src[6]->ne[1] == 1 && t->src[6]->ne[2] == 1;
}

// like ggml_metal_fusion_overlap, with the memory a tensor was allocated with (an op's extra included)
static bool ggml_metal_fusion_overlap_alloc(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;
    if (!ba || !bb) {
        return true;
    }

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);
    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    const size_t na = ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(ba), a);
    const size_t nb = ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(bb), b);
    return bid_a.offs <= bid_b.offs ? bid_b.offs - bid_a.offs < na : bid_a.offs - bid_b.offs < nb;
}

// the nodes from i up to the matmul q neither touch its memory nor write what it reads
static bool ggml_metal_trellis_pre_safe(const ggml_cgraph * gf, int i, int j) {
    const ggml_tensor * q = gf->nodes[j];
    for (int k = i; k < j; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        if (ggml_op_is_empty(t->op)) {
            continue;
        }
        if (ggml_metal_fusion_overlap_alloc(t, q)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if ((t->src[s] && ggml_metal_fusion_overlap_alloc(t->src[s], q)) || (q->src[s] && ggml_metal_fusion_overlap_alloc(t, q->src[s]))) {
                return false;
            }
        }
    }
    return true;
}

int ggml_metal_trellis_gate_in_at(const ggml_cgraph * gf, int i, const ggml_tensor ** a, const ggml_tensor ** b) {
    const ggml_tensor * sig = gf->nodes[i];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || i + 2 >= gf->n_nodes) {
        return -1;
    }
    const ggml_tensor * mul = gf->nodes[i + 1];
    if (mul->op != GGML_OP_MUL || (mul->src[0] != sig && mul->src[1] != sig)) {
        return -1;
    }
    const ggml_tensor * x0 = sig->src[0];
    const ggml_tensor * x1 = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    if (x1 == sig || sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || x0->type != GGML_TYPE_F32 || x1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x0) || !ggml_is_contiguous(x1) || !ggml_is_contiguous(mul) ||
        !ggml_are_same_shape(x0, mul) || !ggml_are_same_shape(x1, mul) ||
        ggml_metal_fusion_use_count(gf, sig) != 1 || ((sig->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }

    // the matmul: the next node that is not a view, its input the product or a reshape of it read by nothing else
    int j = i + 2;
    while (j < gf->n_nodes && ggml_op_is_empty(gf->nodes[j]->op)) {
        j++;
    }
    if (j >= gf->n_nodes) {
        return -1;
    }
    const ggml_tensor * t = gf->nodes[j];
    const ggml_tensor * x = t->op == GGML_OP_TRELLIS_MM ? t->src[6] : nullptr;
    if (x && x != mul && x->op == GGML_OP_RESHAPE && x->src[0] == mul && ggml_metal_fusion_use_count(gf, x) == 1 && !(x->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        if (ggml_metal_fusion_use_count(gf, mul) != 1) {
            return -1;
        }
    } else if (x != mul || ggml_metal_fusion_use_count(gf, mul) != 1) {
        return -1;
    }
    if (!ggml_metal_trellis_pre_ok(t) || ggml_nelements(mul) != x->ne[0]) {
        return -1;
    }
    *a = x0;
    *b = x1;
    return j;
}

bool ggml_metal_trellis_gate_in(const ggml_cgraph * gf, int i, const ggml_tensor ** a, const ggml_tensor ** b) {
    for (int k = i - 2; k >= std::max(0, i - 8); --k) {
        if (gf->nodes[k]->op == GGML_OP_UNARY) {
            return ggml_metal_trellis_gate_in_at(gf, k, a, b) == i;
        }
    }
    return false;
}

int ggml_metal_trellis_pre_match(const ggml_cgraph * gf, int i, int i_end, ggml_metal_fusion_mode mode, int * qs) {
    const ggml_tensor * ga;
    const ggml_tensor * gb;
    if (!ggml_metal_trellis_pre_ok(gf->nodes[i]) || ggml_metal_trellis_gate_in(gf, i, &ga, &gb)) {
        return 0;
    }

    // the tensors written from i on
    std::vector<const ggml_tensor *> made = { gf->nodes[i] };

    int n = 0;
    for (int j = i + 1; j < std::min(i_end, gf->n_nodes) && n < GGML_METAL_TRELLIS_PRE_MAX; ++j) {
        const ggml_tensor * t = gf->nodes[j];
        if (t->op == GGML_OP_TRELLIS_MM) {
            const ggml_tensor * ga;
            const ggml_tensor * gb;
            bool ready = ggml_metal_trellis_pre_ok(t) && !ggml_metal_trellis_gate_in(gf, j, &ga, &gb);
            for (int s = 0; s < GGML_MAX_SRC && ready; ++s) {
                ready = !t->src[s] || std::find(made.begin(), made.end(), ggml_metal_fusion_base(t->src[s])) == made.end();
            }
            if (!ready) {
                break;
            }
            if (mode == GGML_METAL_FUSION_STRUCTURAL || ggml_metal_trellis_pre_safe(gf, i, j)) {
                qs[n++] = j;
            }
        }
        if (!ggml_op_is_empty(t->op)) {
            made.push_back(ggml_metal_fusion_base(t));
        }
    }
    return n;
}

// the fusions matched by their own matchers: the raw nodes from i that one spans, 0 if none starts at i
static int ggml_metal_fusion_custom(const ggml_cgraph * gf, int i, ggml_metal_fusion_mode mode, ggml_metal_fusion_id * id) {
    switch (gf->nodes[i]->op) {
        case GGML_OP_TRELLIS_MM:
            {
                ggml_metal_trellis_epi epi;
                if (ggml_metal_trellis_epi_match(gf, i, mode, &epi)) {
                    *id = GGML_METAL_FUSION_TRELLIS_EPI;
                    return epi.n_raw;
                }
            } break;
        case GGML_OP_PAD:
            {
                if (ggml_metal_rel_bias_match(gf, i, mode)) {
                    *id = GGML_METAL_FUSION_REL_BIAS;
                    return 3;
                }
            } break;
        case GGML_OP_UNARY:
            {
                const ggml_tensor * a;
                const ggml_tensor * b;
                if (ggml_metal_trellis_gate_in_at(gf, i, &a, &b) >= 0) {
                    *id = GGML_METAL_FUSION_GATE_IN;
                    return 2;
                }
            } break;
        case GGML_OP_CONT:
        case GGML_OP_CONCAT:
        case GGML_OP_RMS_NORM:
        case GGML_OP_MUL_MAT:
        case GGML_OP_SET_ROWS:
            {
                ggml_metal_rel_attn ra;
                if (ggml_metal_rel_attn_match(gf, i, mode, &ra)) {
                    *id = GGML_METAL_FUSION_REL_ATTN;
                    return ra.n_raw;
                }
                ggml_metal_loop_ctrl lcs[GGML_METAL_LOOP_CTRL_MAX];
                int n_raw = 0;
                if (ggml_metal_loop_ctrl_group_match(gf, i, mode, lcs, &n_raw)) {
                    *id = GGML_METAL_FUSION_LOOP_CTRL;
                    return n_raw;
                }
                ggml_metal_depth_mix dm;
                if (ggml_metal_depth_mix_match(gf, i, mode, &dm)) {
                    *id = GGML_METAL_FUSION_DEPTH_MIX;
                    return dm.n_raw;
                }
            } break;
        default:
            break;
    }
    return 0;
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    // matched by ggml_metal_fusion_custom, not by their op sequence
    { GGML_METAL_FUSION_TRELLIS_EPI, { GGML_OP_TRELLIS_MM }, {}, true, nullptr },
    { GGML_METAL_FUSION_LOOP_CTRL,   { GGML_OP_CONCAT },     {}, true, nullptr },
    { GGML_METAL_FUSION_DEPTH_MIX,   { GGML_OP_CONCAT },     {}, true, nullptr },
    { GGML_METAL_FUSION_REL_ATTN,    { GGML_OP_SOFT_MAX },   {}, true, nullptr },
    { GGML_METAL_FUSION_REL_BIAS,    { GGML_OP_PAD },        {}, true, nullptr },
    { GGML_METAL_FUSION_GATE_IN,     { GGML_OP_UNARY },      {}, true, nullptr },
};

static const ggml_metal_fusion * ggml_metal_fusion_find(ggml_metal_fusion_id id) {
    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        if (fusion.id == id) {
            return &fusion;
        }
    }
    return nullptr;
}

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    // the main kernels of matmuls issued early must not share memory with anything the nodes before them touch
    std::vector<int> pre;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op != GGML_OP_TRELLIS_MM || std::find(pre.begin(), pre.end(), i) != pre.end()) {
            continue;
        }
        int qs[GGML_METAL_TRELLIS_PRE_MAX];
        const int n = ggml_metal_trellis_pre_match(gf, i, gf->n_nodes, GGML_METAL_FUSION_STRUCTURAL, qs);
        if (n == 0) {
            continue;
        }
        pre.insert(pre.end(), qs, qs + n);
        ggml_tensor * last = gf->nodes[qs[n - 1]];
        for (int k = i; k < qs[n - 1]; ++k) {
            ggml_tensor * t = gf->nodes[k];
            if (ggml_op_is_empty(t->op)) {
                continue;
            }
            add_alloc_dep(user_data, t, last);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (t->src[s]) {
                    add_alloc_dep(user_data, t->src[s], last);
                }
            }
        }
    }

    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_metal_fusion_id id;
        if (const int n_raw = ggml_metal_fusion_custom(gf, i, GGML_METAL_FUSION_STRUCTURAL, &id)) {
            ggml_tensor * last = gf->nodes[i + n_raw - 1];
            const ggml_tensor * ga;
            const ggml_tensor * gb;
            if (id == GGML_METAL_FUSION_GATE_IN) {
                ggml_tensor * t = gf->nodes[ggml_metal_trellis_gate_in_at(gf, i, &ga, &gb)];
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(ga), t);
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(gb), t);
            }
            ggml_metal_rel_attn ra;
            if (id == GGML_METAL_FUSION_REL_ATTN && ggml_metal_rel_attn_match(gf, i, GGML_METAL_FUSION_STRUCTURAL, &ra) && ra.rw) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(ra.rr), last);
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(ra.rs), last);
            }
            for (int j = i; j < i + n_raw; ++j) {
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (gf->nodes[j]->src[s]) {
                        add_alloc_dep(user_data, gf->nodes[j]->src[s], last);
                    }
                }
            }
            i += n_raw - 1;
            continue;
        }

        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_count_id(ggml_metal_fusion_info * finfo, ggml_metal_fusion_id id) {
    ggml_metal_fusion_info_count_fusion(finfo, ggml_metal_fusion_find(id));
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    // a fusion with its own matcher, whose nodes need not be a chain of one input each
    {
        const int i0 = node_idxs[idx];
        ggml_metal_fusion_id id;
        if (const int n_raw = ggml_metal_fusion_custom(gf, i0, mode, &id)) {
            int n = 1;
            while (idx + n < n_idxs && node_idxs[idx + n] < i0 + n_raw) {
                n++;
            }
            *n_out = n;
            return ggml_metal_fusion_find(id);
        }
    }

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_split(const ggml_cgraph * gf, int i, int target) {
    int need = 0;
    while (i < gf->n_nodes && (i < target || i < need)) {
        if (gf->nodes[i]->op == GGML_OP_TRELLIS_MM) {
            int qs[GGML_METAL_TRELLIS_PRE_MAX];
            if (const int n = ggml_metal_trellis_pre_match(gf, i, gf->n_nodes, GGML_METAL_FUSION_STRUCTURAL, qs)) {
                need = std::max(need, qs[n - 1] + 1);
            }
        }
        i += ggml_metal_fusion_max(gf, i);
    }
    return std::min(i, gf->n_nodes);
}

int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    ggml_metal_fusion_id id;
    if (const int n_raw = ggml_metal_fusion_custom(gf, idx, GGML_METAL_FUSION_STRUCTURAL, &id)) {
        return n_raw;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }
        // a fusion with its own matcher spans more raw nodes than its non-empty ones: it starts a group of its own
        if (fusion->id == GGML_METAL_FUSION_TRELLIS_EPI || fusion->id == GGML_METAL_FUSION_LOOP_CTRL ||
            fusion->id == GGML_METAL_FUSION_DEPTH_MIX || fusion->id == GGML_METAL_FUSION_REL_ATTN ||
            fusion->id == GGML_METAL_FUSION_REL_BIAS || fusion->id == GGML_METAL_FUSION_GATE_IN) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
