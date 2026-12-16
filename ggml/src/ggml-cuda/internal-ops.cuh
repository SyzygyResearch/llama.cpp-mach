#include "common.cuh"

#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    static constexpr int n_fill_streams    = 3;
    static constexpr int book_stream       = n_fill_streams;
    static constexpr int projection_stream = book_stream + 1;

    cudaStream_t streams[projection_stream + 1] = {};
    cudaEvent_t  event = nullptr;

    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the book stream

    const ggml_tensor * projection = nullptr; // join at this member of a dense trellis group

    ~ggml_cuda_internal_async();
};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Start an independent projection after its input rotation on the current stream.
cudaStream_t ggml_cuda_internal_async_projection(ggml_backend_cuda_context & ctx, const ggml_tensor * member);
#endif

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// true if a pending side op must join before this node
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);
