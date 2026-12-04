// Python bindings for custom_attention_host.cu (kernel in custom_attention_kernels.cuh)
#include <torch/extension.h>
#include <optional>
#include <vector>

std::vector<at::Tensor> attn_fwd(
    at::Tensor q, at::Tensor k, at::Tensor v,
    std::optional<at::Tensor> mask, std::optional<at::Tensor> q_valid, std::optional<at::Tensor> kv_valid,
    double scale, int64_t split);

std::vector<at::Tensor> attn_bwd(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor dout, at::Tensor lse, at::Tensor delta,
    std::optional<at::Tensor> mask, std::optional<at::Tensor> q_valid, std::optional<at::Tensor> kv_valid,
    double scale, int64_t split);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attn_fwd", &attn_fwd, "custom attention forward");
  m.def("attn_bwd", &attn_bwd, "custom attention backward");
}
