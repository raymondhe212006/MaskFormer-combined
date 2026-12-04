// Host-side launcher for the kernel in custom_attention_kernels.cuh (see custom_attention.py).
// No input checks (q_valid / kv_valid must be contiguous, custom_attention.py does that): q/k/v are CUDA (B, H, N, Dh) tensors of one dtype, head dim in {4, 8, 16, 32}.
#include "custom_attention_kernels.cuh"

using namespace std;
using namespace at;

constexpr int kThreads = 128;

template <typename T, int DH>
vector<Tensor> forward(Tensor q, Tensor k, Tensor v,
                            optional<Tensor> mask, optional<Tensor> q_valid,
                            optional<Tensor> kv_valid, float scale) {
  int B = q.size(0);
  int H = q.size(1);
  int Q = q.size(2);
  int K = k.size(2);

  Tensor out = empty(q.sizes(), q.options());
  Tensor lse = empty({B, H, Q}, q.options().dtype(kFloat));

  Strides qs = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
  Strides ks = {k.stride(0), k.stride(1), k.stride(2), k.stride(3)};
  Strides vs = {v.stride(0), v.stride(1), v.stride(2), v.stride(3)};

  // non mask allowed
  bool* mask_ptr = nullptr;
  MaskStrides ms = {0, 0, 0};
  if (mask.has_value()) {
    mask_ptr = mask->data_ptr<bool>();
    ms = {mask->stride(0), mask->stride(1), mask->stride(2)};
  }

  bool* qv_ptr = nullptr;
  bool* kv_ptr = nullptr;
  if (q_valid.has_value()) {
    qv_ptr = q_valid->data_ptr<bool>();
  }
  if (kv_valid.has_value()) {
    kv_ptr = kv_valid->data_ptr<bool>();
  }

  dim3 grid((Q + kThreads - 1) / kThreads, H, B);
  attention_forward<T, DH><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ms, Q, K, H, scale, out.data_ptr<T>(), lse.data_ptr<float>());

  return {out, lse};
}

template <typename T>
vector<Tensor> forward_dh(Tensor q, Tensor k, Tensor v,
                               optional<Tensor> mask, optional<Tensor> q_valid,
                               optional<Tensor> kv_valid, float scale) {
  int dh = q.size(3);
  if (dh == 4)  return forward<T, 4>(q, k, v, mask, q_valid, kv_valid, scale);
  if (dh == 8)  return forward<T, 8>(q, k, v, mask, q_valid, kv_valid, scale);
  if (dh == 16) return forward<T, 16>(q, k, v, mask, q_valid, kv_valid, scale);
  return forward<T, 32>(q, k, v, mask, q_valid, kv_valid, scale);
}

// Returns {out (q.dtype), lse (B, H, Q) float32, log2 domain}. `split` is unused (kept for the python signature).
vector<Tensor> attn_fwd(
    Tensor q, Tensor k, Tensor v,
    optional<Tensor> mask, optional<Tensor> q_valid, optional<Tensor> kv_valid,
    double scale, int64_t /*split*/) {
  c10::cuda::CUDAGuard guard(q.device());
  float s = scale;
  if (q.scalar_type() == kFloat) return forward_dh<float>(q, k, v, mask, q_valid, kv_valid, s);
  if (q.scalar_type() == kHalf)  return forward_dh<Half>(q, k, v, mask, q_valid, kv_valid, s);
  return forward_dh<BFloat16>(q, k, v, mask, q_valid, kv_valid, s);
}

template <typename T, int DH>
vector<Tensor> backward(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse, Tensor delta,
                   optional<Tensor> mask, optional<Tensor> q_valid,
                   optional<Tensor> kv_valid, float scale) {
  int B = q.size(0);
  int H = q.size(1);
  int Q = q.size(2);
  int K = k.size(2);

  Tensor dq = empty(q.sizes(), q.options());
  Tensor dk = empty(k.sizes(), k.options());
  Tensor dv = empty(v.sizes(), v.options());

  Strides qs = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
  Strides ks = {k.stride(0), k.stride(1), k.stride(2), k.stride(3)};
  Strides vs = {v.stride(0), v.stride(1), v.stride(2), v.stride(3)};
  Strides ds = {dout.stride(0), dout.stride(1), dout.stride(2), dout.stride(3)};

  bool* mask_ptr = nullptr;
  MaskStrides ms = {0, 0, 0};
  if (mask.has_value()) {
    mask_ptr = mask->data_ptr<bool>();
    ms = {mask->stride(0), mask->stride(1), mask->stride(2)};
  }

  bool* qv_ptr = nullptr;
  bool* kv_ptr = nullptr;
  if (q_valid.has_value()) {
    qv_ptr = q_valid->data_ptr<bool>();
  }
  if (kv_valid.has_value()) {
    kv_ptr = kv_valid->data_ptr<bool>();
  }

  // lse and delta are (B, H, Q) float32 contiguous
  dim3 grid((Q + kThreads - 1) / kThreads, H, B);
  attention_backward_dq<T, DH><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), dout.data_ptr<T>(),
      delta.data_ptr<float>(), lse.data_ptr<float>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ds, ms, Q, K, H, scale, dq.data_ptr<T>());

  // dk / dv: one thread per key
  dim3 grid_kv((K + kThreads - 1) / kThreads, H, B);
  attention_backward_dkv<T, DH><<<grid_kv, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), dout.data_ptr<T>(),
      delta.data_ptr<float>(), lse.data_ptr<float>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ds, ms, Q, K, H, scale, dk.data_ptr<T>(), dv.data_ptr<T>());

  return {dq, dk, dv};
}

template <typename T>
vector<Tensor> backward_dh(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse, Tensor delta,
                      optional<Tensor> mask, optional<Tensor> q_valid,
                      optional<Tensor> kv_valid, float scale) {
  int dh = q.size(3);
  if (dh == 4)  return backward<T, 4>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, scale);
  if (dh == 8)  return backward<T, 8>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, scale);
  if (dh == 16) return backward<T, 16>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, scale);
  return backward<T, 32>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, scale);
}

// dout: (B, H, Q, Dh) any strides; lse: forward's (B, H, Q) float32 (log2 domain);
// delta: (B, H, Q) float32 = sum_d(out * dout). Returns {dq, dk, dv}, contiguous, in q.dtype.
// `split` is unused (kept for the python signature).
vector<Tensor> attn_bwd(
    Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse, Tensor delta,
    optional<Tensor> mask, optional<Tensor> q_valid, optional<Tensor> kv_valid,
    double scale, int64_t /*split*/) {
  c10::cuda::CUDAGuard guard(q.device());
  float s = scale;
  if (q.scalar_type() == kFloat) return backward_dh<float>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, s);
  if (q.scalar_type() == kHalf)  return backward_dh<Half>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, s);
  return backward_dh<BFloat16>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, s);
}
