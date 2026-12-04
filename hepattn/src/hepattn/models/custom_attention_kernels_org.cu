// CUDA kernels for custom_attention.py (see the module docstring there for the design).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <optional>
#include <vector>

namespace {

constexpr int kThreads = 128;
constexpr float kLog2e = 1.4426950408889634f;

struct Str { long long b, h, n, d; };

template <typename T>
struct Args {
  const T* q; const T* k; const T* v; const T* dout;   // q/k/v: arbitrary strides; dout: contiguous (B,H,Q,DH)
  T* out; T* dq; T* dk; T* dv;                          // contiguous (B,H,N,DH)
  const float* lse;                                     // (B,H,Q), log2 domain
  const float* delta;                                   // (B,H,Q), rowsum(dout * out)
  float* lse_out;
  Str qs, ks, vs;
  const bool* mask; long long mb, mq, mk;               // (B,Q,K) view with arbitrary strides
  const bool* q_valid;                                  // (B,Q) contiguous
  const bool* kv_valid;                                 // (B,K) contiguous
  int B, H, Q, K;
  float scale;
};

template <typename T>
__device__ __forceinline__ float ld(const T* p) { return static_cast<float>(*p); }

template <typename T>
__device__ __forceinline__ bool visible(const Args<T>& a, int b, int i, int j) {
  if (a.q_valid && !a.q_valid[(long long)b * a.Q + i]) return false;
  if (a.kv_valid && !a.kv_valid[(long long)b * a.K + j]) return false;
  if (a.mask && !a.mask[b * a.mb + (long long)i * a.mq + (long long)j * a.mk]) return false;
  return true;
}

template <int S>
__device__ __forceinline__ float warp_sum(float x) {
  if constexpr (S > 1) {
#pragma unroll
    for (int o = S / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  }
  return x;
}

// ----------------------------------------------------------------------------------------------
// forward: owner = query row (b, h, i); lanes stride over keys j
// ----------------------------------------------------------------------------------------------
template <typename T, int DH, int S>
__global__ void __launch_bounds__(kThreads) fwd_kernel(Args<T> a) {
  const long long tid = (long long)blockIdx.x * kThreads + threadIdx.x;
  const long long row = tid / S;                       // (b*H + h)*Q + i
  const int lane = (int)(tid % S);
  if (row >= (long long)a.B * a.H * a.Q) return;       // whole warps leave together when S == 32
  const int i = (int)(row % a.Q);
  const long long bh = row / a.Q;
  const int h = (int)(bh % a.H), b = (int)(bh / a.H);
  const float s2 = a.scale * kLog2e;                   // work in the log2 domain -> exp2f

  float qr[DH];
  const T* qp = a.q + b * a.qs.b + h * a.qs.h + (long long)i * a.qs.n;
#pragma unroll
  for (int d = 0; d < DH; ++d) qr[d] = ld(qp + d * a.qs.d) * s2;

  float m = -INFINITY, l = 0.f, acc[DH];
#pragma unroll
  for (int d = 0; d < DH; ++d) acc[d] = 0.f;

  const T* kp = a.k + b * a.ks.b + h * a.ks.h;
  const T* vp = a.v + b * a.vs.b + h * a.vs.h;
  const bool row_ok = !a.q_valid || a.q_valid[(long long)b * a.Q + i];

  for (int j = lane; row_ok && j < a.K; j += S) {
    if (!visible(a, b, i, j)) continue;
    const T* kj = kp + (long long)j * a.ks.n;
    float s = 0.f;
#pragma unroll
    for (int d = 0; d < DH; ++d) s += qr[d] * ld(kj + d * a.ks.d);
    const float mn = fmaxf(m, s);
    const float alpha = exp2f(m - mn);                 // m = -inf -> 0
    const float p = exp2f(s - mn);
    l = l * alpha + p;
    const T* vj = vp + (long long)j * a.vs.n;
#pragma unroll
    for (int d = 0; d < DH; ++d) acc[d] = acc[d] * alpha + p * ld(vj + d * a.vs.d);
    m = mn;
  }

  if constexpr (S > 1) {                               // merge the per-lane (m, l, acc)
    float mg = m;
#pragma unroll
    for (int o = S / 2; o > 0; o >>= 1) mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, o));
    const float sc = (m == -INFINITY) ? 0.f : exp2f(m - mg);
    l *= sc;
#pragma unroll
    for (int d = 0; d < DH; ++d) acc[d] *= sc;
    m = mg;
  }
  l = warp_sum<S>(l);
#pragma unroll
  for (int d = 0; d < DH; ++d) acc[d] = warp_sum<S>(acc[d]);

  if (lane == 0) {
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int d = 0; d < DH; ++d) a.out[row * DH + d] = static_cast<T>(acc[d] * inv);
    a.lse_out[row] = l > 0.f ? m + log2f(l) : -INFINITY;
  }
}

// ----------------------------------------------------------------------------------------------
// backward dQ: owner = query row; lanes stride over keys
//   P = exp2(s2 - lse), dS = P * (dO.V - delta), dQ = scale * sum_j dS * K_j
// ----------------------------------------------------------------------------------------------
template <typename T, int DH, int S>
__global__ void __launch_bounds__(kThreads) dq_kernel(Args<T> a) {
  const long long tid = (long long)blockIdx.x * kThreads + threadIdx.x;
  const long long row = tid / S;
  const int lane = (int)(tid % S);
  if (row >= (long long)a.B * a.H * a.Q) return;
  const int i = (int)(row % a.Q);
  const long long bh = row / a.Q;
  const int h = (int)(bh % a.H), b = (int)(bh / a.H);
  const float s2 = a.scale * kLog2e;

  const float lse = a.lse[row], delta = a.delta[row];
  float qr[DH], dor[DH], acc[DH];
  const T* qp = a.q + b * a.qs.b + h * a.qs.h + (long long)i * a.qs.n;
#pragma unroll
  for (int d = 0; d < DH; ++d) {
    qr[d] = ld(qp + d * a.qs.d) * s2;
    dor[d] = ld(a.dout + row * DH + d);
    acc[d] = 0.f;
  }

  const T* kp = a.k + b * a.ks.b + h * a.ks.h;
  const T* vp = a.v + b * a.vs.b + h * a.vs.h;
  const bool row_ok = lse > -INFINITY;                 // rows with no visible key contribute nothing

  for (int j = lane; row_ok && j < a.K; j += S) {
    if (!visible(a, b, i, j)) continue;
    const T* kj = kp + (long long)j * a.ks.n;
    const T* vj = vp + (long long)j * a.vs.n;
    float kr[DH], s = 0.f, dp = 0.f;
#pragma unroll
    for (int d = 0; d < DH; ++d) {
      kr[d] = ld(kj + d * a.ks.d);
      s += qr[d] * kr[d];
      dp += dor[d] * ld(vj + d * a.vs.d);
    }
    const float ds = exp2f(s - lse) * (dp - delta);
#pragma unroll
    for (int d = 0; d < DH; ++d) acc[d] += ds * kr[d];
  }

#pragma unroll
  for (int d = 0; d < DH; ++d) acc[d] = warp_sum<S>(acc[d]);
  if (lane == 0) {
#pragma unroll
    for (int d = 0; d < DH; ++d) a.dq[row * DH + d] = static_cast<T>(acc[d] * a.scale);
  }
}

// ----------------------------------------------------------------------------------------------
// backward dK / dV: owner = key row (b, h, j); lanes stride over queries i
//   dV_j = sum_i P_ij dO_i,   dK_j = scale * sum_i dS_ij Q_i
// ----------------------------------------------------------------------------------------------
template <typename T, int DH, int S>
__global__ void __launch_bounds__(kThreads) dkv_kernel(Args<T> a) {
  const long long tid = (long long)blockIdx.x * kThreads + threadIdx.x;
  const long long row = tid / S;                       // (b*H + h)*K + j
  const int lane = (int)(tid % S);
  if (row >= (long long)a.B * a.H * a.K) return;
  const int j = (int)(row % a.K);
  const long long bh = row / a.K;
  const int h = (int)(bh % a.H), b = (int)(bh / a.H);
  const float s2 = a.scale * kLog2e;

  float kr[DH], vr[DH], dk[DH], dv[DH];
  const T* kj = a.k + b * a.ks.b + h * a.ks.h + (long long)j * a.ks.n;
  const T* vj = a.v + b * a.vs.b + h * a.vs.h + (long long)j * a.vs.n;
#pragma unroll
  for (int d = 0; d < DH; ++d) {
    kr[d] = ld(kj + d * a.ks.d);
    vr[d] = ld(vj + d * a.vs.d);
    dk[d] = 0.f;
    dv[d] = 0.f;
  }

  const T* qbase = a.q + b * a.qs.b + h * a.qs.h;
  const bool col_ok = !a.kv_valid || a.kv_valid[(long long)b * a.K + j];

  for (int i = lane; col_ok && i < a.Q; i += S) {
    if (!visible(a, b, i, j)) continue;
    const long long qrow = bh * a.Q + i;               // index into lse / delta / dout rows
    const float lse = a.lse[qrow];
    if (!(lse > -INFINITY)) continue;                  // that query row saw nothing
    const T* qi = qbase + (long long)i * a.qs.n;
    float qv[DH], dov[DH], s = 0.f, dp = 0.f;
#pragma unroll
    for (int d = 0; d < DH; ++d) {
      qv[d] = ld(qi + d * a.qs.d);
      dov[d] = ld(a.dout + qrow * DH + d);
      s += qv[d] * kr[d];
      dp += dov[d] * vr[d];
    }
    const float p = exp2f(s * s2 - lse);
    const float ds = p * (dp - a.delta[qrow]);
#pragma unroll
    for (int d = 0; d < DH; ++d) {
      dv[d] += p * dov[d];
      dk[d] += ds * qv[d];
    }
  }

#pragma unroll
  for (int d = 0; d < DH; ++d) {
    dk[d] = warp_sum<S>(dk[d]);
    dv[d] = warp_sum<S>(dv[d]);
  }
  if (lane == 0) {
#pragma unroll
    for (int d = 0; d < DH; ++d) {
      a.dk[row * DH + d] = static_cast<T>(dk[d] * a.scale);
      a.dv[row * DH + d] = static_cast<T>(dv[d]);
    }
  }
}

// ----------------------------------------------------------------------------------------------
// host side
// ----------------------------------------------------------------------------------------------
enum Kind { kFwd = 0, kDq = 1, kDkv = 2 };

template <typename T, int DH, int S>
void launch(Kind kind, const Args<T>& a, long long rows, cudaStream_t st) {
  if (rows == 0) return;
  const long long blocks = (rows * S + kThreads - 1) / kThreads;
  if (kind == kFwd) fwd_kernel<T, DH, S><<<(unsigned)blocks, kThreads, 0, st>>>(a);
  else if (kind == kDq) dq_kernel<T, DH, S><<<(unsigned)blocks, kThreads, 0, st>>>(a);
  else dkv_kernel<T, DH, S><<<(unsigned)blocks, kThreads, 0, st>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, int DH>
void pick_split(Kind kind, const Args<T>& a, long long rows, int split, cudaStream_t st) {
  if (split == 1) launch<T, DH, 1>(kind, a, rows, st);
  else launch<T, DH, 32>(kind, a, rows, st);
}

template <typename T>
void dispatch(Kind kind, const Args<T>& a, int dh, long long rows, int split, cudaStream_t st) {
  switch (dh) {
    case 4: pick_split<T, 4>(kind, a, rows, split, st); break;
    case 8: pick_split<T, 8>(kind, a, rows, split, st); break;
    case 16: pick_split<T, 16>(kind, a, rows, split, st); break;
    case 32: pick_split<T, 32>(kind, a, rows, split, st); break;
    default: TORCH_CHECK(false, "custom attention: unsupported head dim ", dh);
  }
}

int choose_split(long long rows, int64_t split) {
  TORCH_CHECK(split == 0 || split == 1 || split == 32, "split must be 0 (auto), 1 or 32");
  if (split != 0) return (int)split;
  return rows >= 65536 ? 1 : 32;   // plenty of owners -> one thread each, else one warp each
}

void check_inputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                  const std::optional<at::Tensor>& mask, const std::optional<at::Tensor>& q_valid,
                  const std::optional<at::Tensor>& kv_valid) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k, v must be CUDA tensors");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4, "q, k, v must be (B, H, N, Dh)");
  TORCH_CHECK(k.sizes() == v.sizes(), "k and v must have the same shape");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1) && q.size(3) == k.size(3), "q/k shape mismatch");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(), "q, k, v dtype mismatch");
  const int64_t B = q.size(0), Q = q.size(2), K = k.size(2);
  if (mask) {
    TORCH_CHECK(mask->scalar_type() == at::kBool && mask->is_cuda(), "mask must be a CUDA bool tensor");
    TORCH_CHECK(mask->dim() == 3 && mask->size(0) == B && mask->size(1) == Q && mask->size(2) == K, "mask must be (B, Q, K)");
  }
  if (q_valid) {
    TORCH_CHECK(q_valid->scalar_type() == at::kBool && q_valid->is_contiguous() && q_valid->numel() == B * Q, "q_valid must be contiguous bool (B, Q)");
  }
  if (kv_valid) {
    TORCH_CHECK(kv_valid->scalar_type() == at::kBool && kv_valid->is_contiguous() && kv_valid->numel() == B * K, "kv_valid must be contiguous bool (B, K)");
  }
}

template <typename T>
Args<T> make_args(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                  const std::optional<at::Tensor>& mask, const std::optional<at::Tensor>& q_valid,
                  const std::optional<at::Tensor>& kv_valid, double scale) {
  Args<T> a{};
  a.q = q.data_ptr<T>(); a.k = k.data_ptr<T>(); a.v = v.data_ptr<T>();
  a.qs = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
  a.ks = {k.stride(0), k.stride(1), k.stride(2), k.stride(3)};
  a.vs = {v.stride(0), v.stride(1), v.stride(2), v.stride(3)};
  if (mask) {
    a.mask = mask->data_ptr<bool>();
    a.mb = mask->stride(0); a.mq = mask->stride(1); a.mk = mask->stride(2);
  }
  a.q_valid = q_valid ? q_valid->data_ptr<bool>() : nullptr;
  a.kv_valid = kv_valid ? kv_valid->data_ptr<bool>() : nullptr;
  a.B = (int)q.size(0); a.H = (int)q.size(1); a.Q = (int)q.size(2); a.K = (int)k.size(2);
  a.scale = (float)scale;
  return a;
}

template <typename T>
void fwd_impl(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
              const std::optional<at::Tensor>& mask, const std::optional<at::Tensor>& q_valid,
              const std::optional<at::Tensor>& kv_valid, double scale, int64_t split,
              at::Tensor& out, at::Tensor& lse) {
  Args<T> a = make_args<T>(q, k, v, mask, q_valid, kv_valid, scale);
  a.out = out.data_ptr<T>();
  a.lse_out = lse.data_ptr<float>();
  const long long rows = (long long)a.B * a.H * a.Q;
  dispatch<T>(kFwd, a, (int)q.size(3), rows, choose_split(rows, split), at::cuda::getCurrentCUDAStream());
}

template <typename T>
void bwd_impl(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& dout,
              const at::Tensor& lse, const at::Tensor& delta,
              const std::optional<at::Tensor>& mask, const std::optional<at::Tensor>& q_valid,
              const std::optional<at::Tensor>& kv_valid, double scale, int64_t split,
              at::Tensor& dq, at::Tensor& dk, at::Tensor& dv) {
  Args<T> a = make_args<T>(q, k, v, mask, q_valid, kv_valid, scale);
  a.dout = dout.data_ptr<T>();
  a.lse = lse.data_ptr<float>();
  a.delta = delta.data_ptr<float>();
  a.dq = dq.data_ptr<T>(); a.dk = dk.data_ptr<T>(); a.dv = dv.data_ptr<T>();
  const int dh = (int)q.size(3);
  auto st = at::cuda::getCurrentCUDAStream();
  const long long q_rows = (long long)a.B * a.H * a.Q, k_rows = (long long)a.B * a.H * a.K;
  dispatch<T>(kDq, a, dh, q_rows, choose_split(q_rows, split), st);
  dispatch<T>(kDkv, a, dh, k_rows, choose_split(k_rows, split), st);
}

}  // namespace

std::vector<at::Tensor> attn_fwd(
    at::Tensor q, at::Tensor k, at::Tensor v,
    std::optional<at::Tensor> mask, std::optional<at::Tensor> q_valid, std::optional<at::Tensor> kv_valid,
    double scale, int64_t split) {
  check_inputs(q, k, v, mask, q_valid, kv_valid);
  c10::cuda::CUDAGuard guard(q.device());
  at::Tensor out = at::empty(q.sizes(), q.options());
  at::Tensor lse = at::empty({q.size(0), q.size(1), q.size(2)}, q.options().dtype(at::kFloat));
  switch (q.scalar_type()) {
    case at::kFloat: fwd_impl<float>(q, k, v, mask, q_valid, kv_valid, scale, split, out, lse); break;
    case at::kHalf: fwd_impl<at::Half>(q, k, v, mask, q_valid, kv_valid, scale, split, out, lse); break;
    case at::kBFloat16: fwd_impl<at::BFloat16>(q, k, v, mask, q_valid, kv_valid, scale, split, out, lse); break;
    default: TORCH_CHECK(false, "custom attention supports float32 / float16 / bfloat16 only");
  }
  return {out, lse};
}

std::vector<at::Tensor> attn_bwd(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor dout, at::Tensor lse, at::Tensor delta,
    std::optional<at::Tensor> mask, std::optional<at::Tensor> q_valid, std::optional<at::Tensor> kv_valid,
    double scale, int64_t split) {
  check_inputs(q, k, v, mask, q_valid, kv_valid);
  TORCH_CHECK(dout.is_contiguous() && dout.sizes() == q.sizes() && dout.scalar_type() == q.scalar_type(), "bad dout");
  TORCH_CHECK(lse.is_contiguous() && delta.is_contiguous(), "lse / delta must be contiguous");
  c10::cuda::CUDAGuard guard(q.device());
  at::Tensor dq = at::empty(q.sizes(), q.options());
  at::Tensor dk = at::empty(k.sizes(), k.options());
  at::Tensor dv = at::empty(v.sizes(), v.options());
  switch (q.scalar_type()) {
    case at::kFloat: bwd_impl<float>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, scale, split, dq, dk, dv); break;
    case at::kHalf: bwd_impl<at::Half>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, scale, split, dq, dk, dv); break;
    case at::kBFloat16: bwd_impl<at::BFloat16>(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, scale, split, dq, dk, dv); break;
    default: TORCH_CHECK(false, "custom attention supports float32 / float16 / bfloat16 only");
  }
  return {dq, dk, dv};
}
