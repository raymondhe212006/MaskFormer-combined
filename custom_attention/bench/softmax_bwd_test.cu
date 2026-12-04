// Standalone test harness: attention_backward_softmax_slow vs attention_backward_softmax.
// Both compute out[b,h,row] = sum_d A[b,h,row,d] * dA[b,h,row,d]  (the "D" term of the softmax backward).
#include <torch/extension.h>
#include "custom_attention_kernels.cuh"

constexpr int kThreads = 256;

template <typename T, int DH>
void launch(bool fast, torch::Tensor A, torch::Tensor dA, torch::Tensor out) {
  int B = A.size(0), H = A.size(1), Q = A.size(2);
  Strides ds{dA.stride(0), dA.stride(1), dA.stride(2), dA.stride(3)};
  auto stream = at::cuda::getCurrentCUDAStream();
  T* a = reinterpret_cast<T*>(A.data_ptr());
  T* da = reinterpret_cast<T*>(dA.data_ptr());
  if (fast) {
    int rows_per_block = kThreads / get_group_size(DH);
    dim3 grid((Q + rows_per_block - 1) / rows_per_block, H, B);
    attention_backward_softmax<T, DH><<<grid, kThreads, 0, stream>>>(a, da, ds, Q, H, out.data_ptr<float>());
  } else {
    dim3 grid((Q + kThreads - 1) / kThreads, H, B);
    attention_backward_softmax_slow<T, DH><<<grid, kThreads, 0, stream>>>(a, da, ds, Q, H, out.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void dispatch_dh(bool fast, torch::Tensor A, torch::Tensor dA, torch::Tensor out) {
  switch (A.size(3)) {
    case 4: launch<T, 4>(fast, A, dA, out); break;
    case 8: launch<T, 8>(fast, A, dA, out); break;
    case 16: launch<T, 16>(fast, A, dA, out); break;
    case 32: launch<T, 32>(fast, A, dA, out); break;
    default: TORCH_CHECK(false, "head_dim must be 4, 8, 16 or 32");
  }
}

// A: (B,H,Q,Dh) contiguous; dA: (B,H,Q,Dh) any strides; out: (B,H,Q) float32 contiguous
void run(bool fast, torch::Tensor A, torch::Tensor dA, torch::Tensor out) {
  TORCH_CHECK(A.is_contiguous() && out.is_contiguous() && out.scalar_type() == at::kFloat);
  if (A.scalar_type() == at::kFloat) dispatch_dh<float>(fast, A, dA, out);
  else if (A.scalar_type() == at::kBFloat16) dispatch_dh<at::BFloat16>(fast, A, dA, out);
  else TORCH_CHECK(false, "float32 or bfloat16 only");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
