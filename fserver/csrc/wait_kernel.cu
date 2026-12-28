#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda/atomic>
#include "doorbell.h"

namespace {
using Signal = cuda::atomic_ref<int64_t, cuda::thread_scope_system>;

__global__ void post_request(Doorbell* slot, int64_t* descriptor,
                             const int64_t* request, int width) {
  const auto seq = Signal(slot->posted).load(cuda::memory_order_relaxed);
  if (slot->protocol_error || seq != slot->consumed) {
    slot->protocol_error = 1;
    return;
  }
  for (int i = 0; i < width; ++i) descriptor[i] = request[i];
  Signal(slot->posted).store(seq + 1, cuda::memory_order_release);
}

__device__ uint64_t timer_ns() {
  uint64_t now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  return now;
}

__global__ void await_response(Doorbell* slot, uint64_t timeout_ns) {
  const auto seq = Signal(slot->posted).load(cuda::memory_order_relaxed);
  if (seq == slot->consumed) {
    slot->protocol_error = 2;
    return;
  }
  const auto start = timer_ns();
  while (Signal(slot->completed).load(cuda::memory_order_acquire) != seq) {
    // Never allow downstream kernels to reuse buffers still owned by the NIC.
    if (timer_ns() - start > timeout_ns) asm volatile("trap;");
    __nanosleep(512);
  }
  slot->consumed = seq;
}
}  // namespace

void post_doorbell(Doorbell* slot, int64_t* descriptor, const int64_t* request,
                   int width, cudaStream_t stream) {
  post_request<<<1, 1, 0, stream>>>(slot, descriptor, request, width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void await_doorbell(Doorbell* slot, uint64_t timeout_ns, cudaStream_t stream) {
  await_response<<<1, 1, 0, stream>>>(slot, timeout_ns);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#include <cuda.h>
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__global__ void write_flag_kernel(int64_t* flag, int64_t* seq) {
  int64_t seq_value = seq[0];
  if (threadIdx.x == 0) {
    flag[0] = seq_value;
    // 写入后执行 system fence，确保写入对所有线程和 CPU 可见
  }
  __threadfence_system();
}

__global__ void wait_flag_kernel(int64_t* flag, int64_t* seq) {
  if (threadIdx.x == 0) {
    // Mark pointer volatile so we reload host-written values each iteration.
    volatile int64_t* flag_ptr = flag, *seq_ptr = seq;
    int64_t flag_value = flag_ptr[0];
    int64_t seq_value = seq_ptr[0];
    while (flag_value < seq_value) {
      __nanosleep(128);
      flag_value = flag_ptr[0];
    }
  }
}

__global__ void seq_add_one_kernel(int64_t* seq) {
  if (threadIdx.x == 0) {
    seq[0]++;
  }
  __threadfence_system();
}

static void check_cuda(cudaError_t err, const char* msg) {
  TORCH_CHECK(err == cudaSuccess, msg, ": ", cudaGetErrorString(err));
}

torch::Tensor map_pinned_tensor(torch::Tensor tensor, int64_t device_index) {
  TORCH_CHECK(tensor.is_pinned(), "tensor must be pinned");
  void* host_ptr = tensor.data_ptr();
  void* device_ptr = nullptr;
  check_cuda(cudaHostGetDevicePointer(&device_ptr, host_ptr, 0),
             "cudaHostGetDevicePointer failed");
  auto options = tensor.options().device(torch::kCUDA, device_index);
  auto sizes = tensor.sizes();
  auto strides = tensor.strides();
  return torch::from_blob(device_ptr, sizes, strides, [](void*){}, options);
}

void write_flag(torch::Tensor flag, torch::Tensor seq) {
  TORCH_CHECK(flag.is_cuda(), "flag must be a CUDA tensor");
  auto stream = at::cuda::getCurrentCUDAStream(flag.device().index());
  write_flag_kernel<<<1, 1, 0, stream>>>(flag.data_ptr<int64_t>(), seq.data_ptr<int64_t>());
  check_cuda(cudaGetLastError(), "write_flag_kernel launch failed");
}

void wait_flag(torch::Tensor flag, torch::Tensor seq) {
  TORCH_CHECK(flag.is_cuda(), "flag must be a CUDA tensor");
  auto stream = at::cuda::getCurrentCUDAStream(flag.device().index());
  wait_flag_kernel<<<1, 1, 0, stream>>>(flag.data_ptr<int64_t>(), seq.data_ptr<int64_t>());
  check_cuda(cudaGetLastError(), "wait_flag_kernel launch failed");
}

void seq_add_one(torch::Tensor seq) {
  TORCH_CHECK(seq.is_cuda(), "seq must be a CUDA tensor");
  auto stream = at::cuda::getCurrentCUDAStream(seq.device().index());
  seq_add_one_kernel<<<1, 1, 0, stream>>>(seq.data_ptr<int64_t>());
  check_cuda(cudaGetLastError(), "seq_add_one_kernel launch failed");
}
