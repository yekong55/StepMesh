#pragma once

#include <atomic>
#include <thread>
#include <c10/cuda/CUDAGuard.h>
#include "doorbell.h"

// Include after public.hpp. The proxy owns persistent buffers and never enters
// Python. No CUDA event on the caller's capture stream is required for push:
// post_request publishes only after all earlier stream work has completed.
class GraphProxy {
 public:
  GraphProxy(torch::Tensor send, torch::Tensor recv, uint64_t push_base,
             uint64_t pull_base, int timeout_ms)
      : send_(send.detach()), recv_(recv.detach()), push_(push_base),
        pull_(pull_base), timeout_(timeout_ms) {
    TORCH_CHECK(fworker_ && role_ == Node::WORKER && group_size_ == 1 &&
                num_worker_ == 1, "GraphProxy requires one initialized A");
    peers_ = ps::Postoffice::GetWorker(instance_id_)->num_servers();
    TORCH_CHECK(peers_ > 0 && push_ <= UINT64_MAX - peers_ &&
                pull_ <= UINT64_MAX - peers_, "invalid peer/key range");
    TORCH_CHECK(timeout_ > 0, "timeout_ms must be positive");
    for (const auto* t : {&send_, &recv_}) {
      TORCH_CHECK(t->is_cuda() && t->get_device() == gpu_ &&
                  t->dim() == 2 && t->is_contiguous() && t->numel() &&
                  t->nbytes() <= INT_MAX, "expected contiguous CUDA matrix on A");
    }
    TORCH_CHECK(send_.size(0) == recv_.size(0), "row capacity mismatch");
    at::assert_no_overlap(send_, recv_);
    c10::cuda::CUDAGuard guard(gpu_);
    int ordering = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&ordering,
                    cudaDevAttrGPUDirectRDMAWritesOrdering, gpu_));
    TORCH_CHECK(ordering >= cudaGPUDirectRDMAWritesOrderingOwner,
                "native owner GPU RDMA write ordering required");
    auto* van = ps::Postoffice::GetWorker(instance_id_)->van();
    for (const auto* t : {&send_, &recv_}) {
      TORCH_CHECK(van->ReserveGraphBuffer(static_cast<char*>(t->data_ptr()), t->nbytes()),
                  "GraphProxy requires fresh buffers and GDR registration");
    }
    C10_CUDA_CHECK(cudaHostAlloc(&host_, sizeof(Doorbell), cudaHostAllocMapped));
    try {
      new (host_) Doorbell{};
      C10_CUDA_CHECK(cudaHostGetDevicePointer(&device_, host_, 0));
      thread_ = std::thread(&GraphProxy::run, this);
    } catch (...) {
      cudaFreeHost(host_);
      throw;
    }
  }

  ~GraphProxy() {
    close();
    cudaFreeHost(host_);
  }

  void send(const torch::Tensor& request) {
    TORCH_CHECK(!stop_ && request.is_cuda() && request.get_device() == gpu_ &&
                request.is_contiguous() && request.numel() == 2 &&
                request.scalar_type() == torch::kInt64,
                "expected live proxy and CUDA int64 [server_rank, rows]");
    c10::cuda::CUDAGuard guard(gpu_);
    post_doorbell(device_, request.data_ptr<int64_t>(),
                  at::cuda::getCurrentCUDAStream(gpu_));
  }

  void recv() {
    TORCH_CHECK(!stop_, "proxy closed");
    c10::cuda::CUDAGuard guard(gpu_);
    await_doorbell(device_, (uint64_t(timeout_) + 5000) * 1000000,
                   at::cuda::getCurrentCUDAStream(gpu_));
  }

  // Call only after stream synchronization, never inside graph capture.
  int64_t check() const {
    auto done = __atomic_load_n(&host_->completed, __ATOMIC_ACQUIRE);
    TORCH_CHECK(!host_->protocol_error && host_->posted == done &&
                host_->consumed == done, "unpaired GraphProxy send/recv");
    if (failed_.load()) std::rethrow_exception(error_);
    return done;
  }

  void close() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
  }

 private:
  void run() {
    int64_t seq = 0;
    while (!stop_.load()) {
      if (__atomic_load_n(&host_->posted, __ATOMIC_ACQUIRE) == seq) {
        _mm_pause();
        continue;
      }
      ++seq;
      if (!failed_.load()) {
        try {
          const auto peer = host_->peer;
          const auto rows = host_->rows;
          TORCH_CHECK(peer >= 0 && peer < peers_ && rows >= 0 &&
                      rows <= send_.size(0), "invalid GraphProxy peer or rows");
          if (rows) {
            std::vector<torch::Tensor> x{send_.narrow(0, 0, rows)};
            std::vector<torch::Tensor> y{recv_.narrow(0, 0, rows)};
            std::vector<uint64_t> p{push_ + peer}, q{pull_ + peer};
            int h = push_pull(x, p, y, q, false, false, int(peer));
            wait(h, timeout_);
          }
        } catch (...) {
          error_ = std::current_exception();
          failed_.store(true);
        }
      }
      __atomic_store_n(&host_->completed, seq, __ATOMIC_RELEASE);
    }
  }

  torch::Tensor send_, recv_;
  uint64_t push_, pull_;
  int timeout_, peers_;
  Doorbell *host_ = nullptr, *device_ = nullptr;
  std::atomic<bool> stop_{false}, failed_{false};
  std::exception_ptr error_;
  std::thread thread_;
};

void pybind_graph_proxy(py::module& m) {
  py::class_<GraphProxy>(m, "GraphProxy")
      .def(py::init<torch::Tensor, torch::Tensor, uint64_t, uint64_t, int>(),
           py::arg("send_buffer"), py::arg("recv_buffer"),
           py::arg("push_base"), py::arg("pull_base"),
           py::arg("timeout_ms") = 30000)
      .def("send", &GraphProxy::send)
      .def("recv", &GraphProxy::recv)
      .def("check", &GraphProxy::check)
      .def("close", &GraphProxy::close);
}
