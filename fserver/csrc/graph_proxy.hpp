#pragma once

#include <algorithm>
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
    batched_ = send_.dim() == 4;
    TORCH_CHECK(peers_ > 0 && timeout_ > 0, "invalid peer count or timeout");
    for (const auto* t : {&send_, &recv_}) {
      TORCH_CHECK(t->is_cuda() && t->get_device() == gpu_ &&
                  t->dim() == (batched_ ? 4 : 2) && t->is_contiguous() &&
                  t->numel() && t->size(-2) <= INT_MAX / t->size(-1) / t->element_size(),
                  "expected contiguous CUDA matrices smaller than 2 GiB each");
      if (batched_) {
        TORCH_CHECK(t->size(1) == peers_ && t->size(0) == send_.size(0) &&
                    t->size(0) <= INT_MAX / peers_, "expected [stages, peers, rows, width]");
      }
    }
    TORCH_CHECK(send_.size(-2) == recv_.size(-2), "row capacity mismatch");
    stages_ = batched_ ? send_.size(0) : 1;
    width_ = batched_ ? peers_ : 2;
    const uint64_t keys = uint64_t(stages_) * peers_;
    TORCH_CHECK(push_ <= UINT64_MAX - keys && pull_ <= UINT64_MAX - keys,
                "invalid key range");
    if (batched_) {
      TORCH_CHECK(push_ + keys <= pull_ || pull_ + keys <= push_,
                  "overlapping push and pull key ranges");
    }
    at::assert_no_overlap(send_, recv_);
    c10::cuda::CUDAGuard guard(gpu_);
    int ordering = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&ordering,
                    cudaDevAttrGPUDirectRDMAWritesOrdering, gpu_));
    TORCH_CHECK(ordering >= cudaGPUDirectRDMAWritesOrderingOwner,
                "native owner GPU RDMA write ordering required");
    auto* van = ps::Postoffice::GetWorker(instance_id_)->van();
    lanes_.resize(stages_);
    for (int s = 0; s < stages_; ++s) {
      auto& lane = lanes_[s];
      lane.pending.reserve(peers_);
      for (int p = 0; p < (batched_ ? peers_ : 1); ++p) {
        lane.inputs.push_back(batched_ ? send_[s][p] : send_);
        lane.outputs.push_back(batched_ ? recv_[s][p] : recv_);
        for (const auto* t : {&lane.inputs.back(), &lane.outputs.back()}) {
          TORCH_CHECK(van->ReserveGraphBuffer(static_cast<char*>(t->data_ptr()),
                                              t->nbytes()),
                      "GraphProxy requires fresh buffers and GDR registration");
        }
      }
    }
    size_t bytes = stages_ * (sizeof(Doorbell) + sizeof(int64_t) * width_);
    C10_CUDA_CHECK(cudaHostAlloc(&host_, bytes, cudaHostAllocMapped));
    try {
      for (int s = 0; s < stages_; ++s) new (host_ + s) Doorbell{};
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
    TORCH_CHECK(!batched_, "use send_batch for 4D buffers");
    post(0, request);
  }

  void recv() {
    TORCH_CHECK(!batched_, "use recv_batch for 4D buffers");
    await_stage(0);
  }

  void send_batch(int stage, const torch::Tensor& counts) {
    TORCH_CHECK(batched_, "send_batch requires 4D buffers");
    post(stage, counts);
  }

  void recv_batch(int stage) {
    TORCH_CHECK(batched_, "recv_batch requires 4D buffers");
    await_stage(stage);
  }

  // Call only after synchronization of all participating streams.
  int64_t check() const {
    int64_t total = 0;
    for (int s = 0; s < stages_; ++s) total += stage_count(s);
    if (failed_.load()) std::rethrow_exception(error_);
    return total;
  }

  int64_t stage_count(int s) const {
    TORCH_CHECK(s >= 0 && s < stages_, "invalid stage");
    const auto& slot = host_[s];
    auto done = __atomic_load_n(&slot.completed, __ATOMIC_ACQUIRE);
    TORCH_CHECK(!slot.protocol_error && slot.posted == done &&
                slot.consumed == done, "unpaired GraphProxy send/recv at stage ", s);
    return done;
  }

  void close() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
  }

 private:
  struct Lane {
    int64_t seq = 0;
    std::vector<torch::Tensor> inputs, outputs;
    std::vector<int> pending;
  };

  int64_t* descriptor(Doorbell* base, int stage) const {
    return reinterpret_cast<int64_t*>(base + stages_) + size_t(stage) * width_;
  }

  void post(int s, const torch::Tensor& request) {
    TORCH_CHECK(!stop_ && s >= 0 && s < stages_, "closed proxy or invalid stage");
    TORCH_CHECK(request.is_cuda() && request.get_device() == gpu_ &&
                request.is_contiguous() && request.numel() == width_ &&
                request.scalar_type() == torch::kInt64,
                "expected contiguous CUDA int64 descriptor of length ", width_);
    c10::cuda::CUDAGuard guard(gpu_);
    post_doorbell(device_ + s, descriptor(device_, s), request.data_ptr<int64_t>(),
                  width_, at::cuda::getCurrentCUDAStream(gpu_));
  }

  void await_stage(int s) {
    TORCH_CHECK(!stop_ && s >= 0 && s < stages_, "closed proxy or invalid stage");
    c10::cuda::CUDAGuard guard(gpu_);
    await_doorbell(device_ + s, (uint64_t(timeout_) + 5000) * 1000000,
                   at::cuda::getCurrentCUDAStream(gpu_));
  }

  void submit(int s, Lane& lane) {
    const auto* desc = descriptor(host_, s);
    const int64_t first = batched_ ? 0 : desc[0];
    TORCH_CHECK(first >= 0 && first < peers_, "invalid GraphProxy peer");
    const int limit = batched_ ? peers_ : int(first) + 1;
    // Reject the entire descriptor before any peer can see a partial batch.
    for (int p = static_cast<int>(first); p < limit; ++p) {
      const auto rows = desc[batched_ ? p : 1];
      TORCH_CHECK(rows >= 0 && rows <= send_.size(-2),
                  "invalid GraphProxy rows at stage ", s, " peer ", p);
    }
    for (int p = static_cast<int>(first); p < limit; ++p) {
      const auto rows = desc[batched_ ? p : 1];
      if (!rows) continue;
      int i = batched_ ? p : 0;
      std::vector<torch::Tensor> x{lane.inputs[i].narrow(0, 0, rows)};
      std::vector<torch::Tensor> y{lane.outputs[i].narrow(0, 0, rows)};
      const uint64_t offset = uint64_t(s) * peers_ + p;
      std::vector<uint64_t> push{push_ + offset}, pull{pull_ + offset};
      lane.pending.push_back(push_pull(x, push, y, pull, false, false, p));
    }
  }

  bool progress(int s) {
    auto& lane = lanes_[s];
    auto& slot = host_[s];
    if (lane.pending.empty()) {
      auto seq = __atomic_load_n(&slot.posted, __ATOMIC_ACQUIRE);
      if (seq == lane.seq) return false;
      lane.seq = seq;
      if (!failed_.load()) {
        try {
          submit(s, lane);
        } catch (...) {
          error_ = std::current_exception();
          failed_.store(true);
        }
      }
    }
    // Don't publish even a failed batch until every posted transfer is drained.
    auto& handles = lane.pending;
    handles.erase(std::remove_if(handles.begin(), handles.end(),
                    [this](int h) { return fworker_->TryWait(h, timeout_); }),
                  handles.end());
    if (!handles.empty()) return true;
    __atomic_store_n(&slot.completed, lane.seq, __ATOMIC_RELEASE);
    return false;
  }

  void run() {
    bool active;
    do {
      active = false;
      for (int s = 0; s < stages_; ++s) active |= progress(s);
      _mm_pause();
    } while (active || !stop_.load());
  }

  bool batched_;
  int stages_, width_;
  std::vector<Lane> lanes_;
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
      .def("send_batch", &GraphProxy::send_batch, py::arg("stage"), py::arg("counts"))
      .def("recv_batch", &GraphProxy::recv_batch, py::arg("stage"))
      .def("stage_count", &GraphProxy::stage_count)
      .def("check", &GraphProxy::check)
      .def("close", &GraphProxy::close);
}
