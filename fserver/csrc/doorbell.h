#pragma once
#include <cstdint>

// One producer (one CUDA stream), one native proxy. Never reuse an outstanding
// slot. Only sequence numbers cross the PCIe boundary during polling.
struct alignas(64) Doorbell {
  int64_t posted;
  int64_t consumed;
  int64_t protocol_error;
  alignas(64) int64_t completed;
};

void post_doorbell(Doorbell* slot, int64_t* descriptor, const int64_t* request,
                   int width, cudaStream_t stream);
void await_doorbell(Doorbell* slot, uint64_t timeout_ns, cudaStream_t stream);
