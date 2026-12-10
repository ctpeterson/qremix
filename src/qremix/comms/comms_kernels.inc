/*
file: src/qremix/comms/comms_kernels.inc

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// Storage owned by this adapter is temporary and all its operations complete
// before the caller returns a field to its execution context.
//
// Device IPC between the ranks of a node follows Grid
// (https://github.com/paboyle/Grid). See ATTRIBUTION.md.
#include <algorithm>
#include <limits>

extern "C" int qcomm_gpu_api() {
#if defined(EX_CUDA)
  return 1;
#elif defined(EX_HIP)
  return 2;
#elif defined(EX_SYCL)
  return 3;
#else
  return 0;
#endif
}
extern "C" void* qcomm_buffer_alloc(size_t n, bool device) {
  if (!n) return nullptr;
  if (device) return allocateDevice(n);
  void* p = std::malloc(n);
  if (!p) fail("halo buffer allocation failed");
  return p;
}
extern "C" void qcomm_buffer_free(void* p, bool device) {
  if (!p) return;
  if (!device) { std::free(p); return; }
#if defined(EX_HIP)
  check(hipFree(p));
#elif defined(EX_CUDA)
  check(cudaFree(p));
#elif defined(EX_SYCL)
  sycl::free(p, runtime().queue);
#else
  fail("device buffer on CPU backend");
#endif
}
extern "C" void qcomm_copy(void* dst, const void* src, size_t n, bool gpuDst, bool gpuSrc) {
  if (!n) return;
  if (!gpuDst && !gpuSrc) { std::memcpy(dst, src, n); return; }
#if defined(EX_HIP)
  check(hipMemcpyAsync(dst, src, n, hipMemcpyDefault, runtime().stream));
  check(hipStreamSynchronize(runtime().stream));
#elif defined(EX_CUDA)
  check(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, runtime().stream));
  check(cudaStreamSynchronize(runtime().stream));
#elif defined(EX_SYCL)
  runtime().queue.memcpy(dst, src, n).wait_and_throw();
#else
  fail("device copy on CPU backend");
#endif
}

// Logical payload is AoS. Field storage interlaces sites at each numeric leaf.
struct RemixHaloMap {
  unsigned char *field, *wire;
  const int64_t* slots;
  size_t siteBytes, leaf, lanes;
  bool gather;
#if defined(EX_HIP) || defined(EX_CUDA)
  __host__ __device__
#endif
  void operator()(size_t site) const {
    const size_t slot = slots[site], lane = slot % lanes, outer = slot / lanes;
    for (size_t c = 0; c < siteBytes; c += leaf) {
      const size_t encoded = (outer * siteBytes + c) * lanes + lane * leaf;
      for (size_t b = 0; b < leaf; ++b) {
        if (gather) wire[site * siteBytes + c + b] = field[encoded + b];
        else field[encoded + b] = wire[site * siteBytes + c + b];
      }
    }
  }
};
#if defined(EX_HIP) || defined(EX_CUDA)
__global__ static void remixHaloMapKernel(RemixHaloMap map, size_t n) {
  for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<n; i+=size_t(gridDim.x)*blockDim.x) map(i);
}
#endif
extern "C" void qcomm_map(void* field, void* wire, const int64_t* slots,
                          size_t count, size_t bytes, size_t leaf, size_t lanes,
                          bool device, bool gather) {
  if (!count) return;
  RemixHaloMap map{static_cast<unsigned char*>(field), static_cast<unsigned char*>(wire),
                 slots, bytes, leaf, lanes, gather};
  if (!device) {
    #pragma omp parallel for schedule(static) if(count >= 1024)
    for (size_t i = 0; i < count; ++i) map(i);
    return;
  }
#if defined(EX_HIP) || defined(EX_CUDA)
  remixHaloMapKernel<<<std::min<size_t>(1+(count-1)/256,65535), 256, 0, runtime().stream>>>(map, count);
#if defined(EX_HIP)
  check(hipGetLastError()); check(hipStreamSynchronize(runtime().stream));
#else
  check(cudaGetLastError()); check(cudaStreamSynchronize(runtime().stream));
#endif
#elif defined(EX_SYCL)
  runtime().queue.parallel_for(sycl::range<1>(count),
    [=](sycl::id<1> i){ map(i[0]); }).wait_and_throw();
#else
  fail("device halo kernel on CPU backend");
#endif
}

// IPC exports the packed send slab. Some peer/device pairs cannot map it.
extern "C" bool qcomm_ipc_export(unsigned char* bytes, void* p) {
#if defined(EX_HIP)
  hipIpcMemHandle_t h;
  static_assert(sizeof(h) <= 64);
  if (hipIpcGetMemHandle(&h, p) == hipSuccess) { std::memcpy(bytes,&h,sizeof(h)); return true; }
  (void)hipGetLastError();
#elif defined(EX_CUDA)
  cudaIpcMemHandle_t h;
  static_assert(sizeof(h) <= 64);
  if (cudaIpcGetMemHandle(&h, p) == cudaSuccess) { std::memcpy(bytes,&h,sizeof(h)); return true; }
  (void)cudaGetLastError();
#endif
  return false;
}
extern "C" void* qcomm_ipc_open(const unsigned char* bytes) {
  void* p = nullptr;
#if defined(EX_HIP)
  hipIpcMemHandle_t h; std::memcpy(&h,bytes,sizeof(h));
  if (hipIpcOpenMemHandle(&p,h,hipIpcMemLazyEnablePeerAccess) != hipSuccess) {
    (void)hipGetLastError(); return nullptr;
  }
#elif defined(EX_CUDA)
  cudaIpcMemHandle_t h; std::memcpy(&h,bytes,sizeof(h));
  if (cudaIpcOpenMemHandle(&p,h,cudaIpcMemLazyEnablePeerAccess) != cudaSuccess) {
    (void)cudaGetLastError(); return nullptr;
  }
#endif
  return p;
}
extern "C" void qcomm_ipc_close(void* p) {
#if defined(EX_HIP)
  check(hipIpcCloseMemHandle(p));
#elif defined(EX_CUDA)
  check(cudaIpcCloseMemHandle(p));
#endif
}

struct RemixHaloLocal {
  const unsigned char* source;
  unsigned char* destination;
  const int64_t *from, *to;
  size_t bytes, leaf, srcLanes, dstLanes;
#if defined(EX_HIP) || defined(EX_CUDA)
  __host__ __device__
#endif
  void operator()(size_t i) const {
    const size_t s = from[i], d = to[i];
    for (size_t c = 0; c < bytes; c += leaf) {
      const size_t x = ((s/srcLanes)*bytes+c)*srcLanes+(s%srcLanes)*leaf;
      const size_t y = ((d/dstLanes)*bytes+c)*dstLanes+(d%dstLanes)*leaf;
      for (size_t b = 0; b < leaf; ++b) destination[y+b] = source[x+b];
    }
  }
};
// Interior and boundary sites have disjoint scalar destinations, including
// when their lanes share an outer word. Let the device compute the interior
// while node-local transfers and global MPI messages are in flight.
#if defined(EX_HIP) || defined(EX_CUDA)
struct RemixInteriorQueue {
#if defined(EX_HIP)
  hipStream_t stream;
  hipEvent_t sourceReady;
  RemixInteriorQueue(){
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    check(hipEventCreateWithFlags(&sourceReady,hipEventDisableTiming));
  }
  void waitForSource(){
    check(hipEventRecord(sourceReady,runtime().stream));
    check(hipStreamWaitEvent(stream,sourceReady,0));
  }
  ~RemixInteriorQueue(){check(hipEventDestroy(sourceReady));check(hipStreamDestroy(stream));}
#else
  cudaStream_t stream;
  cudaEvent_t sourceReady;
  RemixInteriorQueue(){
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&sourceReady,cudaEventDisableTiming));
  }
  void waitForSource(){
    check(cudaEventRecord(sourceReady,runtime().stream));
    check(cudaStreamWaitEvent(stream,sourceReady,0));
  }
  ~RemixInteriorQueue(){check(cudaEventDestroy(sourceReady));check(cudaStreamDestroy(stream));}
#endif
};
static RemixInteriorQueue& remixInteriorQueue(){static RemixInteriorQueue q;return q;}
#elif defined(EX_SYCL)
static sycl::queue& remixInteriorQueue(){
  static sycl::queue q(runtime().queue.get_context(),runtime().queue.get_device());
  return q;
}
#endif
#if defined(EX_HIP) || defined(EX_CUDA)
__global__ static void remixHaloLocalKernel(RemixHaloLocal map, size_t n) {
  for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<n; i+=size_t(gridDim.x)*blockDim.x) map(i);
}
#endif
extern "C" void qcomm_local_layouts(const void* src, void* dst, const int64_t* from,
                            const int64_t* to, size_t n, size_t bytes,
                            size_t leaf, size_t srcLanes, size_t dstLanes, bool device) {
  if (!n) return;
  RemixHaloLocal map{static_cast<const unsigned char*>(src), static_cast<unsigned char*>(dst),
                   from,to,bytes,leaf,srcLanes,dstLanes};
  if (!device) {
    #pragma omp parallel for schedule(static) if(n >= 1024)
    for (size_t i=0; i<n; ++i) map(i);
    return;
  }
#if defined(EX_HIP) || defined(EX_CUDA)
  // An outer Read view may already have enqueued the source migration.
  // Cached maps and a self-neighbour need no packet copy to order it.
  auto& interior=remixInteriorQueue();
  interior.waitForSource();
  remixHaloLocalKernel<<<std::min<size_t>(1+(n-1)/256,65535), 256, 0, interior.stream>>>(map,n);
#if defined(EX_HIP)
  check(hipGetLastError());
#else
  check(cudaGetLastError());
#endif
#elif defined(EX_SYCL)
  runtime().queue.wait_and_throw();
  remixInteriorQueue().parallel_for(sycl::range<1>(n),
    [=](sycl::id<1> i){ map(i[0]); });
#else
  fail("device local gather on CPU backend");
#endif
}

extern "C" void qcomm_join_local() {
#if defined(EX_HIP)
  check(hipStreamSynchronize(remixInteriorQueue().stream));
#elif defined(EX_CUDA)
  check(cudaStreamSynchronize(remixInteriorQueue().stream));
#elif defined(EX_SYCL)
  remixInteriorQueue().wait_and_throw();
#endif
}


// Calls from field-local checkerboard transfers own their maps only until
// return. The integrated communicator joins its own overlapping interior work.
extern "C" void qcomm_local(const void* src,void* dst,const int64_t* from,const int64_t* to,
                            size_t n,size_t bytes,size_t leaf,size_t lanes,bool gpu) {
  qcomm_local_layouts(src,dst,from,to,n,bytes,leaf,lanes,lanes,gpu);
  if(n && gpu) qcomm_join_local();
}
