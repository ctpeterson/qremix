/*
file: src/qremix/backend/runtime.cpp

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

// Compiled once with the selected accelerator driver. Only native allocation,
// copies, completion and launch live here. Site arithmetic comes from Nimony.
//
// Keeping host and device copies of a field coherent from the modes of its
// views follows Grid (https://github.com/paboyle/Grid). See ATTRIBUTION.md.
#include <atomic>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <sys/resource.h>
#include <type_traits>
#include <vector>
#include <omp.h>
#include <mpi.h>

#if defined(EX_HIP)
#include <hip/hip_runtime.h>
#define REMIX_GPU(api) hip##api
#elif defined(EX_CUDA)
#include <cuda_runtime.h>
#define REMIX_GPU(api) cuda##api
#elif defined(EX_SYCL)
#include <sycl/sycl.hpp>
#endif

[[noreturn]] static void fail(const char* message) {
  std::fprintf(stderr, "remix execution: %s\n", message);
  std::fflush(stderr);
  std::_Exit(20);
}

#if defined(EX_HIP) || defined(EX_CUDA)
static void check(REMIX_GPU(Error_t) e) {
  if (e != REMIX_GPU(Success)) fail(REMIX_GPU(GetErrorString)(e));
}
#endif

extern "C" int64_t qcomm_info(int64_t item);
#if !defined(EX_CPU)
static int deviceIndex(int count) {
  if (count <= 0) fail("no accelerator devices are visible");
  if (const char* v = std::getenv("REMIX_DEVICE")) {
    char* end = nullptr;
    errno = 0;
    long i = std::strtol(v, &end, 10);
    if (errno || v == end || *end || i < 0 || i >= count) fail("invalid REMIX_DEVICE");
    return int(i);
  }
  // The MPI adapter already caches the shared communicator. Access through it
  // also works for launchers which do not publish a local-rank environment.
  return int(qcomm_info(2) % count);
}
#endif
struct Runtime {
#if defined(EX_HIP) || defined(EX_CUDA)
  REMIX_GPU(Stream_t) stream;
  Runtime() {
    int count=0;
    check(REMIX_GPU(GetDeviceCount)(&count));
    check(REMIX_GPU(SetDevice)(deviceIndex(count)));
    check(REMIX_GPU(StreamCreateWithFlags)(&stream,REMIX_GPU(StreamNonBlocking)));
  }
  ~Runtime() { check(REMIX_GPU(StreamDestroy)(stream)); }
#elif defined(EX_SYCL)
  sycl::queue queue;
  Runtime(): queue([] {
    auto devices=sycl::device::get_devices(sycl::info::device_type::gpu);
    return devices.at(deviceIndex(int(devices.size())));
  }(),sycl::property::queue::in_order{}) {}
#endif
};
static Runtime& runtime() { static Runtime state; return state; }

struct Storage {
  void *host=nullptr, *device=nullptr;
  size_t bytes;
  int refs=1, readers=0;
  bool writer=false, initialized=false, hostValid=false, deviceValid=false;
};
struct Context;
struct Lease {
  Storage* storage;
  Context* scope;
  int mode;
  void* pointer;
  unsigned char* shadow=nullptr; // Checked build, one initialized flag per storage byte.
  int refs=2; // One reference belongs to the scope, one to the Nimony handle.
};
struct Context {
  bool device, pending=false;
  int parity=-2;
  std::vector<Lease*> leases;
#if defined(EX_HIP) || defined(EX_CUDA)
  REMIX_GPU(Event_t) event;
  Context(bool target): device(target) {
    if (device) check(REMIX_GPU(EventCreateWithFlags)(&event,REMIX_GPU(EventDisableTiming)));
  }
  ~Context() { if (device) check(REMIX_GPU(EventDestroy)(event)); }
#elif defined(EX_SYCL)
  sycl::event event;
  Context(bool target): device(target) {}
#else
  Context(bool): device(false) {}
#endif
};
// Host submission and acquire/release are serialized. Kernels use POD captures
// and do not lock inside their site loop.
static std::mutex stateLock;

static void wait(Context& c) {
  if (!c.pending) return;
#if defined(EX_HIP) || defined(EX_CUDA)
  check(REMIX_GPU(EventSynchronize)(c.event));
#elif defined(EX_SYCL)
  try { c.event.wait_and_throw(); } catch(const std::exception& e) { fail(e.what()); }
#endif
  c.pending=false;
}
static void* allocateDevice(size_t bytes) {
  void* p=nullptr;
#if defined(EX_HIP) || defined(EX_CUDA)
  check(REMIX_GPU(Malloc)(&p,bytes));
#elif defined(EX_SYCL)
  p=sycl::malloc_device(bytes,runtime().queue);
#endif
  if (!p) fail("device allocation failed");
  return p;
}
static void copy(Context& c,void* to,const void* from,size_t bytes,bool toDevice) {
#if defined(EX_HIP) || defined(EX_CUDA)
  check(REMIX_GPU(MemcpyAsync)(to,from,bytes,toDevice?REMIX_GPU(MemcpyHostToDevice):REMIX_GPU(MemcpyDeviceToHost),runtime().stream));
  if (!toDevice) { check(REMIX_GPU(StreamSynchronize)(runtime().stream)); return; }
  check(REMIX_GPU(EventRecord)(c.event,runtime().stream));
#elif defined(EX_SYCL)
  c.event=runtime().queue.memcpy(to,from,bytes);
#else
  fail("device copy in CPU executable");
#endif
  c.pending=true;
  if (!toDevice) wait(c);
}
#ifdef REMIX_CHECK_DISCARD
static void fillShadow(Lease& v, int value) {
  auto size=v.storage->bytes;
  if (!v.scope->device) { std::memset(v.shadow,value,size); return; }
#if defined(EX_HIP) || defined(EX_CUDA)
  check(REMIX_GPU(MemsetAsync)(v.shadow,value,size,runtime().stream));
  check(REMIX_GPU(EventRecord)(v.scope->event,runtime().stream));
#elif defined(EX_SYCL)
  v.scope->event=runtime().queue.memset(v.shadow,value,size);
#endif
  v.scope->pending=true;
}
static void checkDiscard(Lease& v) {
  if (!v.shadow) return;
  const size_t size=v.storage->bytes;
  std::vector<unsigned char> mirror;
  const unsigned char* flags=v.shadow;
  if (v.scope->device) {
    mirror.resize(size);
    copy(*v.scope,mirror.data(),flags,size,false);
    flags=mirror.data();
  }
  if (std::memchr(flags,0,size)) fail("WriteDiscard closed with uninitialized components");
  if (!v.scope->device) std::free(v.shadow);
#if defined(EX_HIP) || defined(EX_CUDA)
  else check(REMIX_GPU(Free)(v.shadow));
#elif defined(EX_SYCL)
  else sycl::free(v.shadow,runtime().queue);
#endif
}
#endif
static void release(Storage* s) {
  if (--s->refs) return;
  if (s->device) {
#if defined(EX_HIP) || defined(EX_CUDA)
    check(REMIX_GPU(Free)(s->device));
#elif defined(EX_SYCL)
    sycl::free(s->device,runtime().queue);
#endif
  }
  std::free(s->host);
  delete s;
}
static void release(Lease* v) {
  if (!--v->refs) delete v;
}
namespace {
#if !defined(EX_CPU)
#if defined(EX_HIP) || (defined(EX_CUDA) && defined(__clang__))
#pragma clang force_cuda_host_device begin
#endif
#include "device.cpp"
#if defined(EX_HIP) || (defined(EX_CUDA) && defined(__clang__))
#pragma clang force_cuda_host_device end
#endif
#endif
template<class F> struct Capture;
template<class T> struct Capture<void(*)(T*,int64_t)> { using type=T; };
#include "launchers.inc"
}

extern "C" double remix_peak_rss_mib() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return -1.0;
#if defined(__APPLE__)
  return static_cast<double>(usage.ru_maxrss) / 1048576.0;
#else
  return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
}

extern "C" void remix_execution_init() {
  try { (void)runtime(); }
  catch (const std::exception& e) { fail(e.what()); }
}
extern "C" void* remix_context_open(int64_t location) {
  try { if (location) (void)runtime(); return new Context(location!=0); }
  catch(const std::exception& e) { fail(e.what()); }
}
extern "C" void remix_context_close(void* ptr) {
  if (!ptr) return;
  std::lock_guard<std::mutex> lock(stateLock);
  auto* c=static_cast<Context*>(ptr);
  wait(*c);
  for (auto* v:c->leases) {
    auto* s=v->storage;
#ifdef REMIX_CHECK_DISCARD
    checkDiscard(*v);
#endif
    if (v->mode==0) --s->readers;
    else { s->writer=false; s->initialized=true; }
    v->storage=nullptr; v->scope=nullptr; v->pointer=nullptr;
    release(s);
    release(v);
  }
  delete c;
}
extern "C" void* remix_field_new(int64_t bytes) {
  if (bytes<=0) fail("invalid field size");
  auto* s=new Storage;
  s->bytes=size_t(bytes);
  if (posix_memalign(&s->host,64,s->bytes)) fail("host allocation failed");
  return s;
}
extern "C" void remix_field_free(void* field) {
  if (!field) return;
  std::lock_guard<std::mutex> lock(stateLock);
  release(static_cast<Storage*>(field));
}
extern "C" bool remix_field_ready(void* field) {
  std::lock_guard<std::mutex> lock(stateLock);
  return field && static_cast<Storage*>(field)->initialized;
}
extern "C" void remix_field_retag(void* field) {
  std::lock_guard<std::mutex> lock(stateLock);
  auto* s=static_cast<Storage*>(field);
  if (!s || s->readers || s->writer) fail("changing parity with a live field view");
  s->initialized=false; s->hostValid=s->deviceValid=false;
}
extern "C" void* remix_view_open(void* field,void* context,int64_t mode) {
  std::lock_guard<std::mutex> lock(stateLock);
  auto* s=static_cast<Storage*>(field);
  auto* c=static_cast<Context*>(context);
  if (!s || !c || mode<0 || mode>2) fail("invalid view");
  if (s->writer || (mode!=0 && s->readers)) fail("conflicting field views");
  if (mode!=2 && !s->initialized) fail("reading uninitialized field storage");
  if (c->device && !s->device) s->device=allocateDevice(s->bytes);
  if (mode!=2) {
    if (c->device && !s->deviceValid) {
      copy(*c,s->device,s->host,s->bytes,true); s->deviceValid=true;
    } else if (!c->device && !s->hostValid) {
      copy(*c,s->host,s->device,s->bytes,false); s->hostValid=true;
    }
  }
  if (mode==0) ++s->readers;
  else { s->writer=true; s->hostValid=!c->device; s->deviceValid=c->device; }
  auto* v=new Lease{s,c,int(mode),c->device?s->device:s->host};
#ifdef REMIX_CHECK_DISCARD
  if (mode==2) {
    v->shadow=static_cast<unsigned char*>(c->device?allocateDevice(s->bytes):std::malloc(s->bytes));
    if (!v->shadow) fail("WriteDiscard coverage map allocation failed");
    fillShadow(*v,0);
  }
#endif
  ++s->refs;
  c->leases.push_back(v);
  return v;
}
extern "C" void remix_view_release(void* ptr) {
  if (!ptr) return;
  std::lock_guard<std::mutex> lock(stateLock);
  release(static_cast<Lease*>(ptr));
}
static Lease& liveLease(void* ptr) {
  auto* v=static_cast<Lease*>(ptr);
  if (!v || !v->scope) fail("field view used outside its execution context");
  return *v;
}
extern "C" void* remix_view_data(void* ptr,bool hostOnly) {
  auto& v=liveLease(ptr);
  if (hostOnly && v.scope->device) fail("host dereference of accelerator view");
  wait(*v.scope);
  return v.pointer;
}
extern "C" void* remix_view_shadow(void* ptr) { return liveLease(ptr).shadow; }
// A native destination is handed to a completing operation which defines its
// entire extent (e.g. Cshift). Mark this before returning the pointer.
extern "C" void remix_native_write(void* ptr) {
#ifdef REMIX_CHECK_DISCARD
  auto& v=liveLease(ptr);
  if (v.shadow) fillShadow(v,1);
#endif
}
extern "C" bool remix_view_device(void* ptr) { return liveLease(ptr).scope->device; }
extern "C" void remix_begin_capture(void* p) { static_cast<Context*>(p)->parity=-2; }
extern "C" void* remix_capture_data(void* lease,void* scope,int64_t parity) {
  auto& v=liveLease(lease);
  if (v.scope!=scope) fail("captured view belongs to a different execution context");
  if (v.scope->parity!=-2 && v.scope->parity!=parity) fail("captured fields have different parity");
  v.scope->parity=int(parity);
  return v.pointer;
}
extern "C" void remix_launch(void* p,const char* name,void* env,int64_t bytes,int64_t n,
                             void(*kernel)(void*,int64_t,int64_t)) {
  auto& c=*static_cast<Context*>(p);
  if (n==0) return;
  if (!c.device) {
    if (omp_get_max_threads()==1) { kernel(env,0,n); return; }
    #pragma omp parallel
    {
      const int workers=omp_get_num_threads(), worker=omp_get_thread_num();
      const int64_t per=n/workers, extra=n%workers;
      const int64_t first=per*worker+std::min<int64_t>(worker,extra);
      kernel(env,first,first+per+(worker<extra));
    }
  } else {
    try { dispatch(c,name,env,size_t(bytes),n); }
    catch(const std::exception& e) { fail(e.what()); }
    c.pending=true;
  }
}
#include "../comms/comms_kernels.inc"
#include "../field/reduction.inc"
