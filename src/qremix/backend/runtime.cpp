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
// views follows Grid (https://github.com/paboyle/Grid). See ATTRIBUTION.md and
// memory.inc.
#include <atomic>
#include <algorithm>
#include <array>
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
#include <list>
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
  int device=-1;
  std::string name;
#if defined(EX_HIP) || defined(EX_CUDA)
  REMIX_GPU(Stream_t) stream;
  Runtime() {
    int count=0;
    check(REMIX_GPU(GetDeviceCount)(&count));
    device=deviceIndex(count);
    check(REMIX_GPU(SetDevice)(device));
#if defined(EX_HIP)
    hipDeviceProp_t properties;
#else
    cudaDeviceProp properties;
#endif
    check(REMIX_GPU(GetDeviceProperties)(&properties,device));
    name=properties.name;
    check(REMIX_GPU(StreamCreateWithFlags)(&stream,REMIX_GPU(StreamNonBlocking)));
  }
  ~Runtime() { check(REMIX_GPU(StreamDestroy)(stream)); }
#elif defined(EX_SYCL)
  sycl::queue queue;
  Runtime(): queue([this] {
    auto devices=sycl::device::get_devices(sycl::info::device_type::gpu);
    device=deviceIndex(int(devices.size()));
    return devices.at(device);
  }(),sycl::property::queue::in_order{}) {
    name=queue.get_device().get_info<sycl::info::device::name>();
  }
#endif
};
static Runtime& runtime() { static Runtime state; return state; }

static std::atomic<int64_t> nextIdentity{1};
struct Buffer;
struct Context;
struct Lease {
  Buffer* buffer;
  Context* scope;
  bool writes;
  void* pointer;
  unsigned char* shadow=nullptr; // Checked build, one initialized flag per buffer byte.
  int refs=2; // One reference belongs to the scope, one to the Nimony handle.
};
// Tables and exchanged buffers can outlive their lexical owners until the
// last execution context using them finishes its outstanding device work.
struct Resource {
  void* data;
  void (*destroy)(void*);
  int refs=1;
};
static void drop(Resource* r) {
  if (r && --r->refs==0) { r->destroy(r->data); delete r; }
}
struct Context {
  const int64_t identity=nextIdentity++;
  std::vector<Resource*> resources;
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
static std::recursive_mutex stateLock;
using Lock = std::lock_guard<std::recursive_mutex>;

static void wait(Context& c) {
  if (!c.pending) return;
#if defined(EX_HIP) || defined(EX_CUDA)
  check(REMIX_GPU(EventSynchronize)(c.event));
#elif defined(EX_SYCL)
  try { c.event.wait_and_throw(); } catch(const std::exception& e) { fail(e.what()); }
#endif
  c.pending=false;
}
#include "memory.inc"
#ifdef REMIX_CHECK_DISCARD
static void fillShadow(Lease& v, int value) {
  auto size=v.buffer->bytes;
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
  const size_t size=v.buffer->bytes;
  std::vector<unsigned char> mirror;
  const unsigned char* flags=v.shadow;
  if (v.scope->device) {
    mirror.resize(size);
    copyBytes(mirror.data(),flags,size,false);
    flags=mirror.data();
  }
  if (std::memchr(flags,0,size)) fail("WriteDiscard closed with uninitialized components");
  if (v.scope->device) freeDevice(v.shadow,size);
  else std::free(v.shadow);
}
#endif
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
extern "C" int64_t remix_thread_count() { return omp_get_max_threads(); }
extern "C" int64_t remix_accelerator_index() { return runtime().device; }
extern "C" const char* remix_accelerator_name() { return runtime().name.c_str(); }
extern "C" void* remix_context_open(int64_t location) {
  try { if (location) (void)runtime(); return new Context(location!=0); }
  catch(const std::exception& e) { fail(e.what()); }
}
extern "C" void remix_context_close(void* ptr) {
  if (!ptr) return;
  Lock lock(stateLock);
  auto* c=static_cast<Context*>(ptr);
  wait(*c);
  for (auto* v:c->leases) {
#ifdef REMIX_CHECK_DISCARD
    checkDiscard(*v);
#endif
    closeBuffer(*v->buffer,c->device,v->writes?Mode::Write:Mode::Read);
    release(v->buffer);
    v->buffer=nullptr; v->scope=nullptr; v->pointer=nullptr;
    release(v);
  }
  for (auto* r:c->resources) drop(r);
  delete c;
}
extern "C" int64_t remix_identity() { return nextIdentity++; }
extern "C" int64_t remix_context_id(void* ptr) { return static_cast<Context*>(ptr)->identity; }
extern "C" void* remix_resource(void* data,void (*destroy)(void*)) { return new Resource{data,destroy}; }
extern "C" void remix_drop_resource(void* ptr) {
  Lock lock(stateLock);
  drop(static_cast<Resource*>(ptr));
}
extern "C" void* remix_resource_data(void* ptr) { return static_cast<Resource*>(ptr)->data; }
extern "C" void* remix_pin_resource(void* ctx,void* ptr) {
  Lock lock(stateLock);
  auto* r=static_cast<Resource*>(ptr);
  auto& held=static_cast<Context*>(ctx)->resources;
  if (std::find(held.begin(),held.end(),r)==held.end()) { ++r->refs; held.push_back(r); }
  return r->data;
}
static Lease* lease(Buffer& b,Context& c,Mode mode) {
  auto* v=new Lease{&b,&c,mode!=Mode::Read,openBuffer(b,c.device,mode,&c)};
  ++b.refs;
  c.leases.push_back(v);
  return v;
}
extern "C" void* remix_view_open(void* field,void* context,int64_t mode) {
  Lock lock(stateLock);
  auto* b=static_cast<Buffer*>(field);
  auto* c=static_cast<Context*>(context);
  if (!b || !c || mode<0 || mode>2) fail("invalid view");
  auto* v=lease(*b,*c,Mode(mode));
#ifdef REMIX_CHECK_DISCARD
  if (Mode(mode)==Mode::WriteDiscard) {
    v->shadow=static_cast<unsigned char*>(c->device?allocateDevice(b->bytes):std::malloc(b->bytes));
    if (!v->shadow) fail("WriteDiscard coverage map allocation failed");
    fillShadow(*v,0);
  }
#endif
  return v;
}
// Read a buffer where the context runs, until the context closes.
extern "C" void* remix_buffer_read(void* context,void* buffer) {
  if (!buffer) return nullptr;
  Lock lock(stateLock);
  auto& c=*static_cast<Context*>(context);
  for (auto* v:c.leases) if (v->buffer==buffer && !v->writes) return v->pointer;
  auto* v=lease(*static_cast<Buffer*>(buffer),c,Mode::Read);
  v->refs=1; // It has no Nimony handle.
  return v->pointer;
}
extern "C" void remix_view_release(void* ptr) {
  if (!ptr) return;
  Lock lock(stateLock);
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
static Lease& capturedLease(void* lease,void* scope) {
  auto& v=liveLease(lease);
  if (v.scope!=scope) fail("captured view belongs to a different execution context");
  return v;
}
extern "C" void* remix_capture_storage(void* lease,void* scope) {
  return capturedLease(lease,scope).buffer;
}
extern "C" int64_t remix_capture_parity(void* scope) { return static_cast<Context*>(scope)->parity; }
extern "C" void* remix_capture_data(void* lease,void* scope,int64_t parity) {
  auto& v=capturedLease(lease,scope);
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
#include "../io/sitecode.inc"
