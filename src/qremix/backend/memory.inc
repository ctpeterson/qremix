/*
file: src/qremix/backend/memory.inc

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

// Memory of fields, halos and the tables of stencils, on the host and on the
// device. Keeping both copies of a buffer coherent from the modes of its views,
// caching freed allocations by size, and moving the buffers unused for longest
// off a full device follow the memory manager of Grid
// (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

// Device memory is slow to allocate and to free, and whole-field operations
// need temporaries of a few sizes over and over. Freed blocks are kept here
// and handed out again to requests of the same size. The driver gets them back
// when it runs out, or when they exceed what the program has used at once.
struct Block { void* data; size_t bytes; };
struct Buffer;
struct DeviceMemory {
  std::vector<Block> spare; // Freed blocks, the oldest first.
  std::list<Buffer*> resting; // On the device without views, unused for longest first.
  size_t used=0, idle=0, peak=0; // Bytes in use, in spare blocks, and most in use.
  size_t sent=0, fetched=0; // Bytes of buffers copied to and from the device.
  int64_t requests=0, reused=0, evictions=0;
};
// Fields can be destroyed after the static objects of this file.
static DeviceMemory& deviceMemory() {
  static auto* state=new DeviceMemory;
  return *state;
}

static void* driverAllocate(size_t bytes) {
  void* p=nullptr;
#if defined(EX_HIP) || defined(EX_CUDA)
  const auto e=REMIX_GPU(Malloc)(&p,bytes);
  if (e==REMIX_GPU(ErrorMemoryAllocation)) {
    // Kernel launches report the last error. This one is handled here.
    (void)REMIX_GPU(GetLastError)();
    return nullptr;
  }
  check(e);
#elif defined(EX_SYCL)
  p=sycl::malloc_device(bytes,runtime().queue);
#else
  (void)bytes;
  fail("device memory in CPU executable");
#endif
  return p;
}
static void driverFree(void* p) {
#if defined(EX_HIP) || defined(EX_CUDA)
  check(REMIX_GPU(Free)(p));
#elif defined(EX_SYCL)
  sycl::free(p,runtime().queue);
#else
  (void)p;
#endif
}

// Return the oldest spare block to the driver.
static bool releaseSpare() {
  auto& m=deviceMemory();
  if (m.spare.empty()) return false;
  const Block block=m.spare.front();
  m.spare.erase(m.spare.begin());
  m.idle-=block.bytes;
  driverFree(block.data);
  return true;
}
static void* takeSpare(size_t bytes) {
  auto& m=deviceMemory();
  for (size_t i=m.spare.size(); i-->0;) if (m.spare[i].bytes==bytes) {
    void* p=m.spare[i].data;
    m.spare.erase(m.spare.begin()+i);
    m.idle-=bytes;
    ++m.reused;
    return p;
  }
  return nullptr;
}
// No device work which uses the block may be outstanding.
static void freeDevice(void* p,size_t bytes) {
  if (!p) return;
  Lock lock(stateLock);
  auto& m=deviceMemory();
  m.used-=bytes;
  m.idle+=bytes;
  m.spare.push_back({p,bytes});
  while (m.idle>m.peak) releaseSpare();
}

// Copies to the device can complete with an execution context. All others
// complete before this returns.
static void copyBytes(void* to,const void* from,size_t bytes,bool toDevice,
                      Context* scope=nullptr) {
#if defined(EX_HIP) || defined(EX_CUDA)
  const auto kind=toDevice?REMIX_GPU(MemcpyHostToDevice):REMIX_GPU(MemcpyDeviceToHost);
  check(REMIX_GPU(MemcpyAsync)(to,from,bytes,kind,runtime().stream));
  if (scope) check(REMIX_GPU(EventRecord)(scope->event,runtime().stream));
  else check(REMIX_GPU(StreamSynchronize)(runtime().stream));
#elif defined(EX_SYCL)
  auto event=runtime().queue.memcpy(to,from,bytes);
  if (scope) scope->event=event;
  else try { event.wait_and_throw(); } catch(const std::exception& e) { fail(e.what()); }
#else
  (void)to; (void)from; (void)bytes; (void)toDevice;
  fail("device copy in CPU executable");
#endif
  if (scope) scope->pending=true;
}

enum class Mode:int64_t { Read, Write, WriteDiscard };

// A copy is current if its version is the buffer's. Writing moves the buffer
// and the copy written to a new version, which leaves the other copy behind.
struct Copy {
  void* data=nullptr;
  int64_t version=-1;
  int views=0; // Open views of this copy.
};
struct Buffer {
  const int64_t identity=nextIdentity++;
  const size_t bytes;
  int64_t version=0;
  Copy host,device;
  bool writer=false, ownsHost=true, resting=false;
  std::list<Buffer*>::iterator place; // Where it rests.
  int refs=1;

  explicit Buffer(size_t size): bytes(size) {}
  Copy& copy(bool onDevice) { return onDevice?device:host; }
  bool current(const Copy& c) const { return c.version==version; }
  // Nothing has been written, or the contents were given up.
  bool empty() const { return !current(host) && !current(device); }
};

static void rest(Buffer& b) {
  auto& m=deviceMemory();
  b.place=m.resting.insert(m.resting.end(),&b);
  b.resting=true;
}
static void unrest(Buffer& b) {
  if (b.resting) deviceMemory().resting.erase(b.place);
  b.resting=false;
}
static void allocateHost(Buffer& b) {
  if (posix_memalign(&b.host.data,64,b.bytes)) fail("host allocation failed");
}
// Bring one copy up to date with the other.
static void update(Buffer& b,bool onDevice,Context* scope=nullptr) {
  if (b.bytes) {
    copyBytes(b.copy(onDevice).data,b.copy(!onDevice).data,b.bytes,onDevice,scope);
    auto& m=deviceMemory();
    (onDevice?m.sent:m.fetched)+=b.bytes;
  }
  b.copy(onDevice).version=b.version;
}

// Take the device's copy from the buffer which has been without views for
// longest. A view lasts as long as its execution context, and a context waits
// for its kernels, so no device work uses the copy. Moving a buffer leaves its
// version alone: its halos stay valid, and ranks need not move the same ones.
static bool evict() {
  auto& m=deviceMemory();
  if (m.resting.empty()) return false;
  Buffer& b=*m.resting.front();
  if (b.current(b.device) && !b.current(b.host)) {
    if (!b.host.data) allocateHost(b);
    update(b,false);
  }
  unrest(b);
  freeDevice(b.device.data,b.bytes);
  b.device=Copy();
  ++m.evictions;
  return true;
}
static bool reclaim() { return releaseSpare() || evict(); }

// Ranks of a node which get the same name share a device. The numbers of devices
// do not tell, as a launcher can show each rank a different one. SYCL has no
// portable name, and its ranks count as having a device each.
extern "C" void qcomm_device_name(char* name,int size) {
#if defined(EX_HIP) || defined(EX_CUDA)
  (void)runtime();
  int device=0;
  check(REMIX_GPU(GetDevice)(&device));
  check(REMIX_GPU(DeviceGetPCIBusId)(name,size,device));
#else
  (void)name; (void)size;
#endif
}

// Bytes to keep on the device. Open views can take more.
static size_t deviceLimit() {
  static const size_t limit=[] {
    if (const char* text=std::getenv("REMIX_DEVICE_MEMORY")) {
      char* end=nullptr;
      errno=0;
      size_t n=std::strtoull(text,&end,10);
      const char* units="KMG";
      const char* unit=*end?std::strchr(units,std::toupper(*end)):nullptr;
      const int shift=unit?10*int(unit-units+1):0;
      if (errno || !std::isdigit(*text) || (*end && (!unit || end[1])) ||
          n>(SIZE_MAX>>shift)) fail("invalid REMIX_DEVICE_MEMORY");
      return n<<shift;
    }
    // Leave a tenth of the device to its driver and to MPI.
    size_t total=0;
#if defined(EX_HIP) || defined(EX_CUDA)
    size_t available=0;
    check(REMIX_GPU(MemGetInfo)(&available,&total));
#elif defined(EX_SYCL)
    total=runtime().queue.get_device().get_info<sycl::info::device::global_mem_size>();
#endif
    return total/10*9/size_t(qcomm_info(4));
  }();
  return limit;
}
static bool overLimit(size_t more=0) {
  const auto& m=deviceMemory();
  return m.used+m.idle+more>deviceLimit();
}
static void* allocateDevice(size_t bytes) {
  Lock lock(stateLock);
  auto& m=deviceMemory();
  ++m.requests;
  void* p=nullptr;
  while (!(p=takeSpare(bytes))) {
    if (overLimit(bytes) && reclaim()) continue;
    if ((p=driverAllocate(bytes))) break;
    if (!reclaim()) fail("out of device memory: open views and halos use all of it");
  }
  m.used+=bytes;
  m.peak=std::max(m.peak,m.used);
  return p;
}

// The returned address is valid until the buffer is closed.
static void* openBuffer(Buffer& b,bool onDevice,Mode mode,Context* scope=nullptr) {
  Copy &here=b.copy(onDevice), &there=b.copy(!onDevice);
  if (b.writer || (mode!=Mode::Read && (here.views || there.views)))
    fail("conflicting field views");
  if (mode!=Mode::WriteDiscard && b.empty()) fail("reading uninitialized field storage");
  if (onDevice) unrest(b);
  if (!here.data && b.bytes) {
    if (onDevice) here.data=allocateDevice(b.bytes);
    else allocateHost(b);
  }
  if (mode!=Mode::WriteDiscard && !b.current(here)) update(b,onDevice,onDevice?scope:nullptr);
  if (mode!=Mode::Read) {
    here.version=++b.version;
    b.writer=true;
  }
  ++here.views;
  return here.data;
}
// All work which uses the opened copy must be complete.
static void closeBuffer(Buffer& b,bool onDevice,Mode mode) {
  --b.copy(onDevice).views;
  if (mode!=Mode::Read) b.writer=false;
  if (!onDevice || b.device.views || !b.device.data) return;
  rest(b);
  while (overLimit() && reclaim()) {}
}
static void release(Buffer* b) {
  if (--b->refs) return;
  unrest(*b);
  freeDevice(b->device.data,b->bytes);
  if (b->ownsHost) std::free(b->host.data);
  delete b;
}

extern "C" void* remix_buffer_new(int64_t bytes) {
  if (bytes<0) fail("invalid buffer size");
  return new Buffer(size_t(bytes));
}
// The caller keeps this memory and does not change it.
extern "C" void* remix_buffer_share(void* host,int64_t bytes) {
  auto* b=new Buffer(size_t(bytes));
  b->ownsHost=false;
  b->host.data=host;
  b->host.version=b->version;
  return b;
}
extern "C" void remix_buffer_free(void* ptr) {
  if (!ptr) return;
  Lock lock(stateLock);
  release(static_cast<Buffer*>(ptr));
}
extern "C" int64_t remix_buffer_id(void* ptr) { return static_cast<Buffer*>(ptr)->identity; }
extern "C" int64_t remix_buffer_version(void* ptr) {
  Lock lock(stateLock);
  return static_cast<Buffer*>(ptr)->version;
}
extern "C" bool remix_buffer_on_device(void* ptr) {
  Lock lock(stateLock);
  const auto& b=*static_cast<Buffer*>(ptr);
  return b.current(b.device);
}
extern "C" bool remix_buffer_ready(void* ptr) {
  Lock lock(stateLock);
  return ptr && !static_cast<Buffer*>(ptr)->empty();
}
extern "C" void remix_buffer_clear(void* ptr) {
  Lock lock(stateLock);
  auto* b=static_cast<Buffer*>(ptr);
  if (!b || b->host.views || b->device.views) fail("changing parity with a live field view");
  ++b->version;
}
// For native operations which complete before they close the buffer.
extern "C" void* remix_buffer_open(void* ptr,bool onDevice,int64_t mode) {
  Lock lock(stateLock);
  return openBuffer(*static_cast<Buffer*>(ptr),onDevice,Mode(mode));
}
extern "C" void remix_buffer_close(void* ptr,bool onDevice,int64_t mode) {
  Lock lock(stateLock);
  closeBuffer(*static_cast<Buffer*>(ptr),onDevice,Mode(mode));
}
extern "C" int64_t remix_memory_info(int64_t item) {
  Lock lock(stateLock);
  const auto& m=deviceMemory();
  switch (item) {
    case 0: return int64_t(m.used);
    case 1: return int64_t(m.idle);
    case 2: return int64_t(m.peak);
#if defined(EX_CPU)
    case 3: return 0;
#else
    case 3: return int64_t(std::min<size_t>(deviceLimit(),INT64_MAX));
#endif
    case 4: return int64_t(m.sent);
    case 5: return int64_t(m.fetched);
    case 6: return m.requests;
    case 7: return m.reused;
    case 8: return m.evictions;
  }
  fail("unknown device memory inquiry");
}
