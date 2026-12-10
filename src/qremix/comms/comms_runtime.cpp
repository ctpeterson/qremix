/*
file: src/qremix/comms/comms_runtime.cpp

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

// MPI-3 shared domains are discovered from the communicator, independently of
// rank ordering. Each exchange is synchronous and called by the MPI main thread.
//
// Sending traffic within a node through shared memory or device IPC follows
// Grid (https://github.com/paboyle/Grid). See ATTRIBUTION.md.
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#if defined(OPEN_MPI) && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include <thread>

extern "C" {
int qcomm_gpu_api();
void remix_execution_init();
void* qcomm_buffer_alloc(size_t,bool);
void qcomm_buffer_free(void*,bool);
void qcomm_copy(void*,const void*,size_t,bool,bool);
bool qcomm_ipc_export(unsigned char*,void*);
void* qcomm_ipc_open(const unsigned char*);
void qcomm_ipc_close(void*);
void qcomm_map(void*,void*,const int64_t*,size_t,size_t,size_t,size_t,bool,bool);
void qcomm_join_local();
void qcomm_local_layouts(const void*,void*,const int64_t*,const int64_t*,size_t,size_t,size_t,size_t,size_t,bool);
}
namespace {
struct Fabric {
  MPI_Comm world=MPI_COMM_NULL, node=MPI_COMM_NULL;
  MPI_Win window=MPI_WIN_NULL;
  unsigned char* shared=nullptr;
  size_t sharedCapacity=0;
  std::thread::id owner;
  bool ownsMpi=false, closed=false, useLocal=true, useIpc=true, gpuAware=false, checkOrder=false;
  uint64_t lastPlan=0;
  int rank=0, size=1, localRank=0, localSize=1;
  std::vector<int> members, localOf;
  std::array<int64_t,3> bytes{}; // received through shared host memory, IPC, global MPI
};
Fabric& fabric() { static Fabric instance; return instance; }
[[noreturn]] void error(const char* msg) {
  std::fprintf(stderr,"remix communication error: %s\n",msg);
  int initialized=0,finalized=0;
  MPI_Initialized(&initialized); MPI_Finalized(&finalized);
  if (initialized && !finalized) MPI_Abort(MPI_COMM_WORLD,1);
  std::abort();
}
void checkMpi(int rc) {
  if (rc==MPI_SUCCESS) return;
  char msg[MPI_MAX_ERROR_STRING]; int n;
  MPI_Error_string(rc,msg,&n); error(msg);
}
void checkWorldSize(int size) {
  const char* expected=std::getenv("REMIX_EXPECT_RANKS");
  // Hydra also gives directly launched processes a PMI connection and job size.
  // A process that could not join that job can come up as a singleton.
  if (!expected && size==1 && std::getenv("PMI_FD") && std::getenv("PMI_RANK"))
    expected=std::getenv("PMI_SIZE");
  if (!expected) return;

  int ranks=0;
  const char* end=expected+std::strlen(expected);
  const auto parsed=std::from_chars(expected,end,ranks);
  if (parsed.ec!=std::errc{} || parsed.ptr!=end || ranks<1)
    error("expected MPI rank count must be a positive integer");
  if (size!=ranks) {
    char message[192];
    std::snprintf(message,sizeof(message),
      "requested %d MPI ranks, MPI_COMM_WORLD has %d. Check that the launcher supports the linked MPI library.",
      ranks,size);
    error(message);
  }
}
void requireOwner(const Fabric& f) {
  if(f.world!=MPI_COMM_NULL && f.owner!=std::this_thread::get_id()) {
    // MPI_THREAD_FUNNELED forbids even reporting through MPI on this thread.
    std::fputs("remix communication error: MPI operation outside its initializing thread\n",stderr);
    std::abort();
  }
}
bool gpuAwareMpi() {
  const char* option=std::getenv("REMIX_GPU_AWARE_MPI");
  if(option && !std::strcmp(option,"0")) return false;
  const bool force=option && !std::strcmp(option,"1");
  if(option && !force && std::strcmp(option,"auto")) error("REMIX_GPU_AWARE_MPI requires auto, 0 or 1");
  const int backend=qcomm_gpu_api();
  if(!backend) return false;
  int supported=-1;
#if defined(MPIX_CUDA_AWARE_SUPPORT)
  if(backend==1) supported=MPIX_Query_cuda_support();
#endif
#if defined(MPIX_ROCM_AWARE_SUPPORT)
  if(backend==2) supported=MPIX_Query_rocm_support();
#endif
  if(force && supported==0) error("MPI reports that this accelerator transport is unsupported");
  // Some MPI vendors have no capability query. An explicit operator selection
  // is required before passing an accelerator allocation to such an MPI.
  return supported>0 || force;
}
enum class Operation:uint64_t {Barrier, Sum, Region, Broadcast, DeclarePlan, MakeRoute, MakeGather, MakeScatter, Shift, FileOpen, FileChannel, FileClose, Finalize};
// Optional preflight shares the same collective signature for every operation,
// so participants that enter different QrEmiX operations fail before posting data.
void agree(Fabric& f,Operation op,uint64_t a=0,uint64_t b=0,uint64_t c=0,bool required=false) {
  if(f.size==1 || (!required && !f.checkOrder)) return;
  std::array<uint64_t,4> mine{uint64_t(op),a,b,c},root=mine;
  checkMpi(MPI_Bcast(root.data(),4,MPI_UINT64_T,0,f.world));
  if(root!=mine) error("collective order or arguments differ across ranks");
}
void finish() {
  auto& f=fabric();
  if (f.world==MPI_COMM_NULL) return;
  requireOwner(f);
  int finalized; MPI_Finalized(&finalized);
  if (!finalized) {
    agree(f,Operation::Finalize);
    if(f.window!=MPI_WIN_NULL) {
      checkMpi(MPI_Win_unlock_all(f.window)); checkMpi(MPI_Win_free(&f.window));
    }
    checkMpi(MPI_Comm_free(&f.node));
    checkMpi(MPI_Comm_free(&f.world));
    if (f.ownsMpi) checkMpi(MPI_Finalize());
  }
  f.world=MPI_COMM_NULL; f.closed=true;
}
Fabric& active() {
  auto& f=fabric();
  if (f.closed) error("communicator used after finalization");
  if (f.world!=MPI_COMM_NULL) {
    requireOwner(f);
    int done; MPI_Finalized(&done);
    if(done) error("communicator used after external MPI finalization");
    return f;
  }
  int init,done; MPI_Initialized(&init); MPI_Finalized(&done);
  if (done) error("MPI already finalized");
  if (!init) {
    int provided;
    checkMpi(MPI_Init_thread(nullptr,nullptr,MPI_THREAD_FUNNELED,&provided));
    if (provided<MPI_THREAD_FUNNELED) error("MPI_THREAD_FUNNELED required");
    f.ownsMpi=true;
  } else {
    int main,level; checkMpi(MPI_Is_thread_main(&main)); checkMpi(MPI_Query_thread(&level));
    if (!main || level<MPI_THREAD_FUNNELED) error("MPI must be initialized with MPI_THREAD_FUNNELED on the main thread");
  }
  f.owner=std::this_thread::get_id();
  checkMpi(MPI_Comm_dup(MPI_COMM_WORLD,&f.world));
  checkMpi(MPI_Comm_set_errhandler(f.world,MPI_ERRORS_RETURN));
  checkMpi(MPI_Comm_rank(f.world,&f.rank)); checkMpi(MPI_Comm_size(f.world,&f.size));
  checkWorldSize(f.size);
  checkMpi(MPI_Comm_split_type(f.world,MPI_COMM_TYPE_SHARED,f.rank,MPI_INFO_NULL,&f.node));
  checkMpi(MPI_Comm_rank(f.node,&f.localRank)); checkMpi(MPI_Comm_size(f.node,&f.localSize));
  f.members.resize(f.localSize); f.localOf.assign(f.size,-1);
  checkMpi(MPI_Allgather(&f.rank,1,MPI_INT,f.members.data(),1,MPI_INT,f.node));
  for (int i=0;i<f.localSize;++i) f.localOf[f.members[i]]=i;
  const char* local=std::getenv("REMIX_LOCAL_TRANSPORT");
  if (local && std::strcmp(local,"auto") && std::strcmp(local,"shared") && std::strcmp(local,"mpi"))
    error("REMIX_LOCAL_TRANSPORT requires auto, shared or mpi");
  f.useLocal=!local || std::strcmp(local,"mpi");
  f.useIpc=!local || !std::strcmp(local,"auto");
  int capability=gpuAwareMpi(),common=0;
  checkMpi(MPI_Allreduce(&capability,&common,1,MPI_INT,MPI_MIN,f.world));
  f.gpuAware=common;
  const char* checked=std::getenv("REMIX_CHECK_COLLECTIVES");
  f.checkOrder=checked && std::strcmp(checked,"1")==0;
  int opt=f.useLocal+2*f.useIpc+4*f.checkOrder,lo,hi;
  checkMpi(MPI_Allreduce(&opt,&lo,1,MPI_INT,MPI_MIN,f.world));
  checkMpi(MPI_Allreduce(&opt,&hi,1,MPI_INT,MPI_MAX,f.world));
  if (lo!=hi) error("transport options differ across ranks");
  std::atexit(finish);
  return f;
}

size_t product(size_t a,size_t b) {
  if (b && a>std::numeric_limits<size_t>::max()/b) error("halo size overflow");
  return a*b;
}
struct Buffer {
  void* p=nullptr; bool device=false;
  Buffer(size_t bytes,bool gpu): p(qcomm_buffer_alloc(bytes,gpu)), device(gpu) {}
  ~Buffer(){qcomm_buffer_free(p,device);}
  Buffer(const Buffer&)=delete;
};
unsigned char* at(void* p,size_t offset) {
  return static_cast<unsigned char*>(p)+offset;
}
struct Slots {
  std::vector<int64_t> host;
  void* device=nullptr;
  const int64_t* data(bool gpu) {
    if (!gpu) return host.data();
    if (!device && !host.empty()) {
      size_t n=product(host.size(),sizeof(int64_t));
      device=qcomm_buffer_alloc(n,true);
      qcomm_copy(device,host.data(),n,true,false);
    }
    return static_cast<const int64_t*>(device);
  }
  ~Slots(){qcomm_buffer_free(device,true);}
};
struct Schedule {
  std::vector<int64_t> count,offset;
  int64_t total=0;
  explicit Schedule(int size): count(size),offset(size) {}
  void prefix() {
    for(size_t i=0;i<count.size();++i) {
      offset[i]=total;
      if(count[i]<0 || count[i]>INT64_MAX-total) error("halo index table overflow");
      total+=count[i];
    }
  }
};
struct PointPlan {
  Schedule send,recv;
  std::vector<int64_t> remoteOffset;
  uint64_t id=0;
  bool nodeTraffic=false, fullDestination=false;
  // Indexed by physical layout: lexicographic (0), packed (1).
  std::array<Slots,2> localSrc,localDst,outgoing,incoming;
  explicit PointPlan(int size):send(size),recv(size),remoteOffset(size){}
};
// Every receive is size-checked. A payload or index table larger than MPI's
// int count range is split into ordered chunks on the private communicator.
struct Pending {
  MPI_Request handle;
  int receivedCount; // negative for a send
  MPI_Datatype type;
};
void transfer(MPI_Comm comm,std::vector<Pending>& pending,bool send,int peer,
              void* buffer,size_t count,MPI_Datatype type=MPI_BYTE,size_t width=1) {
  auto* buf=static_cast<unsigned char*>(buffer);
  while(count) {
    const int n=int(std::min<size_t>(count,INT_MAX));
    Pending r{MPI_REQUEST_NULL,send?-1:n,type};
    if(send) checkMpi(MPI_Isend(buf,n,type,peer,0,comm,&r.handle));
    else checkMpi(MPI_Irecv(buf,n,type,peer,0,comm,&r.handle));
    pending.push_back(r); buf+=size_t(n)*width; count-=n;
  }
}
void complete(std::vector<Pending>& pending) {
  for(auto& r:pending) {
    MPI_Status s;
    checkMpi(MPI_Wait(&r.handle,&s));
    if(r.receivedCount>=0) {
      int count; checkMpi(MPI_Get_count(&s,r.type,&count));
      if(count!=r.receivedCount) error("incomplete neighbor message");
    }
  }
}
} // namespace

extern "C" void qcomm_init(){ (void)active(); remix_execution_init(); }
extern "C" void qcomm_finalize(){ finish(); }
extern "C" void qcomm_barrier(){ auto& f=active(); agree(f,Operation::Barrier); checkMpi(MPI_Barrier(f.world)); }
extern "C" void qcomm_declare(int64_t points,int64_t sourceParity) { agree(active(),Operation::DeclarePlan,points,sourceParity,0,true); }
extern "C" int64_t qcomm_info(int64_t item){
  auto& f=active();
  switch(item){case 0:return f.rank;case 1:return f.size;case 2:return f.localRank;case 3:return f.localSize;}
  error("unknown communicator inquiry");
}
extern "C" int64_t qcomm_node_of(int64_t peer) {
  auto& f=active(); if(peer<0 || peer>=f.size) error("invalid peer rank");
  return f.localOf[peer];
}
extern "C" int64_t qcomm_bytes(int64_t kind) {
  if (kind<0 || kind>=3) error("unknown transport");
  return active().bytes[kind];
}
extern "C" void qcomm_reduction(void* data,int64_t n,int64_t kind,int64_t op) {
  auto& f=active();
  agree(f,Operation::Sum,n,kind,op);
  const MPI_Datatype types[]={MPI_DOUBLE,MPI_FLOAT,MPI_INT64_T,MPI_INT32_T,MPI_UINT64_T,MPI_UINT32_T};
  const size_t widths[]={8,4,8,4,8,4};
  const MPI_Op operators[]={MPI_SUM,MPI_MIN,MPI_MAX,MPI_BXOR};
  if(kind<0 || kind>=6 || n<0 || op<0 || op>3 || (op==3 && kind<2))
    error("invalid numeric reduction");
  auto* p=static_cast<unsigned char*>(data);
  while(n) {
    int chunk=int(std::min<int64_t>(n,INT_MAX));
    checkMpi(MPI_Allreduce(MPI_IN_PLACE,p,chunk,types[kind],operators[op],f.world));
    n-=chunk; p+=size_t(chunk)*widths[kind];
  }
}

extern "C" void qcomm_sum(void* data,int64_t n,int64_t kind) {
  qcomm_reduction(data,n,kind,0);
}

// By default the local entries request values from remote sites. Reversing
// this schedule lets a source prescribe its destinations (a scatter).
extern "C" void* qcomm_make_map(int64_t nLocal, int64_t nRemote, int64_t rows,
                                const int64_t* local, const int64_t* owner, const int64_t* remote,
                                const int64_t* localPacked, const int64_t* remotePacked,
                                uint64_t signature, int64_t scatter) {
  auto& f=active();
  const auto op=scatter?Operation::MakeScatter:(local?Operation::MakeGather:Operation::MakeRoute);
  agree(f,op,nLocal,nRemote,signature,true);
  if(nLocal<=0 || nRemote<=0 || rows<0 || uint64_t(rows)>SIZE_MAX/sizeof(int64_t))
    error("invalid transfer volume");
  auto* p=new PointPlan(f.size);
  p->id=++f.lastPlan;
  auto localSlot=[&](int64_t j){ return local ? local[j] : j; };
  for(int64_t j=0;j<rows;++j) {
    const auto slot=localSlot(j);
    if(owner[j]<0 || owner[j]>=f.size || remote[j]<0 || remote[j]>=nRemote ||
       slot<0 || slot>=nLocal) error("invalid transfer mapping");
    if(owner[j]==f.rank) {
      p->localSrc[0].host.push_back(remote[j]);
      p->localDst[0].host.push_back(slot);
      p->localSrc[1].host.push_back(remotePacked[remote[j]]);
      p->localDst[1].host.push_back(localPacked[slot]);
    } else ++p->recv.count[owner[j]];
  }
  checkMpi(MPI_Alltoall(p->recv.count.data(),1,MPI_INT64_T,p->send.count.data(),1,MPI_INT64_T,f.world));
  p->recv.prefix(); p->send.prefix();
  std::vector<int64_t> next=p->recv.offset;
  std::vector<int64_t> request(p->recv.total);
  for(auto& s:p->incoming) s.host.resize(p->recv.total);
  for(int64_t i=0;i<rows;++i) {
    if(owner[i]==f.rank) continue;
    int64_t pos=next[owner[i]]++;
    request[pos]=remote[i];
    p->incoming[0].host[pos]=localSlot(i);
    p->incoming[1].host[pos]=localPacked[localSlot(i)];
  }
  p->outgoing[0].host.resize(p->send.total);
  std::vector<Pending> maps;
  for(int r=0;r<f.size;++r) if(p->send.count[r]) {
    auto* dest=p->outgoing[0].host.data()+p->send.offset[r];
    transfer(f.world,maps,false,r,dest,p->send.count[r],MPI_INT64_T,sizeof(int64_t));
  }
  for(int r=0;r<f.size;++r) if(p->recv.count[r]) {
    auto* src=request.data()+p->recv.offset[r];
    transfer(f.world,maps,true,r,src,p->recv.count[r],MPI_INT64_T,sizeof(int64_t));
  }
  complete(maps);
  for(auto s:p->outgoing[0].host) {
    if(s<0 || s>=nRemote) error("received invalid remote slot");
    p->outgoing[1].host.push_back(remotePacked[s]);
  }
  if(scatter) {
    std::swap(p->send,p->recv);
    for(int order=0;order<2;++order) {
      p->outgoing[order].host.swap(p->incoming[order].host);
      p->localSrc[order].host.swap(p->localDst[order].host);
    }
  }
  const int64_t destSize=scatter?nRemote:nLocal;
  // Ordinary shifts are bijective by construction. User mappings must write
  // each selected destination once, including collisions from remote ranks.
  if(local || rows==0) {
    std::vector<bool> seen(destSize);
    for(auto* slots:{&p->localDst[0],&p->incoming[0]}) for(auto i:slots->host) {
      if(seen[i]) error("two coordinate transfers write the same destination");
      seen[i]=true;
    }
  }
  p->fullDestination=p->localDst[0].host.size()+p->recv.total==uint64_t(destSize);
  checkMpi(MPI_Alltoall(p->send.offset.data(),1,MPI_INT64_T,p->remoteOffset.data(),1,MPI_INT64_T,f.world));
  if(f.localSize>1 && f.useLocal) {
    int traffic=0,node=0;
    for(int r:f.members) traffic|=(p->recv.count[r]!=0 || p->send.count[r]!=0);
    checkMpi(MPI_Allreduce(&traffic,&node,1,MPI_INT,MPI_MAX,f.node));
    p->nodeTraffic=node!=0;
  }
  return p;
}
extern "C" void* qcomm_make_plan(int64_t n,const int64_t* owners,const int64_t* sources,
                                const int64_t* packed,uint64_t signature) {
  return qcomm_make_map(n,n,n,nullptr,owners,sources,packed,packed,signature,0);
}
extern "C" bool qcomm_map_full(void* p){ return static_cast<PointPlan*>(p)->fullDestination; }
extern "C" void qcomm_free_plan(void* p){delete static_cast<PointPlan*>(p);}

namespace {
struct IpcPacket { unsigned char valid=0, handle[64]{}; };
// Grow the collective node window only when a rank needs more space. The
// allocation belongs to the communicator, independent of plan lifetimes.
void reserveShared(Fabric& f,size_t length) {
  int resize=f.window==MPI_WIN_NULL || f.sharedCapacity<length, any=0;
  checkMpi(MPI_Allreduce(&resize,&any,1,MPI_INT,MPI_MAX,f.node));
  if(!any) return;
  if(f.window!=MPI_WIN_NULL) {
    checkMpi(MPI_Win_unlock_all(f.window)); checkMpi(MPI_Win_free(&f.window));
  }
  f.sharedCapacity=std::max(length,f.sharedCapacity);
  if(f.sharedCapacity>size_t(std::numeric_limits<MPI_Aint>::max())) error("shared halo window too large");
  checkMpi(MPI_Win_allocate_shared(MPI_Aint(f.sharedCapacity),1,MPI_INFO_NULL,f.node,&f.shared,&f.window));
  checkMpi(MPI_Win_lock_all(0,f.window));
}
void localExchange(Fabric& f, PointPlan& p, Buffer& send, Buffer& recv,size_t bytes) {
  if (!p.nodeTraffic) return;
  std::vector<IpcPacket> handles(f.localSize);
  IpcPacket mine;
  if (f.useIpc && send.device && send.p)
    mine.valid=qcomm_ipc_export(mine.handle,send.p);
  if (f.useIpc) checkMpi(MPI_Allgather(&mine,sizeof(mine),MPI_BYTE,handles.data(),
                                        sizeof(mine),MPI_BYTE,f.node));
  // If opening a peer fails (for example because devices lack P2P access),
  // only that direction requires a host shared-memory slot.
  std::vector<int> need(f.localSize,0),publish(f.localSize);
  std::vector<void*> mapped(f.localSize,nullptr);
  for(int i=0;i<f.localSize;++i) {
    const int r=f.members[i];
    if(!p.recv.count[r]) continue;
    if(recv.device && handles[i].valid) mapped[i]=qcomm_ipc_open(handles[i].handle);
    need[i]=mapped[i]==nullptr;
  }
  checkMpi(MPI_Alltoall(need.data(),1,MPI_INT,publish.data(),1,MPI_INT,f.node));
  std::vector<int64_t> offset(f.localSize),remoteOffset(f.localSize);
  int64_t total=0;
  for(int i=0;i<f.localSize;++i) {
    offset[i]=total;
    if(publish[i]) total+=p.send.count[f.members[i]];
  }
  int hasShared,localShared=total!=0;
  checkMpi(MPI_Allreduce(&localShared,&hasShared,1,MPI_INT,MPI_MAX,f.node));
  if(hasShared) {
    checkMpi(MPI_Alltoall(offset.data(),1,MPI_INT64_T,remoteOffset.data(),1,MPI_INT64_T,f.node));
    reserveShared(f,product(total,bytes));
    for(int i=0;i<f.localSize;++i) if(publish[i]) {
      const int r=f.members[i];
      qcomm_copy(f.shared+offset[i]*bytes,at(send.p,p.send.offset[r]*bytes),
                 p.send.count[r]*bytes,false,send.device);
    }
    checkMpi(MPI_Win_sync(f.window));
    checkMpi(MPI_Barrier(f.node));
    checkMpi(MPI_Win_sync(f.window));
  }
  for(int i=0;i<f.localSize;++i) {
    const int r=f.members[i];
    const int64_t count=p.recv.count[r];
    if(!count) continue;
    const size_t n=count*bytes;
    unsigned char* dst=at(recv.p,p.recv.offset[r]*bytes);
    if(mapped[i]) {
      qcomm_copy(dst,at(mapped[i],p.remoteOffset[r]*bytes),n,true,true);
      qcomm_ipc_close(mapped[i]); f.bytes[1]+=n;
    } else {
      MPI_Aint cap; int unit; void* base;
      checkMpi(MPI_Win_shared_query(f.window,i,&cap,&unit,&base));
      if(unit!=1 || size_t(cap)<size_t(remoteOffset[i])*bytes+n) error("invalid shared window extent");
      qcomm_copy(dst,at(base,remoteOffset[i]*bytes),n,recv.device,false);
      f.bytes[0]+=n;
    }
  }
  // The sender may now free its IPC allocation, and all loads from peer
  // windows are complete prior to unlock/free even for MPI's separate model.
  if(hasShared) checkMpi(MPI_Win_sync(f.window));
  checkMpi(MPI_Barrier(f.node));
}
}

extern "C" void qcomm_apply_map(void* handle,void* src,void* dst,int64_t siteBytes,int64_t leaf,
                                int64_t srcLanes,int64_t dstLanes,int64_t srcOrder,
                                int64_t dstOrder,int64_t onGpu) {
  auto& f=active(); auto& p=*static_cast<PointPlan*>(handle);
  if(!src || !dst || src==dst || siteBytes<=0 || leaf<=0 || siteBytes%leaf ||
     srcLanes<=0 || dstLanes<=0 || srcOrder<0 || srcOrder>1 || dstOrder<0 || dstOrder>1) error("invalid halo field representation");
  agree(f,Operation::Shift,p.id,siteBytes,leaf);
  const size_t bytes=size_t(siteBytes);
  const bool gpu=onGpu!=0;
  Buffer send(product(p.send.total,bytes),gpu),recv(product(p.recv.total,bytes),gpu);
  auto& out=p.outgoing[srcOrder]; auto& in=p.incoming[dstOrder];
  qcomm_map(src,send.p,out.data(gpu),out.host.size(),bytes,leaf,srcLanes,gpu,true);
  auto global=[&](int r){return !f.useLocal || f.localOf[r]<0;};
  bool stage=gpu && !f.gpuAware,stageSend=false,stageRecv=false;
  for(int r=0;r<f.size;++r) if(global(r)) {
    stageSend |= stage && p.send.count[r]; stageRecv |= stage && p.recv.count[r];
  }
  Buffer sendHost(stageSend?product(p.send.total,bytes):0,false);
  Buffer recvHost(stageRecv?product(p.recv.total,bytes):0,false);
  std::vector<Pending> requests;
  for(int r=0;r<f.size;++r) if(global(r) && p.recv.count[r])
    transfer(f.world,requests,false,r,at(stage?recvHost.p:recv.p,p.recv.offset[r]*bytes),p.recv.count[r]*bytes);
  for(int r=0;r<f.size;++r) if(global(r) && p.send.count[r]) {
    size_t offset=p.send.offset[r]*bytes,n=p.send.count[r]*bytes;
    auto* wire=at(stage?sendHost.p:send.p,offset);
    if(stage) qcomm_copy(wire,at(send.p,offset),n,false,true);
    transfer(f.world,requests,true,r,wire,n);
  }
  auto& from=p.localSrc[srcOrder]; auto& to=p.localDst[dstOrder];
  qcomm_local_layouts(src,dst,from.data(gpu),to.data(gpu),from.host.size(),bytes,leaf,srcLanes,dstLanes,gpu);
  localExchange(f,p,send,recv,bytes);
  complete(requests);
  for(int r=0;r<f.size;++r) if(global(r) && p.recv.count[r]) {
    size_t offset=p.recv.offset[r]*bytes,n=p.recv.count[r]*bytes;
    if(stage) qcomm_copy(at(recv.p,offset),at(recvHost.p,offset),n,true,false);
    f.bytes[2]+=n;
  }
  qcomm_map(dst,recv.p,in.data(gpu),in.host.size(),bytes,leaf,dstLanes,gpu,false);
  if(gpu && !from.host.empty()) qcomm_join_local();
}

extern "C" void qcomm_apply(void* p,void* src,void* dst,int64_t bytes,int64_t leaf,
                            int64_t lanes,int64_t order,int64_t gpu) {
  qcomm_apply_map(p,src,dst,bytes,leaf,lanes,lanes,order,order,gpu);
}

extern "C" void qcomm_bcast_u64(uint64_t* value,int64_t root) {
  auto& f=active();
  agree(f,Operation::Broadcast,root);
  if(root<0 || root>=f.size) error("invalid broadcast root");
  checkMpi(MPI_Bcast(value,1,MPI_UINT64_T,int(root),f.world));
}

#include "../io/mpi_fieldio.inc"

extern "C" void qcomm_bcast_number(void* value,int64_t kind,int64_t root) {
  auto& f=active();
  const MPI_Datatype types[]={MPI_DOUBLE,MPI_FLOAT,MPI_INT64_T,MPI_INT32_T,MPI_UINT64_T,MPI_UINT32_T};
  if(kind<0 || kind>=6 || root<0 || root>=f.size) error("invalid numeric broadcast");
  agree(f,Operation::Broadcast,root,kind,2);
  checkMpi(MPI_Bcast(value,1,types[kind],int(root),f.world));
}

extern "C" void qcomm_bcast_bytes(void* buffer,int64_t bytes,int64_t root) {
  auto& f=active();
  agree(f,Operation::Broadcast,root,bytes,1);
  if(root<0 || root>=f.size || bytes<0) error("invalid byte broadcast");
  auto* p=static_cast<unsigned char*>(buffer);
  while(bytes) {
    const int n=int(std::min<int64_t>(INT_MAX,bytes));
    checkMpi(MPI_Bcast(p,n,MPI_BYTE,int(root),f.world));
    p+=n; bytes-=n;
  }
}
