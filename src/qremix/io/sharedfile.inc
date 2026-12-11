/*
file: src/qremix/io/sharedfile.inc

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

// Files shared by all ranks. Every function is collective and either succeeds
// on every rank or fails on every rank.
#include "siteplan.hpp"

#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace {
struct SharedFile {
  std::string path,temporary;
  int file=-1;
};
std::string fileProblem;

// Fail everywhere if a rank has a problem. The first such rank explains it.
bool succeeded(Fabric& f,std::string problem) {
  int mine=problem.empty()?f.size:f.rank,first=mine;
  checkMpi(MPI_Allreduce(&mine,&first,1,MPI_INT,MPI_MIN,f.world));
  if(first==f.size) return true;
  int n=int(problem.size());
  checkMpi(MPI_Bcast(&n,1,MPI_INT,first,f.world));
  problem.resize(n);
  checkMpi(MPI_Bcast(problem.data(),n,MPI_CHAR,first,f.world));
  fileProblem=problem;
  return false;
}
std::string systemProblem(int number) {
  return number<0?"the file ends early":number?std::strerror(number):"";
}
uint64_t mix(uint64_t key,uint64_t value) { return (key^value)*1099511628211ULL; }

// A new file is written under another name and takes its own once complete.
// It gets the permissions of any other new file.
std::string makeTemporary(SharedFile& s) {
  std::error_code ec;
  const auto parent=std::filesystem::path(s.path).parent_path();
  if(!parent.empty()) std::filesystem::create_directories(parent,ec);
  if(ec) return ec.message();
  s.temporary=s.path+".remix-XXXXXX";
  s.file=mkstemp(s.temporary.data());
  if(s.file<0) { s.temporary.clear(); return std::strerror(errno); }
  const mode_t mask=umask(0); umask(mask);
  fchmod(s.file,0666&~mask);
  return {};
}
}

extern "C" const char* qcomm_date() {
  static char text[32];
  const time_t now=time(nullptr);
  struct tm parts;
  std::strftime(text,sizeof text,"%a %b %d %H:%M:%S %Y UTC",gmtime_r(&now,&parts));
  return text;
}
extern "C" const char* qcomm_file_problem() { return fileProblem.c_str(); }

// Modes: 0 reads a file, 1 replaces it when it is closed, 2 updates in place.
extern "C" void* qcomm_file_open(const char* path,int64_t mode) {
  auto& f=active();
  auto s=std::make_unique<SharedFile>();
  s->path=path;
  uint64_t key=14695981039346656037ULL;
  for(unsigned char c:s->path) key=mix(key,c);
  agree(f,Operation::FileOpen,mode,key,0,true);
  std::string problem;
  if(path[0]==0) problem="empty file name";
  else if(f.rank==0) {
    // The first rank creates a new file before the others open it.
    if(mode==1) problem=makeTemporary(*s);
    else s->file=open(path,mode==0?O_RDONLY:O_RDWR|O_CREAT,0666);
    if(problem.empty() && s->file<0) problem=std::strerror(errno);
  }
  if(!succeeded(f,problem)) return nullptr;
  if(mode==1) {
    int n=int(s->temporary.size());
    checkMpi(MPI_Bcast(&n,1,MPI_INT,0,f.world));
    s->temporary.resize(n);
    checkMpi(MPI_Bcast(s->temporary.data(),n,MPI_CHAR,0,f.world));
  }
  const auto& name=mode==1?s->temporary:s->path;
  if(f.rank!=0) s->file=open(name.c_str(),mode==0?O_RDONLY:O_RDWR);
  if(succeeded(f,s->file<0?std::strerror(errno):"")) return s.release();
  if(s->file>=0) close(s->file);
  if(mode==1 && f.rank==0) unlink(s->temporary.c_str());
  return nullptr;
}

extern "C" bool qcomm_file_close(void* handle,bool publish) {
  auto& f=active();
  std::unique_ptr<SharedFile> s(static_cast<SharedFile*>(handle));
  agree(f,Operation::FileClose,publish);
  const bool ok=succeeded(f,close(s->file)?std::strerror(errno):"");
  if(s->temporary.empty()) return ok;
  std::string problem;
  if(f.rank==0) {
    if(ok && publish && std::rename(s->temporary.c_str(),s->path.c_str()))
      problem=std::strerror(errno);
    if(!ok || !publish || !problem.empty()) unlink(s->temporary.c_str());
  }
  return succeeded(f,problem) && ok;
}

extern "C" int64_t qcomm_file_size(void* handle) {
  auto& f=active();
  int64_t size=0;
  struct stat info;
  if(f.rank==0 && !fstat(static_cast<SharedFile*>(handle)->file,&info)) size=info.st_size;
  checkMpi(MPI_Bcast(&size,1,MPI_INT64_T,0,f.world));
  return size;
}

// The first rank moves these bytes. A read gives them to every rank.
extern "C" bool qcomm_file_bytes(void* handle,int64_t offset,void* data,int64_t n,bool writing) {
  auto& f=active();
  auto& s=*static_cast<SharedFile*>(handle);
  agree(f,Operation::FileBytes,offset,n,writing);
  if(n<0 || n>INT_MAX || offset<0) error("invalid byte range in a file");
  std::string problem;
  if(f.rank==0) problem=systemProblem(remix_file_move(s.file,data,n,offset,writing));
  if(!succeeded(f,problem)) return false;
  if(!writing) checkMpi(MPI_Bcast(data,int(n),MPI_BYTE,0,f.world));
  return true;
}

namespace {
// One rank's part of a region, in rows along the first axis.
struct Box {
  int64_t start[8],local[8];

  // How many of its rows come before this row of the file
  int64_t before(const SitePlan& p,int64_t row) const {
    int64_t below=1,count=1,found=0;
    for(int d=1;d<p.rank;++d) { below*=p.extent[d]; count*=local[d]; }
    if(row>=below) return count;
    for(int d=int(p.rank)-1;d>0 && count;--d) {
      below/=p.extent[d]; count/=local[d];
      const int64_t x=row/below%p.extent[d]-start[d];
      found+=std::clamp<int64_t>(x,0,local[d])*count;
      if(x<0 || x>=local[d]) break;
    }
    return found;
  }
  // The row of the file that is this one of its rows
  int64_t place(const SitePlan& p,int64_t row) const {
    int64_t result=0,weight=1;
    for(int d=1;d<p.rank;++d) {
      result+=(start[d]+row%local[d])*weight; row/=local[d]; weight*=p.extent[d];
    }
    return result;
  }
};

// The ranks' sites are interleaved in the file. Every rank is in charge of a
// part of the file, and the others trade sites with it, some rows at a time.
std::string trade(Fabric& f,int file,int64_t offset,const SitePlan& p,bool writing,
                  SiteSums* sums) {
  Box mine;
  std::copy_n(p.start,8,mine.start); std::copy_n(p.local,8,mine.local);
  std::vector<Box> boxes(f.size);
  checkMpi(MPI_Allgather(&mine,sizeof mine,MPI_BYTE,boxes.data(),sizeof mine,MPI_BYTE,f.world));

  int64_t rows=1;
  for(int d=1;d<p.rank;++d) rows*=p.extent[d];
  const int64_t rowBytes=p.extent[0]*p.siteBytes,part=(rows+f.size-1)/f.size;
  // Pieces of 4 MiB stay in the cache, and file systems still like them.
  const int64_t step=std::clamp<int64_t>((int64_t(1)<<22)/rowBytes,1,part);
  MPI_Datatype site;
  checkMpi(MPI_Type_contiguous(int(p.siteBytes),MPI_BYTE,&site));
  checkMpi(MPI_Type_commit(&site));

  std::vector<int> ours(f.size),oursAt(f.size),theirs(f.size),theirsAt(f.size);
  std::vector<unsigned char> image,traded,stretch(step*rowBytes);
  std::string problem;
  for(int64_t done=0;done<part;done+=step) {
    // The rows that a rank in charge of them moves in this turn
    const auto first=[&](int rank) { return std::min(rows,rank*part+done); };
    const auto past=[&](int rank) { return std::min(rows,rank*part+std::min(part,done+step)); };
    const int64_t begin=first(f.rank),end=std::max(begin,past(f.rank));
    int64_t here=0,there=0;
    for(int r=0;r<f.size;++r) {
      oursAt[r]=int(here); theirsAt[r]=int(there);
      ours[r]=int((mine.before(p,past(r))-mine.before(p,first(r)))*mine.local[0]);
      theirs[r]=int((boxes[r].before(p,end)-boxes[r].before(p,begin))*boxes[r].local[0]);
      here+=ours[r]; there+=theirs[r];
    }
    if(image.size()<size_t(here*p.siteBytes)) image.resize(here*p.siteBytes);
    if(traded.size()<size_t(there*p.siteBytes)) traded.resize(there*p.siteBytes);

    const auto images=[&] {
      for(int r=0;r<f.size;++r) if(ours[r])
        remix_site_image(&p,&image[oursAt[r]*p.siteBytes],mine.before(p,first(r)),
                         mine.before(p,past(r)),writing,sums);
    };
    const auto arrange=[&] {
      for(int r=0;r<f.size;++r) {
        const Box& box=boxes[r];
        const int64_t bytes=box.local[0]*p.siteBytes,from=box.before(p,begin);
        for(int64_t i=0;i*box.local[0]<theirs[r];++i) {
          auto* const a=&traded[theirsAt[r]*p.siteBytes+i*bytes];
          auto* const b=&stretch[(box.place(p,from+i)-begin)*rowBytes+box.start[0]*p.siteBytes];
          if(writing) std::memcpy(b,a,bytes); else std::memcpy(a,b,bytes);
        }
      }
    };
    const auto move=[&] {
      if(problem.empty()) problem=systemProblem(remix_file_move(
        file,stretch.data(),(end-begin)*rowBytes,offset+begin*rowBytes,writing));
    };
    if(writing) {
      images();
      checkMpi(MPI_Alltoallv(image.data(),ours.data(),oursAt.data(),site,
                             traded.data(),theirs.data(),theirsAt.data(),site,f.world));
      arrange(); move();
    } else {
      move(); arrange();
      checkMpi(MPI_Alltoallv(traded.data(),theirs.data(),theirsAt.data(),site,
                             image.data(),ours.data(),oursAt.data(),site,f.world));
      images();
    }
  }
  checkMpi(MPI_Type_free(&site));
  return problem;
}
}

// Move the sites of a region to or from its image at a byte offset.
extern "C" bool qcomm_file_sites(void* handle,int64_t offset,const SitePlan* plan,
                                 bool writing,SiteSums* sums) {
  auto& f=active();
  const int file=static_cast<SharedFile*>(handle)->file;
  const auto& p=*plan;
  uint64_t key=mix(mix(uint64_t(p.rank),p.siteBytes),offset);
  int64_t volume=1,count=1,position=0;
  bool contiguous=true,partial=false;
  for(int d=0;d<p.rank;++d) {
    if(p.extent[d]<1 || p.extent[d]>INT_MAX || p.local[d]<0 || p.start[d]<0 ||
       p.start[d]>p.extent[d]-p.local[d]) error("invalid region of a file");
    if(partial && p.local[d]>1) contiguous=false;
    partial|=p.local[d]<p.extent[d];
    position+=p.start[d]*volume;
    volume=int64_t(product(volume,p.extent[d])); count*=p.local[d];
    key=mix(key,p.extent[d]);
  }
  if(p.siteBytes<1 || p.siteBytes>INT_MAX ||
     volume>(std::numeric_limits<int64_t>::max()-offset)/p.siteBytes)
    error("region exceeds the range of a file");
  agree(f,Operation::FileSites,key,writing,p.checks,true);
  int interleaved=!contiguous && count>0;
  checkMpi(MPI_Allreduce(MPI_IN_PLACE,&interleaved,1,MPI_INT,MPI_MAX,f.world));
  std::string problem;
  if(interleaved) problem=trade(f,file,offset,p,writing,sums);
  else if(count)
    problem=systemProblem(remix_site_stream(plan,file,offset+position*p.siteBytes,writing,sums));
  if(!succeeded(f,problem)) return false;
  uint32_t* const words=&sums->siteA;
  static_assert(sizeof(SiteSums)==6*sizeof(uint32_t));
  checkMpi(MPI_Allreduce(MPI_IN_PLACE,words,5,MPI_UINT32_T,MPI_BXOR,f.world));
  checkMpi(MPI_Allreduce(MPI_IN_PLACE,words+5,1,MPI_UINT32_T,MPI_SUM,f.world));
  return true;
}
