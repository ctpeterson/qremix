/*
file: src/qremix/io/mpi_fieldio.inc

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

// MPI's subarray filetype maps each local rectangular block into a NumPy
// C-order channel. Repetition advances by a complete global channel.
#include <filesystem>
#include <string>
#include <unistd.h>

namespace {
struct ArrayFile {
  MPI_File file=MPI_FILE_NULL;
  MPI_Datatype sample=MPI_DATATYPE_NULL, block=MPI_DATATYPE_NULL;
  std::string output, temporary;
  int64_t remaining=0, samples=0;
  int width=0;
};
}
extern "C" void* qcomm_array_open(const char* path,int64_t rank,const int64_t* shape,
                                  const int64_t* local,const int64_t* origin,
                                  int64_t width,int64_t channels,int64_t writing,int* issue) {
  auto& f=active(); auto* a=new ArrayFile;
  if(!path || !*path || rank<1 || rank>8 || channels<1 ||
     (width!=1 && width!=4 && width!=8)) error("invalid distributed array descriptor");
  int sizes[8],sub[8],start[8];
  size_t bytes=product(channels,width),localCount=1;
  for(int i=0;i<rank;++i) {
    if(shape[i]<1 || shape[i]>INT_MAX || local[i]<1 || local[i]>shape[i] ||
       origin[i]<0 || origin[i]>shape[i]-local[i]) error("invalid MPI file subarray");
    sizes[i]=int(shape[i]); sub[i]=int(local[i]); start[i]=int(origin[i]);
    bytes=product(bytes,shape[i]); localCount=product(localCount,local[i]);
  }
  if(bytes>size_t(std::numeric_limits<MPI_Offset>::max())) error("array exceeds MPI file offset range");
  a->remaining=channels; a->width=int(width); a->samples=int64_t(localCount);
  std::string name=path;
  agree(f,Operation::FileOpen,width,channels,writing,true);
  if(f.size>1) {
    std::array<int64_t,9> axes{};
    axes[0]=rank; std::copy(shape,shape+rank,axes.begin()+1);
    auto masterAxes=axes;
    checkMpi(MPI_Bcast(masterAxes.data(),9,MPI_INT64_T,0,f.world));
    if(masterAxes!=axes) error("global array shape differs across ranks");
    if(name.size()>INT_MAX) error("field path too long");
    int length=int(name.size()); checkMpi(MPI_Bcast(&length,1,MPI_INT,0,f.world));
    std::string masterName=name; masterName.resize(length);
    checkMpi(MPI_Bcast(masterName.data(),length,MPI_CHAR,0,f.world));
    if(name!=masterName) error("field path differs across ranks");
  }
  *issue=0;
  if(!writing) {
    if(f.rank==0) {
      std::error_code ec;
      const auto actual=std::filesystem::file_size(name,ec);
      if(ec) *issue=2;
      else if(actual!=bytes) *issue=1;
    }
    checkMpi(MPI_Bcast(issue,1,MPI_INT,0,f.world));
    if(*issue) { delete a; return nullptr; }
  }
  if(writing) {
    // Publish the complete set of channels together, including on overwrite.
    a->output=name;
    if(f.rank==0) {
      std::filesystem::path parent=std::filesystem::path(name).parent_path();
      std::error_code ec;
      if(!parent.empty()) std::filesystem::create_directories(parent,ec);
      if(ec) error(ec.message().c_str());
      a->temporary=name+".remix-XXXXXX";
      int fd=mkstemp(a->temporary.data());
      if(fd<0 || close(fd)!=0) error("could not create output file");
    }
    int len=int(a->temporary.size()); checkMpi(MPI_Bcast(&len,1,MPI_INT,0,f.world));
    a->temporary.resize(len);
    checkMpi(MPI_Bcast(a->temporary.data(),len,MPI_CHAR,0,f.world));
    name=a->temporary;
  }
  checkMpi(MPI_File_open(f.world,name.c_str(),writing?MPI_MODE_WRONLY:MPI_MODE_RDONLY,
                         MPI_INFO_NULL,&a->file));
  checkMpi(MPI_File_set_errhandler(a->file,MPI_ERRORS_RETURN));
  if(writing) checkMpi(MPI_File_set_size(a->file,MPI_Offset(bytes)));
  else {
    MPI_Offset actual; checkMpi(MPI_File_get_size(a->file,&actual));
    if(actual!=MPI_Offset(bytes)) {
      checkMpi(MPI_File_close(&a->file)); *issue=1; delete a; return nullptr;
    }
  }
  checkMpi(MPI_Type_contiguous(int(width),MPI_BYTE,&a->sample));
  checkMpi(MPI_Type_commit(&a->sample));
  checkMpi(MPI_Type_create_subarray(int(rank),sizes,sub,start,MPI_ORDER_C,a->sample,&a->block));
  checkMpi(MPI_Type_commit(&a->block));
  checkMpi(MPI_File_set_view(a->file,0,a->sample,a->block,"native",MPI_INFO_NULL));
  return a;
}

extern "C" void qcomm_array_channel(void* handle,void* data,int64_t count) {
  auto& a=*static_cast<ArrayFile*>(handle);
  agree(active(),Operation::FileChannel,a.remaining,count);
  if(count!=a.samples || a.remaining<=0) error("incompatible field channel size");
  auto* p=static_cast<unsigned char*>(data);
  while(count) {
    int n=int(std::min<int64_t>(count,INT_MAX)); MPI_Status status;
    if(a.output.empty()) checkMpi(MPI_File_read_all(a.file,p,n,a.sample,&status));
    else checkMpi(MPI_File_write_all(a.file,p,n,a.sample,&status));
    int got; checkMpi(MPI_Get_count(&status,a.sample,&got));
    if(got!=n) error("incomplete collective field transfer");
    p+=size_t(n)*a.width; count-=n;
  }
  --a.remaining;
}
extern "C" void qcomm_array_close(void* handle) {
  auto* a=static_cast<ArrayFile*>(handle); auto& f=active();
  agree(f,Operation::FileClose);
  if(a->remaining) error("incomplete field channel set");
  checkMpi(MPI_File_close(&a->file));
  checkMpi(MPI_Type_free(&a->block)); checkMpi(MPI_Type_free(&a->sample));
  if(!a->output.empty()) {
    if(f.rank==0 && std::rename(a->temporary.c_str(),a->output.c_str())!=0)
      error("could not publish field file");
    checkMpi(MPI_Barrier(f.world));
  }
  delete a;
}

// Read or update a rectangular, dimension-zero-fastest record at a byte
// offset. Every participant enters the same collective calls, including
// ranks whose local box has no intersection with the record.
extern "C" int qcomm_region(const char* path, int64_t nd, const int64_t* extent,
                            const int64_t* local, const int64_t* origin,
                            int64_t width, int64_t offset, bool writing, bool checked,
                            uint64_t signature, void* buffer, uint32_t* crc) {
  auto& f=active();
  uint64_t key=signature;
  for(const char* c=path;*c;++c) key=(key^uint8_t(*c))*1099511628211ULL;
  agree(f,Operation::Region,key,offset,uint64_t(width)*4+2*writing+checked,true);
  int size[8]{},sub[8]{},start[8]{};
  if(nd<1 || nd>8 || width<1 || width>INT_MAX || offset<0)
    error("invalid binary region");
  int64_t volume=1,count=1;
  for(int d=0;d<nd;++d) {
    if(extent[d]<=0 || extent[d]>INT_MAX || local[d]<0 || local[d]>extent[d] ||
       origin[d]<0 || origin[d]>extent[d]-local[d]) error("invalid region extent");
    size[d]=int(extent[d]); sub[d]=int(local[d]); start[d]=int(origin[d]);
    if(volume>INT64_MAX/extent[d]) error("region volume overflow");
    volume*=extent[d]; count*=local[d];
  }
  if(volume>(INT64_MAX-offset-(checked?4:0))/width) error("region exceeds file offset range");
  MPI_Offset footer=MPI_Offset(offset+volume*width);
  MPI_File file;
  int rc=MPI_File_open(f.world,path,writing?MPI_MODE_WRONLY|MPI_MODE_CREATE:MPI_MODE_RDONLY,
                       MPI_INFO_NULL,&file);
  if(rc!=MPI_SUCCESS) return 2;
  checkMpi(MPI_File_set_errhandler(file,MPI_ERRORS_RETURN));
  if(!writing) {
    MPI_Offset length;
    checkMpi(MPI_File_get_size(file,&length));
    if(length<footer+(checked?4:0)) { checkMpi(MPI_File_close(&file)); return 1; }
  }
  MPI_Datatype site,block;
  checkMpi(MPI_Type_contiguous(int(width),MPI_BYTE,&site));
  checkMpi(MPI_Type_commit(&site));
  if(count) {
    checkMpi(MPI_Type_create_subarray(int(nd),size,sub,start,MPI_ORDER_FORTRAN,site,&block));
    checkMpi(MPI_Type_commit(&block));
  } else block=site;
  checkMpi(MPI_File_set_view(file,offset,site,block,"native",MPI_INFO_NULL));

  int64_t maximum=count;
  checkMpi(MPI_Allreduce(MPI_IN_PLACE,&maximum,1,MPI_INT64_T,MPI_MAX,f.world));
  auto* p=static_cast<unsigned char*>(buffer);
  int issue=0;
  for(int64_t done=0;done<maximum;) {
    int limit=int(std::min<int64_t>(INT_MAX,maximum-done));
    int n=int(std::min<int64_t>(limit,std::max<int64_t>(0,count-done)));
    MPI_Status status;
    rc=writing?MPI_File_write_all(file,p,n,site,&status):MPI_File_read_all(file,p,n,site,&status);
    int got;
    if(rc!=MPI_SUCCESS) issue=2;
    else if(MPI_Get_count(&status,site,&got)!=MPI_SUCCESS || got!=n) issue=2;
    p+=size_t(n)*width; done+=limit;
  }
  if(checked) {
    checkMpi(MPI_File_set_view(file,0,MPI_BYTE,MPI_BYTE,"native",MPI_INFO_NULL));
    unsigned char tag[4]{};
    if(writing) for(int i=0;i<4;++i) tag[i]=uint8_t(*crc>>(24-i*8));
    MPI_Status status;
    const int n=f.rank==0?4:0;
    rc=writing?MPI_File_write_at_all(file,footer,tag,n,MPI_BYTE,&status):
               MPI_File_read_at_all(file,footer,tag,n,MPI_BYTE,&status);
    int got;
    if(rc!=MPI_SUCCESS) issue=2;
    else if(MPI_Get_count(&status,MPI_BYTE,&got)!=MPI_SUCCESS || got!=n) issue=2;
    if(!writing) {
      checkMpi(MPI_Bcast(tag,4,MPI_BYTE,0,f.world));
      *crc=(uint32_t(tag[0])<<24)|(uint32_t(tag[1])<<16)|(uint32_t(tag[2])<<8)|tag[3];
    }
  }
  if(MPI_File_close(&file)!=MPI_SUCCESS) issue=2;
  if(count) checkMpi(MPI_Type_free(&block));
  checkMpi(MPI_Type_free(&site));
  checkMpi(MPI_Allreduce(MPI_IN_PLACE,&issue,1,MPI_INT,MPI_MAX,f.world));
  return issue;
}
