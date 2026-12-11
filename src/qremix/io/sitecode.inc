/*
file: src/qremix/io/sitecode.inc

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

// Translate sites between a field's storage and their image in a file. One
// pass over each site changes the precision and byte order of its numbers,
// takes it out of its SIMD word and computes its checksums.
#include "siteplan.hpp"

#include <unistd.h>

namespace siteio {
using Byte=unsigned char;

// binary16, rounded to the nearest even number
struct Half { uint16_t bits; };
double widen(Half h) {
  const int exponent=(h.bits>>10)&31,fraction=h.bits&1023;
  double x=exponent==31?(fraction?NAN:INFINITY):
    exponent?std::ldexp(1024+fraction,exponent-25):std::ldexp(fraction,-24);
  return h.bits>>15?-x:x;
}
Half narrow(double x) {
  const double size=std::fabs(x);
  int bits=0x7e00;
  if(size>=65520) bits=0x7c00;
  else if(size<std::ldexp(1,-14)) bits=int(std::nearbyint(std::ldexp(size,24)));
  else if(size==size) {
    const int exponent=std::ilogb(size);
    bits=(exponent+14)*1024+int(std::nearbyint(std::ldexp(size,10-exponent)));
  }
  return Half{uint16_t(bits|(std::signbit(x)?0x8000:0))};
}

template<class To,class From> To convert(From x) {
  if constexpr(std::is_same<To,From>::value) return x;
  else if constexpr(std::is_same<From,Half>::value) return To(widen(x));
  else if constexpr(std::is_same<To,Half>::value) return narrow(double(x));
  else return To(x);
}

template<class T,bool Swap> T load(const Byte* p) {
  T x;
  if constexpr(!Swap || sizeof(T)==1) std::memcpy(&x,p,sizeof(T));
  else if constexpr(sizeof(T)==2) {
    uint16_t w; std::memcpy(&w,p,2); w=__builtin_bswap16(w); std::memcpy(&x,&w,2);
  } else if constexpr(sizeof(T)==4) {
    uint32_t w; std::memcpy(&w,p,4); w=__builtin_bswap32(w); std::memcpy(&x,&w,4);
  } else {
    uint64_t w; std::memcpy(&w,p,8); w=__builtin_bswap64(w); std::memcpy(&x,&w,8);
  }
  return x;
}
template<class T,bool Swap> void store(Byte* p,T x) {
  if constexpr(Swap) x=load<T,true>(reinterpret_cast<const Byte*>(&x));
  std::memcpy(p,&x,sizeof(T));
}

// Copy n numbers that lie `stride` bytes apart in memory and adjacent in the
// file.
using Copy=void(*)(Byte* memory,int64_t stride,Byte* image,int64_t n);
template<class Memory,class Stored,bool Swap,bool Writing>
void copy(Byte* memory,int64_t stride,Byte* image,int64_t n) {
  for(int64_t i=0;i<n;++i,memory+=stride,image+=sizeof(Stored)) {
    if constexpr(Writing)
      store<Stored,Swap>(image,convert<Stored>(load<Memory,false>(memory)));
    else store<Memory,false>(memory,convert<Memory>(load<Stored,Swap>(image)));
  }
}

template<class F> auto numberType(int64_t kind,F f) {
  switch(kind) {
    case 0: return f(Half{});
    case 1: return f(float{});
    case 2: return f(double{});
    case 3: return f(int8_t{});
    case 4: return f(int16_t{});
    case 5: return f(int32_t{});
    case 6: return f(int64_t{});
    case 7: return f(uint8_t{});
    case 8: return f(uint16_t{});
    case 9: return f(uint32_t{});
    default: return f(uint64_t{});
  }
}
Copy copier(int64_t memory,int64_t stored,bool swap,bool writing) {
  return numberType(memory,[=](auto m) {
    return numberType(stored,[=](auto s) -> Copy {
      using M=decltype(m); using S=decltype(s);
      if(swap) return writing?copy<M,S,true,true>:copy<M,S,true,false>;
      return writing?copy<M,S,false,true>:copy<M,S,false,false>;
    });
  });
}

// CRC-32 of a byte followed by 0 to 15 zero bytes
using CrcTable=std::array<std::array<uint32_t,256>,16>;
constexpr CrcTable makeCrcTable() {
  CrcTable t{};
  for(uint32_t i=0;i<256;++i) {
    uint32_t c=i;
    for(int k=0;k<8;++k) c=c&1?(c>>1)^0xedb88320u:c>>1;
    t[0][i]=c;
  }
  for(int j=1;j<16;++j)
    for(int i=0;i<256;++i) t[j][i]=(t[j-1][i]>>8)^t[0][t[j-1][i]&255];
  return t;
}
constexpr CrcTable crcTable=makeCrcTable();

uint32_t crc32(uint32_t crc,const Byte* p,int64_t n) {
  for(;n>=16;n-=16,p+=16) {
    Byte b[16]; std::memcpy(b,p,16);
    for(int i=0;i<4;++i) b[i]^=Byte(crc>>(8*i));
    crc=0;
    for(int i=0;i<16;++i) crc^=crcTable[15-i][b[i]];
  }
  for(;n;--n,++p) crc=(crc>>8)^crcTable[0][(crc^*p)&255];
  return crc;
}
// Multiply two polynomials modulo the CRC's. Bit 31 is the constant term.
uint32_t crcProduct(uint32_t a,uint32_t b) {
  uint32_t c=0;
  for(;a;a<<=1,b=b&1?(b>>1)^0xedb88320u:b>>1) if(a>>31) c^=b;
  return c;
}
uint32_t crcBeforeZeros(uint32_t crc,uint64_t zeros) {
  for(uint32_t power=0x00800000u;zeros;zeros>>=1,power=crcProduct(power,power))
    if(zeros&1) crc=crcProduct(power,crc);
  return crc;
}
uint32_t rotate(uint32_t x,int64_t n) { return n?(x<<n)|(x>>(32-n)):x; }

struct Run { Copy copy; int64_t field,offset,stride,count,bytes; };

class Rows {
  const SitePlan& p;
  const bool writing;
  std::vector<Run> runs;
  int64_t weight[8],volume=1;
  const int64_t *dense[8],*packed[8];
 public:
  int64_t count=1,bytes; // rows on this rank, and bytes in each

  Rows(const SitePlan& plan,bool write):p(plan),writing(write),bytes(plan.local[0]*plan.siteBytes) {
    for(int64_t d=0,entries=0;d<p.rank;++d) {
      weight[d]=volume; volume*=p.extent[d];
      dense[d]=p.dense+entries; packed[d]=p.packed+entries;
      entries+=p.local[d]*(d==0 && p.parity>=0?2:1);
      if(d || !p.local[0]) count*=p.local[d];
    }
    for(int64_t i=0;i<p.runs;++i) {
      const SiteNumbers& n=p.numbers[i];
      const SiteStorage& f=p.fields[n.field];
      const auto size=[](int64_t kind) {
        return numberType(kind,[](auto x) { return int64_t(sizeof x); });
      };
      const bool split=f.lanes>1 && f.leaf==size(n.memory);
      runs.push_back({copier(n.memory,n.stored,p.swapped,writing),n.field,n.offset,
                      (split?f.lanes:1)*size(n.memory),n.count,n.count*size(n.stored)});
    }
  }

  void copy(Byte* image,int64_t r,SiteSums& sums) const {
    int64_t slots[2]{},position=p.start[0],odd=p.parity,rest=r;
    for(int64_t d=1;d<p.rank;++d) {
      const int64_t x=rest%p.local[d]; rest/=p.local[d];
      slots[0]+=dense[d][x]; slots[1]+=packed[d][x];
      position+=(p.start[d]+x)*weight[d]; odd+=p.start[d]+x;
    }
    for(int64_t i=0;i<p.local[0];++i) {
      Byte* const site=image+i*p.siteBytes;
      // One parity's sites are every other one of the row in memory.
      const int64_t x=p.parity<0?i:2*i+(odd&1);
      const int64_t slot[2]={slots[0]+dense[0][x],slots[1]+packed[0][x]};
      if(writing) copySite(site,slot);
      if(p.checks) check(site,position+i,sums);
      if(!writing) copySite(site,slot);
    }
    if(p.checks&CheckStream)
      sums.stream^=crcBeforeZeros(crc32(0,image,bytes),
                                  (volume-position-p.local[0])*p.siteBytes);
  }

 private:
  void copySite(Byte* site,const int64_t* slot) const {
    for(const Run& run:runs) {
      const SiteStorage& f=p.fields[run.field];
      const int64_t s=slot[f.lanes>1],component=run.offset/f.leaf;
      run.copy(f.data+(s/f.lanes*f.bytes+component*f.leaf)*f.lanes+
                 s%f.lanes*f.leaf+run.offset%f.leaf,run.stride,site,run.count);
      site+=run.bytes;
    }
  }

  void check(const Byte* site,int64_t position,SiteSums& sums) const {
    if(p.checks&CheckSites) {
      const uint32_t crc=~crc32(~0u,site,p.siteBytes);
      sums.siteA^=rotate(crc,position%29); sums.siteB^=rotate(crc,position%31);
    }
    if(p.checks&(CheckWords|CheckMilc)) {
      const int64_t n=p.siteBytes/4;
      for(int64_t k=0,a=position*n%29,b=position*n%31;k<n;++k) {
        const uint32_t w=p.swapped?load<uint32_t,true>(site+4*k):load<uint32_t,false>(site+4*k);
        sums.words+=w; sums.milcA^=rotate(w,a); sums.milcB^=rotate(w,b);
        if(++a==29) a=0;
        if(++b==31) b=0;
      }
    }
  }
};

void combine(SiteSums& sums,const SiteSums& part) {
#pragma omp critical
  {
    sums.siteA^=part.siteA; sums.siteB^=part.siteB; sums.milcA^=part.milcA;
    sums.milcB^=part.milcB; sums.stream^=part.stream; sums.words+=part.words;
  }
}
}

extern "C" int remix_file_move(int file,void* data,int64_t n,int64_t offset,bool writing) {
  constexpr int64_t piece=int64_t(1)<<22;
  std::atomic<int> problem{0};
#pragma omp parallel for schedule(static) if(n>piece)
  for(int64_t start=0;start<n;start+=piece) {
    auto* p=static_cast<char*>(data)+start;
    int64_t at=offset+start,left=std::min(piece,n-start);
    while(left && !problem) {
      const ssize_t moved=writing?pwrite(file,p,left,at):pread(file,p,left,at);
      if(moved<0 && errno==EINTR) continue;
      if(moved<=0) { problem=moved?errno:-1; break; }
      p+=moved; at+=moved; left-=moved;
    }
  }
  return problem;
}

extern "C" void remix_site_image(const SitePlan* plan,unsigned char* image,
                                 int64_t first,int64_t past,bool writing,
                                 SiteSums* sums) {
  const siteio::Rows rows(*plan,writing);
#pragma omp parallel
  {
    SiteSums mine{};
#pragma omp for schedule(static) nowait
    for(int64_t r=first;r<past;++r) rows.copy(image+(r-first)*rows.bytes,r,mine);
    siteio::combine(*sums,mine);
  }
}

// Every thread moves its own pieces, small enough to stay in its cache.
extern "C" int remix_site_stream(const SitePlan* plan,int file,int64_t offset,
                                 bool writing,SiteSums* sums) {
  const siteio::Rows rows(*plan,writing);
  const int64_t step=std::max<int64_t>(1,(int64_t(1)<<20)/std::max<int64_t>(1,rows.bytes));
  std::atomic<int> problem{0};
#pragma omp parallel
  {
    SiteSums mine{};
    std::vector<unsigned char> image(step*rows.bytes);
#pragma omp for schedule(static) nowait
    for(int64_t first=0;first<rows.count;first+=step) {
      const int64_t past=std::min(rows.count,first+step);
      const auto copy=[&] {
        for(int64_t r=first;r<past;++r) rows.copy(&image[(r-first)*rows.bytes],r,mine);
      };
      if(problem) continue;
      if(writing) copy();
      const int issue=remix_file_move(file,image.data(),(past-first)*rows.bytes,
                                       offset+first*rows.bytes,writing);
      if(issue) problem=issue;
      else if(!writing) copy();
    }
    siteio::combine(*sums,mine);
  }
  return problem;
}
