/*
file: src/qremix/field/reduction.inc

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

// Each (component, tile) owns one partial. All backends use the same binary
// tree and combine tiles in ascending order before the MPI collective.
namespace remix_reduction {
constexpr int tile = 256;

#if defined(EX_HIP) || defined(EX_CUDA)
#define REMIX_REDUCE_HD __host__ __device__
#else
#define REMIX_REDUCE_HD
#endif

template<class T> struct Input {
  const T* values;
  int64_t sites, components, lanes, blocks, planes;
  // Plane prefix sums followed by the storage index of each member. A null
  // map is the contiguous all-site reduction.
  const int64_t* planeMap;

  REMIX_REDUCE_HD T threadSum(int64_t group, int thread) const {
    const int64_t block = group % blocks, component = (group / blocks) % components;
    const int64_t plane = group / blocks / components;
    const int64_t begin = planeMap ? planeMap[plane] : 0;
    const int64_t end = planeMap ? planeMap[plane+1] : sites;
    T total{};
    for (int64_t i = begin + block*tile + thread; i < end; i += blocks*tile) {
      const int64_t site = planeMap ? planeMap[planes + 1 + i] : i;
      const int64_t offset = ((site/lanes)*components + component)*lanes + site%lanes;
      total += values[offset];
    }
    return total;
  }
};

#if defined(EX_HIP) || defined(EX_CUDA)
template<class T> __global__ void reduceKernel(Input<T> input, T* partial) {
  __shared__ T work[tile];
  int i = threadIdx.x;
  work[i] = input.threadSum(blockIdx.x,i);
  for (int width = tile/2; width; width /= 2) {
    __syncthreads();
    if (i < width) work[i] += work[i+width];
  }
  if (i == 0) partial[blockIdx.x] = work[0];
}
#endif

template<class T>
static void sum(const void* values, int64_t sites, int64_t components,
                int64_t lanes, bool device, void* output, int64_t planes = 1,
                int64_t largest = 0, const int64_t* planeMap = nullptr) {
  const int64_t blocks = std::min<int64_t>(((planeMap ? largest : sites)-1)/tile+1,256);
  if (planes > INT64_MAX / components / blocks) fail("reduction result too large");
  const int64_t groups = planes*components*blocks;
  const Input<T> input{static_cast<const T*>(values),sites,components,lanes,blocks,planes,planeMap};
  std::vector<T> partial(groups);
  if (!device) {
    #pragma omp parallel for schedule(static) if(groups > 1)
    for (int64_t group = 0; group < groups; ++group) {
      T work[tile];
      for (int i=0; i<tile; ++i) work[i] = input.threadSum(group,i);
      for (int width=tile/2; width; width/=2)
        for (int i=0; i<width; ++i) work[i] += work[i+width];
      partial[group] = work[0];
    }
  } else {
    const size_t bytes = size_t(groups)*sizeof(T);
    T* tmp = static_cast<T*>(allocateDevice(bytes));
#if defined(EX_HIP) || defined(EX_CUDA)
    reduceKernel<<<groups,tile,0,runtime().stream>>>(input,tmp);
    check(REMIX_GPU(GetLastError)());
    check(REMIX_GPU(MemcpyAsync)(partial.data(),tmp,bytes,REMIX_GPU(MemcpyDeviceToHost),runtime().stream));
    check(REMIX_GPU(StreamSynchronize)(runtime().stream));
    check(REMIX_GPU(Free)(tmp));
#elif defined(EX_SYCL)
    auto& queue = runtime().queue;
    queue.submit([&](sycl::handler& h) {
      sycl::local_accessor<T,1> work(sycl::range<1>(tile),h);
      h.parallel_for(sycl::nd_range<1>(size_t(groups)*tile,tile),[=](sycl::nd_item<1> item) {
        int i = item.get_local_linear_id();
        size_t g = item.get_group_linear_id();
        work[i] = input.threadSum(g,i);
        for (int width=tile/2; width; width/=2) {
          item.barrier(sycl::access::fence_space::local_space);
          if (i < width) work[i] += work[i+width];
        }
        if (i == 0) tmp[g] = work[0];
      });
    });
    queue.memcpy(partial.data(),tmp,bytes).wait_and_throw();
    sycl::free(tmp,queue);
#else
    fail("device reduction on CPU backend");
#endif
  }
  for (int64_t c=0; c<planes*components; ++c) {
    T total{};
    for (int64_t b=0; b<blocks; ++b) total += partial[c*blocks+b];
    std::memcpy(static_cast<unsigned char*>(output)+c*sizeof(T),&total,sizeof(T));
  }
}
#undef REMIX_REDUCE_HD
}

extern "C" void remix_sum_components(const void* values, int64_t sites,
      int64_t components, int64_t lanes, bool device, bool integral, void* output) {
  if (sites<=0 || components<=0 || lanes<=0 || sites%lanes) fail("invalid reduction shape");
  try {
    if (integral) remix_reduction::sum<uint64_t>(values,sites,components,lanes,device,output);
    else remix_reduction::sum<double>(values,sites,components,lanes,device,output);
  } catch (const std::exception& e) { fail(e.what()); }
}

extern "C" void remix_sum_slices(const void* values, int64_t sites, int64_t components,
      int64_t lanes, bool device, bool integral, int64_t planes, const int64_t* map, void* output) {
  if (sites<=0 || components<=0 || lanes<=0 || sites%lanes || planes<=0 ||
      map[0]!=0 || map[planes]!=sites) fail("invalid slice reduction shape");
  try {
    int64_t largest = 0;
    for (int64_t p=0; p<planes; ++p) largest = std::max(largest,map[p+1]-map[p]);
    int64_t* uploaded = nullptr;
    if (device) {
      const size_t bytes = (size_t(planes)+1+size_t(sites))*sizeof(int64_t);
      uploaded = static_cast<int64_t*>(allocateDevice(bytes));
      qcomm_copy(uploaded,map,bytes,true,false);
    }
    const int64_t* indices = device ? uploaded : map;
    if (integral) remix_reduction::sum<uint64_t>(values,sites,components,lanes,device,output,planes,largest,indices);
    else remix_reduction::sum<double>(values,sites,components,lanes,device,output,planes,largest,indices);
    if (uploaded) qcomm_buffer_free(uploaded,true);
  } catch (const std::exception& e) { fail(e.what()); }
}
