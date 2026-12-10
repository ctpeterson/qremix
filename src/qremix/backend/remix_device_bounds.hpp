/*
file: src/qremix/backend/remix_device_bounds.hpp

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

#pragma once
#include <stdint.h>
#include <stdbool.h>

#if defined(EX_HIP) || defined(EX_CUDA)
#define REMIX_BOUNDS_FN __host__ __device__ inline
#else
#define REMIX_BOUNDS_FN static inline
#endif

// A failing device check terminates the kernel. The context surfaces the error
// when it waits. The host executable retains Nimony's ordinary diagnostics.
REMIX_BOUNDS_FN void remix_invalid_index() {
#ifdef __CUDA_ARCH__
  asm("trap;");
#else
  __builtin_trap();
#endif
}
REMIX_BOUNDS_FN int64_t remix_nimIcheckB(int64_t i,int64_t max) {
  if (i < 0 || i > max) remix_invalid_index();
  return i;
}
REMIX_BOUNDS_FN int64_t remix_nimIcheckAB(int64_t i,int64_t min,int64_t max) {
  if (i < min || i > max) remix_invalid_index();
  return i-min;
}
REMIX_BOUNDS_FN uint64_t remix_nimUcheckB(uint64_t i,uint64_t max) {
  if (i > max) remix_invalid_index();
  return i;
}
REMIX_BOUNDS_FN uint64_t remix_nimUcheckAB(uint64_t i,uint64_t min,uint64_t max) {
  if (i < min || i > max) remix_invalid_index();
  return i-min;
}
REMIX_BOUNDS_FN void remix_shadow_access(void* ptr,int64_t offset,int64_t bytes,int64_t leaf,
                                          int64_t lanes,int64_t lane,bool writing) {
  if (!ptr) return;
  unsigned char* flags=(unsigned char*)ptr+offset;
  if (lane<0) { lanes=1; lane=0; }
  for (int64_t c=0; c<bytes; c+=leaf) {
    unsigned char* at=flags+c*lanes+lane*leaf;
    for (int64_t b=0; b<leaf; ++b) {
      if (writing) at[b]=1;
      else if (!at[b]) remix_invalid_index();
    }
  }
}
#undef REMIX_BOUNDS_FN
