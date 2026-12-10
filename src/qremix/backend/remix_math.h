/*
file: src/qremix/backend/remix_math.h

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
#include <math.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define REMIX_MATH_DEVICE __host__ __device__
#else
#define REMIX_MATH_DEVICE
#endif

REMIX_MATH_DEVICE static inline double remix_math_sqrt(double x) { return sqrt(x); }
REMIX_MATH_DEVICE static inline double remix_math_log(double x) { return log(x); }
REMIX_MATH_DEVICE static inline double remix_math_cos(double x) { return cos(x); }
REMIX_MATH_DEVICE static inline double remix_math_log1p(double x) { return log1p(x); }
REMIX_MATH_DEVICE static inline double remix_math_sin(double x) { return sin(x); }
REMIX_MATH_DEVICE static inline double remix_math_erfc(double x) { return erfc(x); }
REMIX_MATH_DEVICE static inline double remix_math_exp(double x) { return exp(x); }
REMIX_MATH_DEVICE static inline double remix_math_nextafter(double x, double toward) {
  return nextafter(x, toward);
}

REMIX_MATH_DEVICE static inline double remix_math_expm1(double x) {
  return expm1(x);
}
REMIX_MATH_DEVICE static inline double remix_math_acos(double x) {
  return acos(x);
}
REMIX_MATH_DEVICE static inline double remix_math_tanh(double x) {
  return tanh(x);
}
REMIX_MATH_DEVICE static inline double remix_math_atan(double x) {
  return atan(x);
}
REMIX_MATH_DEVICE static inline double remix_math_atan2(double y, double x) {
  return atan2(y, x);
}
REMIX_MATH_DEVICE static inline double remix_math_trunc(double x) {
  return trunc(x);
}
REMIX_MATH_DEVICE static inline double remix_math_copysign(double x, double sign) {
  return copysign(x, sign);
}
REMIX_MATH_DEVICE static inline int remix_math_ilogb(double x) { return ilogb(x); }
REMIX_MATH_DEVICE static inline double remix_math_scalbn(double x, int exponent) {
  return ldexp(x, exponent);
}

#undef REMIX_MATH_DEVICE
