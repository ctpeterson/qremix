/*
file: src/qremix/field/private/lanes.h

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

// Arithmetic on the lanes of a packed word, in the vector registers of the
// processor. These are the vector extensions of GCC and Clang. A word starts
// at a pointer to the number in its first lane.

#pragma once

// The second type is that of a word which may be at any address.
#define qremix_lanes(n, p) \
  (*({ \
    typedef __typeof__(*(p)) vector \
      __attribute__((vector_size((n)*sizeof(*(p))))); \
    typedef vector lanes __attribute__((aligned(sizeof(*(p))), may_alias)); \
    (lanes *)(p); \
  }))

#define qremix_set(n, z, x) ((void)(qremix_lanes(n, z) = x))

#define qremix_fill(n, z, x) \
  qremix_set(n, z, (x) - (__typeof__(qremix_lanes(n, z))){})
#define qremix_negate(n, z, x) qremix_set(n, z, -qremix_lanes(n, x))
#define qremix_add(n, z, x, y) \
  qremix_set(n, z, qremix_lanes(n, x) + qremix_lanes(n, y))
#define qremix_subtract(n, z, x, y) \
  qremix_set(n, z, qremix_lanes(n, x) - qremix_lanes(n, y))
#define qremix_multiply(n, z, x, y) \
  qremix_set(n, z, qremix_lanes(n, x)*qremix_lanes(n, y))
#define qremix_divide(n, z, x, y) \
  qremix_set(n, z, qremix_lanes(n, x)/qremix_lanes(n, y))
#define qremix_add_product(n, z, x, y) \
  qremix_set(n, z, \
    qremix_lanes(n, z) + qremix_lanes(n, x)*qremix_lanes(n, y))
#define qremix_subtract_product(n, z, x, y) \
  qremix_set(n, z, \
    qremix_lanes(n, z) - qremix_lanes(n, x)*qremix_lanes(n, y))

// The lane of x that each lane of z comes from is offset ahead of it, and after
// the last lane comes the first. Or they differ in the bits of the offset.
// Registers can be permuted in steps of four bytes.
#define qremix_permute(n, z, x, offset, rotated) \
  qremix_set(n, z, ({ \
    typedef int places __attribute__((vector_size((n)*sizeof(*(x))))); \
    const int each = sizeof(*(x))/sizeof(int); \
    const int ahead = each*(offset), last = each*(n) - 1; \
    places own = qremix_lanes((n)*sizeof(*(x))/sizeof(int), qremix_places); \
    places from = (rotated) ? (own + ahead) & last : own ^ ahead; \
    places words = (places)qremix_lanes(n, x); \
    (__typeof__(qremix_lanes(n, x)))qremix_shuffle(words, from); \
  }))

static const int qremix_places[] = {
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
  16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};

#ifdef __clang__
#define qremix_shuffle(words, from) ({ \
    __typeof__(words) moved; \
    for (unsigned i = 0; i < sizeof(words)/sizeof(int); ++i) { \
      moved[i] = words[from[i]]; \
    } \
    moved; \
  })
#else
#define qremix_shuffle(words, from) __builtin_shuffle(words, from)
#endif
