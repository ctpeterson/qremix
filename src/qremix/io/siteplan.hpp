/*
file: src/qremix/io/siteplan.hpp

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

// How the sites of some fields lie in memory and in a file. The Nimony
// modules io/sitetypes.nim, io/regions.nim and io/sharedfile.nim fill these
// in. Every member is eight bytes wide, so the two languages agree on them.
#pragma once
#include <cstdint>

// A field's storage on the host. Its sites are packed in words of `lanes`.
// A site has `bytes` bytes, in components of `leaf` bytes.
struct SiteStorage {
  unsigned char* data;
  int64_t lanes, bytes, leaf;
};

// `count` adjacent numbers of a site, starting `offset` bytes into it. The
// types are numbered as in sitecode.inc.
struct SiteNumbers {
  int64_t field, offset, memory, stored, count;
};

struct SitePlan {
  const SiteStorage* fields;
  const SiteNumbers* numbers;
  // For every axis and local coordinate, its share of the dense and of the
  // packed storage slot. The shares of a site's coordinates add up to its slot.
  const int64_t *dense, *packed;
  int64_t runs, siteBytes, swapped, checks, rank, parity;
  // The region in the file and the part of it on this rank, the axis along
  // which neighbouring sites are adjacent in the file first.
  int64_t extent[8], local[8], start[8];
};

enum SiteCheck : int64_t { CheckSites=1, CheckWords=2, CheckMilc=4, CheckStream=8 };

// Checksums over the bytes in the file. Each rank starts with its own sites.
struct SiteSums {
  uint32_t siteA,siteB;   // SciDAC: the CRC-32 of every site, rotated
  uint32_t milcA,milcB;   // MILC: every 32-bit word, rotated
  uint32_t stream;        // CRC-32 of the bytes in order, without its constants
  uint32_t words;         // NERSC: the sum of all 32-bit words
};

// A row is a run of sites along the first axis. Copy rows [first,past) between
// the fields and their image in a file, and add to the image's checksums.
extern "C" void remix_site_image(const SitePlan*,unsigned char* image,
                                 int64_t first,int64_t past,bool writing,
                                 SiteSums*);

// Copy all of this rank's rows when they are adjacent in the file. The image
// starts at this offset. Returns an error number, or -1 for a short file.
extern "C" int remix_site_stream(const SitePlan*,int file,int64_t offset,
                                 bool writing,SiteSums*);

// Copy bytes between memory and a file. Returns the same.
extern "C" int remix_file_move(int file,void* data,int64_t bytes,int64_t offset,
                               bool writing);
