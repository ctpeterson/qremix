#[
file: benchmarks/qex/gpu.nim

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
]#

## What the GPU programs share. QEX's halos are filled on the CPU, so these
## programs, which run on one rank, look up neighbours in a table instead and
## leave the fields on the GPU: kernels capture GPU fields.

import qex
import physics/qcdTypes
import physics/spin
import backend/accel
import backend/cpugpu
import backend/cgfield

type Near* = object
  ## Every site's neighbours, in a table on the GPU
  count: int
  sites: ptr UncheckedArray[int32]

type Site* = SiteV[1]

# Fields on the GPU

template gpuType*[T](t: typedesc[Spin[T]]): typedesc = Spin[gpuType(T)]

proc send*(x: Field): auto =
  ## x on the GPU, where its storage lasts
  var r: gpuType(typeof(x))
  r.d.n = x.l.nSitesOuter
  r.d.p = cast[typeof(r.d.p)](gpuMalloc(r.bytes))
  gpuMemCpyToGpu(r.d.p, addr x[0], r.bytes)
  r

proc send*[F: Field](x: seq[F]): auto =
  ## The first four fields of x on the GPU
  var r: array[4, typeof(x[0].send)]
  for mu in 0..<4: r[mu] = x[mu].send
  r

# onGpu passes what a kernel captures through these. GPU fields go as they are.
template toGpu*(x: GpuField): auto = x
template getGpu*(x, g: GpuField): auto = g
template fromGpu*(x, g: GpuField) = discard
template toGpu*[N: static int; F: GpuField](x: array[N, F]): auto = x
template getGpu*[N: static int; F: GpuField](x, g: array[N, F]): auto = g
template fromGpu*[N: static int; F: GpuField](x, g: array[N, F]) = discard

# Neighbours

proc neighbours*(lo: Layout; length = 1): Near =
  ## Every site's neighbours at a distance along each direction
  if nRanks > 1: qexError("the GPU programs run on one rank")
  let n = lo.nSites
  var sites = newSeq[int32](8*n)
  for mu in 0..<4:
    for way in 0..1:
      for i in 0..<n:
        let size = lo.physGeom[mu]
        var at: seq[int32]
        for nu in 0..<4: at.add int32(lo.coords[nu][i])
        at[mu] = int32((at[mu].int + (1 - 2*way)*length + size) mod size)
        sites[(2*mu + way)*n + i] = int32(lo.rankIndex(at).index)
  result.count = n
  result.sites = cast[ptr UncheckedArray[int32]](gpuMalloc(8*n*4))
  gpuMemCpyToGpu(result.sites, addr sites[0], 8*n*4)

template toGpu*(x: Near): auto = x
template getGpu*(x, g: Near): auto = g
template fromGpu*(x, g: Near) = discard

# In a kernel

proc ahead*(near: Near; mu: int; s: Site): Site {.inline.} =
  Site(near.sites[2*mu*near.count + int(s)])

proc behind*(near: Near; mu: int; s: Site): Site {.inline.} =
  Site(near.sites[(2*mu + 1)*near.count + int(s)])

# Kernels that the next ones need not wait for

template launch*(count: int; wait: bool; body: untyped) =
  ## onGpu, but for whether the CPU waits
  block:
    let finish = onGpuNowait(count, body)
    if wait: finish()

export qex, qcdTypes, spin, accel, cpugpu, cgfield
