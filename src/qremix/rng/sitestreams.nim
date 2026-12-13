#[
file: src/qremix/rng/sitestreams.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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

## Select the stream for one global site. siteStream initializes locally
## inside a kernel. Collective seed uses rank zero's seed on every rank.
## The collective and independent seed interfaces come from QEX.

import qremix/comms/communicator
import qremix/rng/generators/adapters
import qremix/rng/generators/counterstream
import qremix/rng/generators/milc
import qremix/rng/generators/mrg32k3a
import qremix/rng/generators/mt19937
import qremix/rng/generators/ranlux48
import qremix/rng/generators/sitmo

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type SiteEngine = Mt19937|Ranlux48|Sitmo|RngMilcV7|CountedGenerator|
                  ConcatGenerator

func siteStream*[R](
  algorithm: typedesc[R];
  seed: uint64,
  globalSite: uint64
): R {.untyped, acceleratorInline.} =
  ## Pass globalLinear(lattice, index, parity) as the site identifier.
  result = default(R)
  result.seedIndep(seed, globalSite)

template siteStream*[R](
  algorithm: typedesc[ConcatGenerator[ptr R]];
  seed: uint64,
  globalSite: uint64
): untyped {.untyped.} =
  {.error: "a per-site stream must own its generator state".}

proc rootSeed(seed: uint64): uint64 =
  ## Broadcast the seed once before initializing local streams.
  result = seed
  broadcast(result)

proc seed*[A: static[int]; I, J: SomeInteger](
  r: var CounterRng[A];
  seed: I;
  index: J
) {.untyped.} =
  ## Collective. Every rank uses the seed supplied by world rank zero.
  r.seedIndep(rootSeed(uint64(seed)), index)

proc seed*[K: static[RngMilcKind]; I, J: SomeInteger](
  r: var RngMilcV[K];
  seed: I;
  index: J
) {.untyped.} =
  r.seedIndep(rootSeed(uint64(seed)), index)

proc seed*[I, J: SomeInteger](r: var MRG32k3a; seed: I; index: J) {.untyped.} =
  r.seedIndep(rootSeed(uint64(seed)), index)

proc seed*[R: SiteEngine; I, J: SomeInteger](
  r: var R;
  seed: I;
  index: J
) {.untyped.} =
  r.seedIndep(rootSeed(uint64(seed)), index)
