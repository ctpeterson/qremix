#[
file: src/qremix/field/analysisfunctors.nim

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

## Per-rank reports gathered while evaluating a call. Observers live on
## the submitting thread, so no site loop writes a shared counter.

type
  Cost* = object
  Communication* = object

  CostFunctor* = object
    ## Arithmetic models for site kernels and logical field-view traffic.
    flops*, bytesRead*, bytesWritten*: int
    kernels*, unmodeledKernels*, explicitModels*: int

  CommunicationFunctor* = object
    ## Received halo payloads. Site partitions are counted per exchange.
    haloBytes*, messages*, remoteSites*: int
    interiorSites*, boundarySites*, exchanges*: int
    reductions*, reductionBytes*: int

var
  costs {.threadvar.}: CostFunctor
  traffic {.threadvar.}: CommunicationFunctor
  costDepth {.threadvar.}: int
  commDepth {.threadvar.}: int

func newFunctor*(kind: typedesc[Cost]): CostFunctor = CostFunctor()

func newFunctor*(kind: typedesc[Communication]): CommunicationFunctor =
  CommunicationFunctor()

func arithmeticIntensity*(c: CostFunctor): float64 =
  ## Modeled FLOPs per logical field byte, or zero for an empty footprint.
  let bytes = c.bytesRead + c.bytesWritten
  if bytes == 0: 0.0 else: float64(c.flops)/float64(bytes)

proc observingCost*(): bool {.inline.} = costDepth > 0
proc observingCommunication*(): bool {.inline.} = commDepth > 0

proc recordKernelCost*(sites, flops: int) =
  ## One compiler-outlined site loop. Unknown costs have a negative count.
  inc costs.kernels
  if flops < 0: inc costs.unmodeledKernels
  else: costs.flops += sites*flops

proc recordFieldView*(bytes: int; read, write: bool) {.inline.} =
  if costDepth > 0:
    if read: costs.bytesRead += bytes
    if write: costs.bytesWritten += bytes

proc recordHalo*(sites, bytes, messages, interior, boundary: int) =
  inc traffic.exchanges
  traffic.remoteSites += sites
  traffic.haloBytes += bytes
  traffic.messages += messages
  traffic.interiorSites += interior
  traffic.boundarySites += boundary

proc recordReduction*(bytes: int) {.inline.} =
  if commDepth > 0:
    inc traffic.reductions
    traffic.reductionBytes += bytes

proc beginCost(): CostFunctor =
  if costDepth == 0: costs = CostFunctor()
  inc costDepth
  result = costs

proc endCost(before: CostFunctor): CostFunctor =
  dec costDepth
  result = CostFunctor(
    flops: costs.flops - before.flops,
    bytesRead: costs.bytesRead - before.bytesRead,
    bytesWritten: costs.bytesWritten - before.bytesWritten,
    kernels: costs.kernels - before.kernels,
    unmodeledKernels: costs.unmodeledKernels - before.unmodeledKernels,
    explicitModels: costs.explicitModels - before.explicitModels
  )

proc beginTraffic(): CommunicationFunctor =
  if commDepth == 0: traffic = CommunicationFunctor()
  inc commDepth
  result = traffic

proc endTraffic(before: CommunicationFunctor): CommunicationFunctor =
  dec commDepth
  result = CommunicationFunctor(
    haloBytes: traffic.haloBytes - before.haloBytes,
    messages: traffic.messages - before.messages,
    remoteSites: traffic.remoteSites - before.remoteSites,
    interiorSites: traffic.interiorSites - before.interiorSites,
    boundarySites: traffic.boundarySites - before.boundarySites,
    exchanges: traffic.exchanges - before.exchanges,
    reductions: traffic.reductions - before.reductions,
    reductionBytes: traffic.reductionBytes - before.reductionBytes
  )

template apply*(f: var CostFunctor; call: untyped): untyped {.untyped.} =
  ## Evaluate the call once. Nested calls contribute to their enclosing call.
  block:
    let before = beginCost()
    try: call
    finally: f = endCost(before)

template apply*(
  f: var CommunicationFunctor; call: untyped
): untyped {.untyped.} =
  ## Evaluate the call and report the communication it initiated.
  block:
    let before = beginTraffic()
    try: call
    finally: f = endTraffic(before)

proc replaceCost(before: CostFunctor; flops, reads, writes: int) =
  costs = before
  costs.flops += flops
  costs.bytesRead += reads
  costs.bytesWritten += writes
  inc costs.explicitModels

template modelCost*(
  flops, bytesRead, bytesWritten: int; body: untyped
): untyped {.untyped.} =
  ## Give an opaque operation a model instead of any partial counts inside.
  ## The cost arguments are evaluated only when a Cost functor is active.
  block:
    let before = costs
    try: body
    finally:
      if observingCost(): replaceCost(before, flops, bytesRead, bytesWritten)
