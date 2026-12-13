#[
file: src/qremix/rng/generators/adapters.nim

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

## Counted and concatenated generators from QEX's src/rng/generator.nim.
## Counting tracks raw draws. Concatenation consumes two consecutive base
## digits, most significant first. A pointer shares an existing generator.
## See ATTRIBUTION.md.

import qremix/backend/devicemath
import qremix/rng/generators/milc
import qremix/rng/generators/mrg32k3a

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  CountedGenerator*[R] = object
    state*: R
    count: int
  Milc6Generator* = CountedGenerator[RngMilc6]
  Mrg32k3aGenerator* = CountedGenerator[MRG32k3a]

type
  ConcatGenerator*[R] = object
    source: R

func getCount*[R](r: CountedGenerator[R]): int = r.count
func setCount*[R](r: var CountedGenerator[R]; count: int = 0) = r.count = count
func incCount*[R](r: var CountedGenerator[R]; by: int = 1) = r.count += by

func seedIndep*[R; I, J: SomeInteger](
  r: var CountedGenerator[R];
  seed: I;
  index: J
) {.untyped.} =
  ## Seed the stream of `index`, and set the count to zero.
  r.state.seedIndep(seed, index)
  r.count = 0

func milc6Generator*[I, J: SomeInteger](
  seed: I;
  index: J
): Milc6Generator {.untyped.} =
  ## A counted RngMilc6 generator on the stream of `index`
  result = default(Milc6Generator)
  result.seedIndep(seed, index)

func mrg32k3aGenerator*[I, J: SomeInteger](
  seed: I;
  index: J
): Mrg32k3aGenerator {.untyped.} =
  ## A counted MRG32k3a generator on the stream of `index`
  result = default(Mrg32k3aGenerator)
  result.seedIndep(seed, index)

func high*[R](
  t: typedesc[CountedGenerator[R]]
): uint {.untyped, acceleratorInline.} = R.high

func next*[R](r: var CountedGenerator[R]): uint {.untyped, acceleratorInline.} =
  inc r.count
  r.state.next()

func skip*[R](r: var CountedGenerator[R]; count: int = 1) {.untyped.} =
  when R is RngMilcV6 or R is RngFuel: r.state.skip(count)
  else: r.state.skip(uint64(count))
  r.count += count

func concatGenerator*[R](r: R): ConcatGenerator[R] =
  ## Concatenate the digits of a generator. One of type `ptr R` shares it.
  ConcatGenerator[R](source: r)

template state*[R](r: ConcatGenerator[R]): untyped {.untyped.} = r.source

template state*[R](r: ConcatGenerator[ptr R]): untyped {.untyped.} = r.source[]

func digitBase[R](kind: typedesc[R]): uint {.untyped, acceleratorInline.} =
  when R.high > uint(high(uint32)):
    {.error: "two generator digits must fit uint64".}
  R.high + 1'u

func high*[R](t: typedesc[ConcatGenerator[R]]): uint {.untyped.} =
  R.high*(digitBase(R) + 1'u)

func high*[R](t: typedesc[ConcatGenerator[ptr R]]): uint {.untyped.} =
  ConcatGenerator[R].high

template seedIndep*[R; I, J: SomeInteger](
  r: var ConcatGenerator[R];
  seed: I;
  index: J
) {.untyped.} =
  r.state.seedIndep(seed, index)

func concatGenerator*[R](seed, index: uint64): ConcatGenerator[R] {.untyped.} =
  result = default(ConcatGenerator[R])
  result.source.seedIndep(seed, index)

func nextPair[R](source: var R): uint {.untyped.} =
  let first = source.next()
  first*digitBase(R) + source.next()

template next*[R](r: var ConcatGenerator[R]): uint {.untyped.} =
  nextPair(r.state)

template skip*[R](r: var ConcatGenerator[R]; count: int = 1) {.untyped.} =
  r.state.skip(2*count)

func getCount*[R](r: ConcatGenerator[R]): int {.untyped.} =
  r.state.getCount div 2

template setCount*[R](r: var ConcatGenerator[R]; c: int = 0) {.untyped.} =
  r.state.setCount(2*c)

template incCount*[R](r: var ConcatGenerator[R]; by: int = 1) {.untyped.} =
  r.state.incCount(2*by)

func unitDigit(x, top: uint): float64 {.acceleratorInline.} =
  result = float64(x)/(float64(top) + 1.0)
  if result >= 1.0: result = deviceNextAfter(1.0, 0.0)

func boxMuller(u, v: float64): float64 {.acceleratorInline.} =
  let angle = 6.283185307179586476925286766559*v
  deviceSqrt(-2.0*deviceLog1p(-u))*deviceCos(angle)

func uniform*[R](r: var CountedGenerator[R]): float64 {.untyped.} =
  ## One digit as a real in [0, 1)
  unitDigit(r.next(), R.high)

func gaussian*[R](r: var CountedGenerator[R]): float64 {.untyped.} =
  ## A standard normal variate by the Box-Muller transform, from two digits
  let u = r.uniform()
  boxMuller(u, r.uniform())

template uniform*[R](r: var ConcatGenerator[R]): float64 {.untyped.} =
  ## Two digits of the source as a real in [0, 1)
  unitDigit(r.next(), typeof(r).high)

func normalPair[R](source: var R): float64 {.untyped.} =
  const top = ConcatGenerator[R].high
  let u = unitDigit(nextPair(source), top)
  boxMuller(u, unitDigit(nextPair(source), top))

template gaussian*[R](r: var ConcatGenerator[R]): float64 {.untyped.} =
  ## A standard normal variate by the Box-Muller transform, from four digits
  ## of the source
  normalPair(r.state)
