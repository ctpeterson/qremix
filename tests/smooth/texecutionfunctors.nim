#[
file: tests/smooth/texecutionfunctors.nim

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

## Numerical checks for batching calls and selecting a working precision.
import qremix

import std/assertions

proc square(x: float64): float64 {.smooth.} = result = x*x

proc scaledValue(x: float32; scale: int): float32 = x*float32(scale)

proc shifted(x: float64; offset: float64): float64 = x + offset

proc firstEntry(x: Vector[Matrix[Complex[S], 2], 2]): Complex[S] =
  x.data[0].data[0][0]

proc doubled(x: Field[Real[S]]): Field[Real[S]] {.smooth.} =
  result = x.newLike()
  within Accelerator:
    result = x + x
  tangent = duplicate(x.tangent)
  within Accelerator: tangent += x.tangent
  cotangent = proc (sigma: Field[Real[S]]) =
    within Accelerator: x.cotangent += 2.0*sigma

proc checkScalars() =
  var data = default(Vector[Matrix[Complex[D], 2], 2])
  data.data[0].data[0][0] = makeComplex[D](2, 3)
  let
    values = [1.0, 2.0, -3.0]
    batch = newFunctor(Batch)
    empty: seq[float64] = @[]
    add = batch.apply shifted(values, 0.5)
    nothing = batch.apply square(empty)
    x = 4.0
    directions = newFunctor(Batch, Tangent)
    pairs = directions.apply square(x, values)
    single = newFunctor(Precision, S)
    product: float32 = single.apply scaledValue(16777217.0, 7)
    entry = single.apply firstEntry(data)
    wide = newFunctor(Precision, Linearization, D)
    (value, j) = wide.apply square(2.0'f32)
  assert nothing.len == 0
  # 2^24 + 1 rounds to 2^24 before multiplication in single precision.
  assert product == 117440512.0'f32
  assert entry == makeComplex[S](2, 3)
  assert value == 4.0 and j.apply(2.0) == 8.0
  for i in 0..<values.len:
    assert add[i] == values[i] + 0.5
    assert pairs[i][0] == 16.0 and pairs[i][1] == 8.0*values[i]

proc checkFields() =
  let
    full = newLattice([16*worldSize(), 4])
    l = full.newCheckerboardLattice()
    single = newFunctor(Precision, S)
    lower = compose(single, newFunctor(Linearization))
  var
    x = l.newField(Real[D], layout = Lexicographic)
    d = l.newField(Real[S], layout = Lexicographic)
  x.setParity(Even)
  d.setParity(Even)
  x.fill(makeReal[D](1.0/3.0))
  d.fill(makeReal[S](4.0))
  let
    y = single.apply doubled(x)
    (value, j) = lower.apply doubled(x)
    dy = j.apply(d)
    dx = adj(j).apply(dy)
  var directions: seq[Field[Real[S]]] = @[]
  directions.add duplicate(d)
  directions.add duplicate(dy)
  let
    batch = newFunctor(Batch)
    forward = compose(batch, newFunctor(Tangent))
    results = batch.apply doubled(directions)
    products = forward.apply doubled(d, directions)
  assert y.parity == Even and y.fieldLayout == Lexicographic
  within Host:
    let
      u = y.view(Read)
      v = value.view(Read)
      w = dy.view(Read)
      z = dx.view(Read)
      p = results[1].view(Read)
      q = products[0][1].view(Read)
      r = products[1][1].view(Read)
    for n in l.sites(Dense):
      assert u[n] == makeReal[S](2.0/3.0)
      assert u[n] == v[n]
      assert w[n] == makeReal[S](8.0)
      assert z[n] == makeReal[S](16.0)
      assert p[n] == z[n] and q[n] == w[n] and r[n] == z[n]

remix.init()
checkScalars()
checkFields()
remix.finalize()
