#[
file: src/qremix/field/reductions.nim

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

## Global sums accumulate in double precision (or a 64-bit integer for
## integer fields). Device reductions transfer only partial sums back to MPI.
##
## The names sum, norm2 and innerProduct follow Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/field/private/nativeaccess
import expressions
import qremix/comms/communicator

proc sumComponents(
  data: pointer;
  sites: int,
  components: int,
  lanes: int;
  device: bool,
  integral: bool;
  output: pointer
) {.importc: "remix_sum_components".}

proc sumWide[T](f: Field[T]; target: Location): T {.untyped.} =
  type Leaf = scalarType(T)
  const
    integral = Leaf is SomeInteger
    components = sizeof(T) div sizeof(float64)

  result = default(T)
  atLocation(target):
    let v = f.view(Read)

    sumComponents(
      viewBuffer(v),
      f.lattice.localSites,
      components,
      f.storageLanes,
      isDeviceView(v),
      integral,
      addr result
    )
  when integral: globalSumBuffer(addr result, components, Leaf)
  else: globalSumBuffer(addr result, components, float64)

proc sumAt[T](f: Field[T]; target: Location): wideType(T) {.untyped.} =
  type W = wideType(T)
  when T is W: result = sumWide(f, target)
  else:
    let grid = f.lattice
    var wide = grid.newField(W)

    wide.setParity(f.parity)
    atLocation(target):
      let v = f.view(Read)
      var w = wide.view(WriteDiscard)

      parallel for i in grid.sites(Dense): w[i] = widen(v[i])
    result = sumWide(wide, target)

template sum*[T](f: Field[T]): untyped {.untyped.} =
  sumAt(f, operationLocation())

func siteDot[A: SomeNumber](a, b: A): Complex[D] {.untyped.} =
  Complex[D](float64(a)*float64(b))

func siteDot[P: static[int]](a, b: Real[P]): Complex[D] {.untyped.} =
  Complex[D](toDouble(a)*toDouble(b))

func siteDot[P: static[int]](a, b: Complex[P]): Complex[D] {.untyped.} =
  let
    u = widen(a)
    v = widen(b)

  conj(u)*v

func siteDot[T; N: static[int]](a, b: Vector[T, N]): Complex[D] {.untyped.} =
  result = default(Complex[D])
  for j in 0..<N: result = result + siteDot(a.data[j], b.data[j])

func siteDot[T; N: static[int]](a, b: Matrix[T, N]): Complex[D] {.untyped.} =
  result = default(Complex[D])
  for j in 0..<N:
    for k in 0..<N: result = result + siteDot(a.data[j][k], b.data[j][k])

proc normAt[T](f: Field[T]; target: Location): float64 {.untyped.} =
  let grid = f.lattice
  var squares = grid.newField(Real[D])

  squares.setParity(f.parity)
  atLocation(target):
    let a = f.view(Read)
    var v = squares.view(WriteDiscard)

    parallel for i in grid.sites(Dense):
      let x = a[i]

      v[i] = Real[D](siteDot(x, x).re)
  sumWide(squares, target).toDouble

template norm2*[T](f: Field[T]): untyped {.untyped.} =
  normAt(f, operationLocation())

proc dotAt[T](a, b: Field[T]; target: Location): Complex[D] {.untyped.} =
  let grid = a.lattice
  var products = grid.newField(Complex[D])

  products.setParity(a.parity)
  atLocation(target):
    let
      x = a.view(Read)
      y = b.view(Read)
    var w = products.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = siteDot(x[n], y[n])
  sumWide(products, target)

func dotValue[T: SomeNumber](z: Complex[D]; t: typedesc[T]): float64 = z.re

func dotValue[P: static[int]](z: Complex[D]; t: typedesc[Real[P]]): float64 =
  z.re

func dotValue[P: static[int]](
  z: Complex[D];
  t: typedesc[Complex[P]]
): Complex[D] =
  z

template innerProduct*[T](a, b: Field[T]): untyped {.untyped.} =
  dotValue(dotAt(a, b, operationLocation()), scalarType(T))
