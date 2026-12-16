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

import expressions

func totalValue[P: static[int]](t: typedesc[Real[P]]; x: float64): Real[P] =
  makeReal[P](x)

func totalValue[T](t: typedesc[T]; x: T): T {.untyped.} = x

proc sumAt[T](f: Field[T]; target: Location): wideType(T) {.untyped.} =
  let grid = f.lattice
  result = default(wideType(T))
  atLocation(target):
    let v = f.view(Read)
    var total =
      when wideType(T) is Real[D]: 0.0
      else: default(wideType(T))
    if f.fieldLayout == AoSoA:
      total.reduce for n in grid.sites(Packed):
        let x = v[n]
        return x
    else:
      total.reduce for n in grid.sites(Dense):
        let x = v[n]
        return x
    result = totalValue(wideType(T), total)

template sum*[T](f: Field[T]): untyped {.untyped.} =
  ## The sum over the sites of every rank, as wideType(T). Every rank has to
  ## call it.
  sumAt(f, operationLocation())

func siteDot[A: SomeNumber](a, b: A): Complex[D] {.untyped.} =
  makeComplex[D](float64(a)*float64(b))

func siteDot[P: static[int]](a, b: Real[P]): Complex[D] {.untyped.} =
  makeComplex[D](toDouble(a)*toDouble(b))

func siteDot[P: static[int]](a, b: Complex[P]): Complex[D] {.untyped.} =
  let
    u = widen(a)
    v = widen(b)

  conj(u)*v

func siteDot[T; N: static[int]](a, b: Vector[T, N]): Complex[D] {.untyped.} =
  result = default(Complex[D])
  for j in 0..<N: result = result + siteDot(a.data[j], b.data[j])

func siteDot[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Complex[D] {.untyped.} =
  result = default(Complex[D])
  for j in 0..<N:
    for k in 0..<N: result = result + siteDot(a.data[j][k], b.data[j][k])

proc normAt[T](f: Field[T]; target: Location): float64 {.untyped.} =
  let grid = f.lattice
  result = 0.0
  atLocation(target):
    let v = f.view(Read)
    when wideType(scalarType(T)) isnot SomeNumber:
      if f.fieldLayout == AoSoA:
        result.reduce for n in grid.sites(Packed):
          let x = widen(v[n])
          return redot(x, x)
      else:
        result.reduce for n in grid.sites(Dense):
          let x = widen(v[n])
          return redot(x, x)
    else:
      result.reduce for n in grid.sites(Dense):
        let x = v[n]
        return siteDot(x, x).re

template norm2*[T](f: Field[T]): untyped {.untyped.} =
  ## The sum of the squared moduli of all components over the sites of every
  ## rank, as a float64. Every rank has to call it.
  normAt(f, operationLocation())

proc dotAt[T](a, b: Field[T]; target: Location): Complex[D] {.untyped.} =
  let grid = a.lattice
  result = makeComplex[D](0)
  atLocation(target):
    let
      v = a.view(Read)
      w = b.view(Read)
    when wideType(scalarType(T)) is Complex[D]:
      if a.fieldLayout == AoSoA and b.fieldLayout == AoSoA:
        result.reduce for n in grid.sites(Packed):
          let
            x = widen(v[n])
            y = widen(w[n])
          return dot(x, y)
      else:
        result.reduce for n in grid.sites(Dense):
          let
            x = widen(v[n])
            y = widen(w[n])
          return dot(x, y)
    else:
      result.reduce for n in grid.sites(Dense):
        let
          x = v[n]
          y = w[n]
        return siteDot(x, y)

func dotValue[T: SomeNumber](z: Complex[D]; t: typedesc[T]): float64 = z.re

func dotValue[P: static[int]](z: Complex[D]; t: typedesc[Real[P]]): float64 =
  z.re

func dotValue[P: static[int]](
  z: Complex[D];
  t: typedesc[Complex[P]]
): Complex[D] =
  z

template innerProduct*[T](a, b: Field[T]): untyped {.untyped.} =
  ## The sum of conj(a)*b over the components and the sites of every rank: a
  ## Complex[D] for complex fields, else a float64. Every rank has to call it.
  dotValue(dotAt(a, b, operationLocation()), scalarType(T))
