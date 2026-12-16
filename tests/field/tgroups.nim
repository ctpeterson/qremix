#[
file: tests/field/tgroups.nim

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

## Matrices in groups and algebras: their names, the overloads that tell them
## apart, the operations that keep them in their sets, and fields of them.

import std/math
import qremix

type
  Su3 = SpecialUnitaryMatrix[D, 3]
  Su3Algebra = SpecialUnitaryAlgebraMatrix[D, 3]

func kind[T; N: static[int]](m: Matrix[T, N]): int = 0
func kind[T; N: static[int]; R](
  m: TaggedMatrix[T, N, SpecialUnitary[R]]
): int = 1
func kind[T; N: static[int]; G](m: TaggedMatrix[T, N, Algebra[G]]): int = 2
func kind[T; N: static[int]](m: TaggedMatrix[T, N, Unitary[Adjoint]]): int = 3

func makeUnitary(k: int): Su3 =
  ## A matrix of SU(3): a phase on each axis, with phases that add to zero
  let
    a = 0.1*float64(k + 1)
    b = 0.2*float64(k - 1)
  result = identity(Su3)
  result[0, 0] = makeComplex[D](cos(a), sin(a))
  result[1, 1] = makeComplex[D](cos(b), sin(b))
  result[2, 2] = makeComplex[D](cos(a + b), -sin(a + b))
  result[0, 1] = makeComplex[D](0.0, 0.0)

proc close[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H];
  message: cstring
) {.untyped.} =
  let e = norm2(general(a) - general(b))
  require(e.toDouble < 1e-24, message)

proc sites() =
  let
    u = makeUnitary(1)
    v = makeUnitary(2)
    g = general(u)
    p = trusted(Su3Algebra, 0.5*(g - adj(g)))
  require(sizeof(Su3) == sizeof(Matrix[Complex[D], 3]), "same layout")
  require(kind(g) == 0, "a general matrix")
  require(kind(u) == 1, "a special unitary matrix")
  require(kind(p) == 2, "an algebra matrix")
  require(
    kind(default(UnitaryMatrixIn[D, 9, Adjoint])) == 3, "a representation"
  )
  require(kind(default(SpecialUnitaryMatrixIn[S, 8, Adjoint])) == 1,
          "any representation of SU")
  require(packedType(Su3, 4) is
            TaggedMatrix[PackedComplex[D, 4], 3, SpecialUnitary[Fundamental]],
          "packing keeps the set")
  require(generalType(Vector[Su3, 4]) is Vector[Matrix[Complex[D], 3], 4],
          "generalType drops it")
  require(wideType(SpecialUnitaryMatrix[S, 2]) is Matrix[Complex[D], 2],
          "and so does wideType")

  let
    w = u*v
    x = u + v
    q = p + p
    r = 2.0*p
    c = makeComplex[D](0.0, 1.0)*p
  require(w is Su3, "a product of group elements")
  require(x is Matrix[Complex[D], 3], "a sum of group elements")
  require(adj(u) is Su3, "an adjoint")
  require(q is Su3Algebra and r is Su3Algebra and -p is Su3Algebra and
          p - q is Su3Algebra and p/2.0 is Su3Algebra, "algebra operations")
  require(c is Matrix[Complex[D], 3], "a complex multiple")
  close(w, general(u)*general(v), "the product")
  close(q, r, "sum and multiple")
  close(u*adj(u), identity(Matrix[Complex[D], 3]), "unitary")
  require(trace(u) == trace(g), "trace")

  var y = p
  y += p
  y -= 0.5*p
  close(y, 1.5*general(p), "updates")

proc fields() =
  let
    l = newLattice([8, 8, 4, 4])
    m = makeUnitary(-2)
    k = makeUnitary(3)
  var
    a = l.newField(Su3)
    b = l.newField(Su3)
    c = l.newField(Su3)
    d = l.newField(Matrix[Complex[D], 3])
    links = l.newField(Vector[Su3, 4])

  within Accelerator:
    var
      x = a.view(WriteDiscard)
      y = b.view(WriteDiscard)
      z = links.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      x[n] = m
      y[n] = k
      for mu in 0..<4: z[n][mu] = m

  within Accelerator:
    let
      x = a.view(Read)
      y = b.view(Read)
      z = links.view(Read)
    var
      w = c.view(WriteDiscard)
      e = d.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      w[n] = x[n]*y[n]
      e[n] = z[n][1]*adj(y[n]) + x[n]

  within Host:
    let
      w = c.view(Read)
      e = d.view(Read)

    for n in l.sites(Dense):
      let
        product: Su3 = w[n]
        sum: Matrix[Complex[D], 3] = e[n]
      close(product, m*k, "a product of fields")
      close(sum, general(m)*general(adj(k)) + general(m), "an expression")

  var total = 0.0
  within Accelerator:
    let w = c.view(Read)

    total.reduce for n in l.sites(Packed): return trace(w[n]).re
  let expected = trace(m*k).re*float64(l.globalSites)
  require(abs(total - expected) < 1e-9, "a reduction")

  # The reductions of the field layer take a matrix of a group as a general
  # one, alone at a site and in a vector, as gauge fields hold them
  let
    sites = float64(l.globalSites)
    linkSum = sum(links)
    slices = sliceSum(c, 3)
  require(abs(norm2(a) - 3*sites) < 1e-9, "norm2 of a field of SU(3)")
  require(abs(norm2(links) - 12*sites) < 1e-9, "norm2 of a gauge field")
  require(abs(innerProduct(links, links).re - 12*sites) < 1e-9,
          "innerProduct of gauge fields")
  for mu in 0..<4:
    close(linkSum[mu], sites*general(m), "the sum of a gauge field")
  require(slices.len == 4, "the number of slices")
  for t in 0..<4:
    close(slices[t], 0.25*sites*general(m*k), "a slice sum of SU(3)")

remix.init()
sites()
fields()
print "groups, algebras and their fields passed"
remix.finalize()
