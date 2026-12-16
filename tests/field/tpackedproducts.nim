#[
file: tests/field/tpackedproducts.nim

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

## Direct products preserve the value of both matrix inputs before assignment.

import qremix

type Site = Matrix[Complex[S], 2]

func makeMatrix(k: int): Site =
  result = default(Site)
  for i in 0..<2:
    for j in 0..<2:
      result.data[i][j] = makeComplex[S](
        float64(1 + k + 2*i - j),
        float64(k + i + j)
      )

proc verify(f: Field[Site]; expected: Site) =
  within Host:
    let
      x = f.view(Read)
      l = f.lattice

    for n in l.sites(Dense):
      for i in 0..<2:
        for j in 0..<2:
          require(
            x[n][i, j] == expected[i, j],
            "wrong matrix component after packed product"
          )

proc run() =
  let
    l = newLattice([16, 8], simd = [2, 2])
    m = makeMatrix(-2)
    k = makeMatrix(1)
  var
    a = l.newField(Site)
    b = l.newField(Site)
    c = l.newField(Site)

  within Accelerator:
    var
      x = a.view(WriteDiscard)
      y = b.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      x[n] = m
      y[n] = k

  within Accelerator:
    let
      x = a.view(Read)
      y = b.view(Read)
    var z = c.view(WriteDiscard)

    parallel for n in l.sites(Packed): z[n] = x[n]*y[n]
  verify(c, m*k)

  # The source aliases used by fused assignment borrow the destination's lease.
  within Accelerator:
    var z = a.view(Write)
    let
      x = fusionAliasRead(z)
      y = b.view(Read)

    parallel for n in l.sites(Packed): z[n] = x[n]*y[n]
  verify(a, m*k)
  within Accelerator:
    var z = b.view(Write)
    let
      y = fusionAliasRead(z)
      x = c.view(Read)

    parallel for n in l.sites(Packed): z[n] = x[n]*y[n]
  verify(b, (m*k)*k)
  within Accelerator:
    var z = c.view(Write)
    let x = fusionAliasRead(z)

    parallel for n in l.sites(Packed): z[n] = x[n]*x[n]
  verify(c, (m*k)*(m*k))

  # Whole-field products take the same route from their fused loops, with
  # the result apart from its factors, one of them or both.
  within Accelerator:
    var
      x = a.view(WriteDiscard)
      y = b.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      x[n] = m
      y[n] = k
  within Accelerator: c = a*b
  verify(c, m*k)
  within Accelerator: a = a*b
  verify(a, m*k)
  within Accelerator: b = c*b
  verify(b, (m*k)*k)
  within Accelerator: c = c*c
  verify(c, (m*k)*(m*k))

  # This site value is already packed mathematics inside a lexicographic
  # field. The dense-site index must retain its ordinary storage mapping.
  type MathematicalWord = Matrix[PackedComplex[S, 2], 2]
  let packed = broadcast(m, 2)
  var
    u = l.newField(MathematicalWord, layout = Lexicographic)
    w = l.newField(MathematicalWord, layout = Lexicographic)

  within Host:
    var x = u.view(WriteDiscard)

    parallel for n in l.sites(Dense): x[n] = packed
  within Host:
    let x = u.view(Read)
    var z = w.view(WriteDiscard)

    parallel for n in l.sites(Dense): z[n] = x[n]*x[n]
  within Host:
    let z = w.view(Read)

    for n in l.sites(Dense):
      let got = laneValue(z[n], 1)

      require(got[0, 1] == (m*m)[0, 1], "nested mathematical word product")

remix.init()
run()
remix.finalize()
