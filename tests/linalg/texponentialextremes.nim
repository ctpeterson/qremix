#[
file: tests/linalg/texponentialextremes.nim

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

## The site functions of the exponential area on inputs that are NaN,
## infinite or near overflow at some sites: exp of su(3) and of a general
## matrix, the logarithm, power and log-tangent of SU(3), the Cayley map,
## the tangent of exp and dexp. Every loop runs to its end, as the counts
## that the inputs set (the squarings of scaling and squaring) are clamped,
## and the finite sites of a packed word, whose neighbours are not, get the
## values they get when every site is finite, in packed and in dense loops.

import std/math
import qremix
import qremix/linalg/exponentials
import qremix/linalg/logarithms
import qremix/linalg/powers
import qremix/linalg/cayley
import qremix/linalg/expderivatives
import qremix/linalg/algebraprojections
import exponentialchecks

type
  General3 = Matrix[Complex[D], 3]
  Algebra3 = SpecialUnitaryAlgebraMatrix[D, 3]
  Group3 = SpecialUnitaryMatrix[D, 3]
  Results = Vector[General3, 8]

const Names = ["exp of su(3)", "exp of a general matrix", "log of SU(3)",
               "power of SU(3)", "Cayley map", "expTangent", "dexp",
               "logTangent of SU(3)"]

func spoiled(m: General3; kind: int): General3 =
  ## m at a finite site (kind 0), else NaN, infinite or 10^300 times m
  let
    huge = 1.0e300
    infinite = huge*huge
  if kind == 1: (infinite - infinite)*m
  elif kind == 2: infinite*m
  elif kind == 3: huge*m
  else: m

func gathered[T](
  a, b, c, d, e, f, g, h: T
): Vector[T, 8] {.untyped, acceleratorInline.} =
  result = default(Vector[T, 8])
  result[0] = a
  result[1] = b
  result[2] = c
  result[3] = d
  result[4] = e
  result[5] = f
  result[6] = g
  result[7] = h

template evaluate(x, m, u, y, e: untyped): untyped =
  ## Every function at one site, or one packed word
  gathered(
    general(exp(x)), general(exp(m)), general(log(u)),
    general(power(u, 0.3)), general(cayley(x)), general(expTangent(x, y)),
    general(dexp(x, y)), general(logTangent(u, e))
  )

proc run() =
  let l = newLattice([4, 4, 4, 8])
  var
    xs = l.newField(Algebra3)
    xc = l.newField(Algebra3)
    ys = l.newField(Algebra3)
    ms = l.newField(General3)
    mc = l.newField(General3)
    es = l.newField(General3)
    us = l.newField(Group3)
    uc = l.newField(Group3)
    packed = l.newField(Results)
    dense = l.newField(Results)
    clean = l.newField(Results)
  within Host:
    var
      x = xs.view(WriteDiscard)
      x0 = xc.view(WriteDiscard)
      y = ys.view(WriteDiscard)
      m = ms.view(WriteDiscard)
      m0 = mc.view(WriteDiscard)
      e = es.view(WriteDiscard)
      u = us.view(WriteDiscard)
      u0 = uc.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        kind = site mod 4
        a = lieAlgebraProjection(direction(General3, site, 0), Group3)
        b = direction(General3, site, 1)
        v = exp(a)
      x0[n] = a
      x[n] = trusted(Algebra3, spoiled(general(a), kind))
      y[n] = lieAlgebraProjection(direction(General3, site, 2), Group3)
      m0[n] = b
      m[n] = spoiled(b, kind)
      e[n] = direction(General3, site, 3)
      u0[n] = v
      u[n] = trusted(Group3, spoiled(general(v), kind))
  within Accelerator:
    let
      x = xs.view(Read)
      x0 = xc.view(Read)
      y = ys.view(Read)
      m = ms.view(Read)
      m0 = mc.view(Read)
      e = es.view(Read)
      u = us.view(Read)
      u0 = uc.view(Read)
    var
      p = packed.view(WriteDiscard)
      d = dense.view(WriteDiscard)
      c = clean.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      p[n] = evaluate(x[n], m[n], u[n], y[n], e[n])
    parallel for n in l.sites(Dense):
      d[n] = evaluate(x[n], m[n], u[n], y[n], e[n])
    parallel for n in l.sites(Packed):
      c[n] = evaluate(x0[n], m0[n], u0[n], y[n], e[n])
  var worst = default(array[8, float64])
  within Host:
    let
      p = packed.view(Read)
      d = dense.view(Read)
      c = clean.view(Read)
    for q in 0..<8:
      worst[q] = reduce(max) for n in l.sites(Dense):
        let site = l.globalLinear(n, UnsetParity)
        var error = 0.0
        if site mod 4 == 0:
          let
            size = max(1.0, gap(c[n][q], 0.0*c[n][q]))
            fromPacked = gap(p[n][q], c[n][q])/size
            fromDense = gap(d[n][q], c[n][q])/size
          error = sqrt(max(fromPacked, fromDense))
          if error != error: error = Inf
        return error
  let tolerance = 100.0*roundoff(Complex[D])
  for q in 0..<8:
    expect(worst[q] <= tolerance, Names[q] & ": " & $worst[q])
    print Names[q], ": finite sites ", worst[q], " off; tolerance ",
      tolerance
  require(failures() == 0, "texponentialextremes: some checks failed")
  print "texponentialextremes: every loop ended, and finite sites are as ",
    "they are without the others"

remix.init()
run()
remix.finalize()
