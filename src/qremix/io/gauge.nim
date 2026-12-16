#[
file: src/qremix/io/gauge.nim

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

## Gauge fields as files see them: one matrix on every link, in the order of
## the lattice's dimensions. A gauge field is one field of vectors of
## matrices, or an array of matrix fields.

import qremix/field/expressions
import qremix/field/reductions
import qremix/field/sitefields
import qremix/field/transfers
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const NotLinks* = "this format holds gauge fields as fields of Matrix " &
                  "sites, one for each direction, or one field of " &
                  "Vector[Matrix, d] sites"

template holdsLinks[T](site: T): bool = false

template holdsLinks[P, N: static[int]; G](
  site: TaggedMatrix[Complex[P], N, G]
): bool =
  true

template holdsLinks[P, N, K: static[int]; G](
  site: Vector[TaggedMatrix[Complex[P], N, G], K]
): bool =
  true

template isGauge*(T: typedesc): bool {.untyped.} =
  ## Whether fields with these sites can hold a gauge field.
  holdsLinks(default(T))

proc gaugeColors*(
  site: SiteType;
  fields: int;
  l: Lattice[RemixLanes]
): int {.raises.} =
  ## The N of the matrices in a gauge field.
  let
    inner = site.axes.len - 1
    directions =
      if inner == 1 and not site.axes[0].square: fields*site.axes[0].extent
      else: fields
  check(
    inner in 0..1 and site.axes[inner].square and
      site.element == ComplexElement and directions == l.geometry.rank,
    "this file format holds gauge fields, with one matrix for each direction"
  )
  site.axes[inner].extent

proc link*[P, N: static[int]; G](
  u: openArray[Field[TaggedMatrix[Complex[P], N, G]]];
  mu: int
): Field[TaggedMatrix[Complex[P], N, G]] {.untyped.} =
  ## The links in one direction.
  result = u[mu].lattice.newField(TaggedMatrix[Complex[P], N, G])
  copyField(result, u[mu])

proc link*[P, N, K: static[int]; G](
  u: openArray[Field[Vector[TaggedMatrix[Complex[P], N, G], K]]];
  mu: int
): Field[TaggedMatrix[Complex[P], N, G]] {.untyped.} =
  ## The links in one direction, copied out of the vectors.
  let l = u[0].lattice
  result = l.newField(TaggedMatrix[Complex[P], N, G])
  within Accelerator:
    let source = u[0].view(Read)
    var target = result.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = source[n]
      target[n] = site[mu]

proc setLink*[P, N: static[int]; G](
  u: var openArray[Field[TaggedMatrix[Complex[P], N, G]]];
  mu: int;
  x: Field[TaggedMatrix[Complex[P], N, G]]
) {.untyped.} =
  ## Replace the links in one direction.
  copyField(u[mu], x)

proc setLink*[P, N, K: static[int]; G](
  u: var openArray[Field[Vector[TaggedMatrix[Complex[P], N, G], K]]];
  mu: int;
  x: Field[TaggedMatrix[Complex[P], N, G]]
) {.untyped.} =
  ## Replace the links in one direction inside the vectors.
  let
    l = u[0].lattice
    started = u[0].storageReady
  within Accelerator:
    let source = x.view(Read)
    var target = fusionWrite(executionContext, u[0], started)

    parallel for n in l.sites(Dense):
      var site = default(Vector[TaggedMatrix[Complex[P], N, G], K])
      if started: site = target[n].value
      site[mu] = source[n]
      target[n] = site

proc neighbours*(l: Lattice[RemixLanes]; distance: int): StencilGeometry =
  ## A stencil with an entry for each dimension.
  result = l.newStencil()
  for mu in 0..<l.geometry.rank:
    var step = newSeq[int](l.geometry.rank)
    step[mu] = distance
    discard result.add(step)

proc traceSum[T](u: Field[T]): float64 {.untyped.} =
  let l = u.lattice
  var traces = l.newField(Real[D])
  within Accelerator:
    let x = u.view(Read)
    var y = traces.view(WriteDiscard)

    parallel for n in l.sites(Dense): y[n] = makeReal[D](widen(trace(x[n])).re)
  sum(traces).toDouble

proc planeSum[T](
  u: Field[T],
  v: Field[T];
  mu: int,
  nu: int;
  ahead: StencilGeometry
): float64 {.untyped.} =
  let l = u.lattice
  var traces = l.newField(Real[D])
  sequester Halo(ahead):
    exchange(u, v)
    within Accelerator:
      let
        a = u.view(Read)
        b = v.view(Read)
        s = ahead.view(Read)
      var y = traces.view(WriteDiscard)

      parallel for n in l.sites(Dense):
        let loop = (a[n]*b[n -> s[mu]])*adj(b[n]*a[n -> s[nu]])
        y[n] = makeReal[D](widen(trace(loop)).re)
  sum(traces).toDouble

proc colors[T; N: static[int]; G](u: Field[TaggedMatrix[T, N, G]]): int = N

proc linkTrace*[T](u: openArray[Field[T]]): float64 {.untyped.} =
  ## The mean of Re tr(U)/N.
  let l = u[0].lattice
  var scale = 0
  result = 0.0
  for mu in 0..<l.geometry.rank:
    let x = link(u, mu)
    result += traceSum(x)
    scale += colors(x)*l.globalSites
  result = result/float64(scale)

proc plaquette*[T](u: openArray[Field[T]]): float64 {.untyped.} =
  ## The mean of Re tr(P)/N.
  let
    l = u[0].lattice
    ahead = l.neighbours(1)
  var scale = 0
  result = 0.0
  for mu in 1..<l.geometry.rank:
    let x = link(u, mu)
    for nu in 0..<mu:
      result += planeSum(x, link(u, nu), mu, nu, ahead)
      scale += colors(x)*l.globalSites
  result = result/float64(scale)

func restoreRow[P, N: static[int]; G](
  u: var TaggedMatrix[Complex[P], N, G]
) {.untyped, acceleratorInline.} =
  when N == 2:
    u[1, 0] = -conj(u[0, 1])
    u[1, 1] = conj(u[0, 0])
  elif N == 3:
    for j in 0..2:
      let
        k = (j + 1) mod 3
        m = (j + 2) mod 3
      u[2, j] = conj(u[0, k]*u[1, m] - u[0, m]*u[1, k])

func restoreRow[P, N, K: static[int]; G](
  u: var Vector[TaggedMatrix[Complex[P], N, G], K]
) {.untyped.} =
  for mu in 0..<K: restoreRow(u.data[mu])

proc restoreRows*[T](u: var openArray[Field[T]]) {.untyped.} =
  ## Work out the last row of every SU(2) or SU(3) matrix from the others.
  let l = u[0].lattice
  for i in 0..<u.len:
    within Accelerator:
      var x = u[i].view(Write)

      parallel for n in l.sites(Dense):
        var site = x[n].value
        restoreRow(site)
        x[n] = site
