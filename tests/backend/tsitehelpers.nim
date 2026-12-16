#[
file: tests/backend/tsitehelpers.nim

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

## Checked helpers, including shifted reads used only inside a helper.

import qremix

const Near = forwardStencil(1)

type
  Link = Matrix[Complex[D], 3]
  Links = Vector[SpecialUnitaryMatrix[D, 3], 4]

type
  IdentityOp = object
  First = object
  Pair = Vector[Real[D], 2]

func projectionKey(p: typedesc[First]; e: StencilEntry): int = 0

func project(p: typedesc[First]; x: Pair; key: int): Real[D] = x[0]

func projected(
  x: ProjectedView[Pair, Real[D], First];
  h: StencilView[Near];
  n: Site
): Real[D] {.acceleratorInline.} =
  x[n -> h.forward[0]] + x[n -> h[0]]

proc apply[T](op: IdentityOp; dest: var T; src: T) = dest = src

proc checkedCopy[T; O: FieldOperator[T]](dest: var T; src: T; op: O) =
  apply(op, dest, src)

proc testOperator() =
  var
    plain = makeReal[D](0)
    word = default(Word[Real[D], RemixLanes])
    expected = word
  checkedCopy(plain, makeReal[D](3), IdentityOp())
  for i in 0..<RemixLanes: expected[i] = makeReal[D](i + 1)
  checkedCopy(word, expected, IdentityOp())
  require(plain == makeReal[D](3), "operator on plain elements")
  for i in 0..<RemixLanes:
    require(word[i] == expected[i], "operator on packed elements")

func staple(a, b, c: Link): Link {.acceleratorInline.} =
  a*b*adj(c)

func keep(x: Links): Links {.acceleratorInline.} =
  let y: Links = x
  var z: Vector[SpecialUnitaryMatrix[D, 3], 4] = default(Links)
  for i in 0..<4: z[i] = y[i]
  z

func magnitude(x: Real[D]): Real[D] {.acceleratorInline.} =
  if x < 0.0: -x
  else: x

func shifted(
  x: FieldView[Real[D], Read];
  h: StencilView[Near];
  n: Site
): Real[D] {.acceleratorInline.} =
  let a: Real[D] = x[n -> h.forward[0]]
  a + x[n -> h[0]]

proc clear[N: static[int]](x: var Field[Matrix[Complex[D], N]]) =
  # Each specialization needs a distinct kernel export.
  let l = x.lattice
  within Accelerator:
    var v = x.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      v[n] = default(Matrix[Complex[D], N])

proc check(l: Lattice[RemixLanes]) =
  let h = l.newStencil(Near)
  var
    src = l.newField(Real[D])
    dst = src.newLike()
    pair = l.newField(Pair)
    projectedResult = src.newLike()
    group = l.newField(Links)
    copy = group.newLike()
    small = l.newField(Matrix[Complex[D], 2])
    links = l.newField(Link)
    outp = links.newLike()
  group.fill(default(Links))
  clear(small)
  clear(links)
  within Accelerator:
    let
      g = group.view(Read)
      u = links.view(Read)
    var
      p = src.view(WriteDiscard)
      r = pair.view(WriteDiscard)
      q = copy.view(WriteDiscard)
      v = outp.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      q[n] = keep(g[n])
      v[n] = staple(u[n], u[n], u[n])
      for y in n.unpack():
        p[y] = magnitude(makeReal[D](-l.globalLinear(y, UnsetParity)))

        var value = default(Pair)
        value[0] = makeReal[D](l.globalLinear(y, UnsetParity) + 5)
        r[y] = value

  sequester Halo(h), Async:
    src.exchange()
    let first = pair.exchange(First)
    within Accelerator:
      let
        s = h.view(Read)
        x = src.view(Read)
        v = first.view(Read)
      var y = dst.view(WriteDiscard)
      var z = projectedResult.view(WriteDiscard)
      parallel for n in l.sites(Packed): z[n] = projected(v, s, n)
      parallel for n in l.sites(Packed): y[n] = shifted(x, s, n)

  within Host:
    let v = dst.view(Read)
    let w = projectedResult.view(Read)
    for n in l.sites(Dense):
      let i = l.globalLinear(n, UnsetParity)
      require(w[n] == makeReal[D](2*((i + 1) mod 32 + 5)),
              "projected shifted helper")
      require(v[n] == makeReal[D](2*((i + 1) mod 32)), "shifted helper")

remix.init()
testOperator()
check(newLattice([32]))
remix.finalize()
