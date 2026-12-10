#[
file: tests/nimony/tdense.nim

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

## Dense loops address each scalar site of packed and lexicographic fields.

import qremix

import std/assertions
import std/syncio

type Site = Vector[Matrix[Complex[D], 2], 3]

func component(site: int; a, i, j: int): Complex[D] =
  complex[D](float64(site), float64(4*a + 2*i + j))

func siteValue(site: int): Site =
  result = default(Site)
  for a in 0..<3:
    for i in 0..<2:
      for j in 0..<2: result.data[a].data[i][j] = component(site, a, i, j)

func matches(x, y: Site): bool =
  result = true
  for a in 0..<3:
    for i in 0..<2:
      for j in 0..<2:
        if x.data[a].data[i][j] != y.data[a].data[i][j]: result = false

proc mismatches(
  l: Lattice[RemixLanes];
  f: Field[Site];
  parity, offset: int
): int =
  result = 0
  within Host:
    let v = f.view(Read)

    for n in l.sites(Dense):
      let site = l.globalLinear(n, parity)

      if not matches(v[n], siteValue(site + offset)): inc result

proc testSites(l: Lattice[RemixLanes]; parity: int) =
  var
    packed = l.newField(Site)
    components = l.newField(Site)
    scalar = l.newField(Site, layout = Lexicographic)
    copied = l.newField(Site)

  if parity != UnsetParity:
    packed.setParity(parity)
    components.setParity(parity)
    scalar.setParity(parity)
    copied.setParity(parity)

  # Packed views alone. Whole sites and single components reach one lane each.
  within Accelerator:
    var
      p = packed.view(WriteDiscard)
      c = components.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, parity)

      p[n] = siteValue(site)
      for a in 0..<3:
        for i in 0..<2:
          for j in 0..<2: c[n][a][i, j] = component(site, a, i, j)
  assert mismatches(l, packed, parity, 0) == 0
  assert mismatches(l, components, parity, 0) == 0

  # One loop over both layouts must pair the same physical sites.
  within Accelerator:
    let p = packed.view(Read)
    var s = scalar.view(WriteDiscard)

    parallel for n in l.sites(Dense): s[n] = p[n]
  within Accelerator:
    let s = scalar.view(Read)
    var c = copied.view(WriteDiscard)

    parallel for n in l.sites(Dense): c[n] = s[n]
  assert mismatches(l, scalar, parity, 0) == 0
  assert mismatches(l, copied, parity, 0) == 0

  # Each site is visited once, and an update leaves the other lanes alone.
  within Accelerator:
    var c = copied.view(Write)

    parallel for n in l.sites(Dense):
      let odd = (l.globalLinear(n, parity) and 1) == 1

      for a in 0..<3:
        for i in 0..<2:
          for j in 0..<2:
            if odd: c[n][a][i, j] = c[n][a][i, j] + complex[D](2.0)
  var wrong = 0

  within Host:
    let c = copied.view(Read)

    for n in l.sites(Dense):
      let site = l.globalLinear(n, parity)

      if not matches(c[n], siteValue(site + 2*(site and 1))): inc wrong
  assert wrong == 0

proc testSlots(l: Lattice[RemixLanes]; parity: int) =
  # Workers may share a packed word of components narrower than a machine word.
  var
    bytes = l.newField(uint8)
    halves = l.newField(Complex[H])
    slots = l.newField(int64)

  if parity != UnsetParity:
    bytes.setParity(parity)
    halves.setParity(parity)
    slots.setParity(parity)
  within Accelerator:
    var
      b = bytes.view(WriteDiscard)
      h = halves.view(WriteDiscard)
      s = slots.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      b[n] = uint8(n.slot and 127)
      h[n] = complex[H](float64(n.slot and 127), -1.5)
      s[n] = int64(n.slot)
  var
    wrong = 0
    expected = 0

  within Host:
    let
      b = bytes.view(Read)
      h = halves.view(Read)
      s = slots.view(Read)

    # A host loop outside `parallel` keeps its lexicographic order.
    for n in l.sites(Dense):
      let low = expected and 127

      if n.slot != expected or s[n] != int64(expected): inc wrong
      if b[n] != uint8(low): inc wrong
      if h[n] != complex[H](float64(low), -1.5): inc wrong
      inc expected
  assert wrong == 0 and expected == l.localSites

remixInit()
let
  full = newLattice([8*worldSize(), 8, 4], mpi = [worldSize(), 1, 1])
  checker = full.newCheckerboardLattice()

testSites(full, UnsetParity)
testSlots(full, UnsetParity)
for parity in [Even, Odd]:
  testSites(checker, parity)
  testSlots(checker, parity)
if worldRank() == 0: echo "dense loops passed, lanes = ", RemixLanes
remixFinalize()
