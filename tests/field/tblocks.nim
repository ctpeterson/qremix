#[
file: tests/field/tblocks.nim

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

## Loops over the lattices of a family: reads at `n -> coarse`, at its
## neighbours, the sites of blocks and of words, the coordinates of these
## sites, sums by block, and the block procedures, against sums on the host.

import qremix

proc linear(coords: Coordinates; first, rank: int; dims: openArray[int]): int =
  ## The lexicographic index of coords[first ..< first + rank] in dims
  var stride = 1
  result = 0
  for d in 0..<rank:
    result += coords[first + d]*stride
    stride *= dims[d]

proc blockLinear(coords: Coordinates; first: int; dims: openArray[int]): int =
  ## The index of the coarse site, of blocks of 2, that holds coords
  var c = coords
  for d in 0..<dims.len: c[first + d] = coords[first + d] div 2
  linear(c, first, dims.len, dims)

func hop(mu: int): array[4, int] =
  result = default(array[4, int])
  result[mu] = 1

let
  dims = [8, 8, 8, 16]
  coarseDims = [4, 4, 4, 8]
  ls = 4

proc checkMaps() =
  let
    four = newLattice(dims)
    five = four.extend(ls)
    coarse = four.coarsen([2, 2, 2, 2])
  var
    u = four.newField(Real[D])
    c = coarse.newField(Real[D])
    moved = five.newField(Real[D])
    spread = five.newField(Real[D])
    twice = five.newField(Real[D])
    shifted = five.newField(Real[D])
    asked = five.newField(int)
    blocks = five.newField(int)
  within Host:
    var
      a = u.view(WriteDiscard)
      b = c.view(WriteDiscard)
    for x in four.sites(Dense):
      a[x] = Real[D](four.globalLinear(x, UnsetParity))
    for x in coarse.sites(Dense):
      b[x] = Real[D](coarse.globalLinear(x, UnsetParity))

  # A read at n -> four, the sites of blocks and those of words
  within Accelerator:
    let
      a = u.view(Read)
      b = c.view(Read)
    var
      m = moved.view(WriteDiscard)
      s = spread.view(WriteDiscard)
    parallel for n in five.sites(Packed): m[n] = 3.0*a[n -> four]
    parallel for x in coarse.sites(Packed):
      for n in five.sites(x): s[n] = b[x]
  within Accelerator:
    let m = moved.view(Read)
    var t = twice.view(WriteDiscard)
    parallel for n in five.sites(Packed):
      let w = m[n]
      for y in n.unpack(): t[y] = 2.0*w[y]

  # The coordinates of the sites of words, of n -> four and of blocks
  within Accelerator:
    var
      q = asked.view(WriteDiscard)
      r = blocks.view(WriteDiscard)
    parallel for n in five.sites(Packed):
      for y in n.unpack():
        q[y] = four.globalLinear(y -> four, UnsetParity) +
          1000*five.coordinate(y, 0, UnsetParity)
    parallel for x in coarse.sites(Packed):
      for n in five.sites(x):
        r[n] = coarse.globalLinear(x, UnsetParity) +
          1000*five.coordinate(n, 0, UnsetParity)

  # A read at a neighbour of n -> four, whose halo the loop overlaps
  let st = four.newStencil:
    for mu in 0..<4:
      forward[mu]: hop(mu)
  for mu in 0..<4:
    sequester Halo(st):
      exchange(u)
      within Accelerator:
        let
          s = st.view(Read)
          a = u.view(Read)
        var d = shifted.view(WriteDiscard)
        parallel for n in five.sites(Packed):
          d[n] = a[n -> four -> s.forward[mu]]
    within Host:
      let d = shifted.view(Read)
      for n in five.sites(Dense):
        var x = five.globalCoords(n, UnsetParity)
        x[mu + 1] = (x[mu + 1] + 1) mod dims[mu]
        require(d[n].value == float64(linear(x, 1, 4, dims)),
                "a read at a neighbour of n -> four")

  # Patterns of four dimensions move within each slice of five.
  var
    v = five.newField(Real[D])
    hopped = five.newField(Real[D])
  within Host:
    var a = v.view(WriteDiscard)
    for n in five.sites(Dense):
      a[n] = Real[D](five.globalLinear(n, UnsetParity))
  let slices = five.newStencil:
    for mu in 0..<4:
      forward[mu]: hop(mu)
  for mu in 0..<4:
    sequester Halo(slices):
      exchange(v)
      within Accelerator:
        let
          s = slices.view(Read)
          a = v.view(Read)
        var d = hopped.view(WriteDiscard)
        parallel for n in five.sites(Packed): d[n] = a[n -> s.forward[mu]]
    within Host:
      let d = hopped.view(Read)
      for n in five.sites(Dense):
        var x = five.globalCoords(n, UnsetParity)
        x[mu + 1] = (x[mu + 1] + 1) mod dims[mu]
        require(d[n].value == float64(linear(x, 0, 5, @[ls] & @dims)),
                "a pattern of four dimensions on five")

  within Host:
    let
      m = moved.view(Read)
      s = spread.view(Read)
      t = twice.view(Read)
      q = asked.view(Read)
      r = blocks.view(Read)
    for n in five.sites(Dense):
      let x = five.globalCoords(n, UnsetParity)
      require(m[n].value == 3.0*float64(linear(x, 1, 4, dims)),
              "a read at n -> four")
      require(s[n].value == float64(blockLinear(x, 1, coarseDims)),
              "a write to the sites of a block")
      require(t[n].value == 2.0*m[n].value, "the sites of a word")
      require(q[n] == linear(x, 1, 4, dims) + 1000*x[0],
              "the coordinates of a word's sites and of n -> four")
      require(r[n] == blockLinear(x, 1, coarseDims) + 1000*x[0],
              "the coordinates of a block and of its sites")

proc checkCheckerboards() =
  let
    full = newLattice(dims)
    four = full.newCheckerboardLattice()
    five = full.extend(ls).newCheckerboardLattice([0, 1, 1, 1, 1], 1)
  var
    u = four.newField(Real[D])
    d = five.newField(Real[D])
  u.setParity(Odd)
  d.setParity(Odd)
  within Host:
    var a = u.view(WriteDiscard)
    for x in four.sites(Dense):
      a[x] = Real[D](four.globalLinear(x, Odd))
  within Accelerator:
    let a = u.view(Read)
    var b = d.view(WriteDiscard)
    parallel for n in five.sites(Packed): b[n] = a[n -> four]
  within Host:
    let b = d.view(Read)
    for n in five.sites(Dense):
      let x = five.globalCoords(n, Odd)
      require(b[n].value == float64(linear(x, 1, 4, dims)),
              "a checkerboard read at n -> four")

proc expectedSums(
  five: Lattice[RemixLanes];
  dims: openArray[int];
  size: int
): seq[float64] =
  ## The sums over the blocks of size^4 sites, by the global index of their
  ## coarse sites, of the values that `fill` gives
  var volume = 1
  for e in dims: volume *= e
  result = newSeq[float64](volume)
  for n in five.sites(Dense):
    var x = five.globalCoords(n, UnsetParity)
    let value = float64(x[0] + 10*x[1] + 100*x[4])
    for d in 1..4: x[d] = x[d] div size
    result[linear(x, 1, 4, dims)] += value

proc checkBlockSums() =
  let
    four = newLattice(dims)
    five = four.extend(ls)
    coarse = four.coarsen([2, 2, 2, 2])
    coarser = coarse.coarsen([2, 2, 2, 2])
    coarserDims = [2, 2, 2, 4]
  var
    f = five.newField(Real[S])
    narrow = coarse.newField(Real[S])
    sums = default(Field[Real[D]])
    dense = default(Field[Real[D]])
    doubled = default(Field[Real[D]])
    direct = default(Field[Real[D]])
  within Host:
    var a = f.view(WriteDiscard)
    for n in five.sites(Dense):
      let x = five.globalCoords(n, UnsetParity)
      a[n] = Real[S](x[0] + 10*x[1] + 100*x[4])

  within Accelerator:
    let a = f.view(Read)
    sums = reduce(coarse) for n in five.sites(Packed):
      return a[n]
    stash lexical := reduce(coarse) for n in five.sites(Dense):
      return a[n]
    fork twice := reduce(coarse) for n in five.sites(Packed):
      return 2.0*a[n]
    narrow := reduce(coarse) for n in five.sites(Packed):
      return a[n]
    direct = reduce(coarser) for n in five.sites(Packed):
      return a[n]
    dense = lexical
    doubled = twice
  let twoLevels = sums.blockSum(coarser)

  let expected = expectedSums(five, coarseDims, 2)
  within Host:
    let
      s = sums.view(Read)
      e = dense.view(Read)
      w = doubled.view(Read)
      z = narrow.view(Read)
    for x in coarse.sites(Dense):
      let want = expected[coarse.globalLinear(x, UnsetParity)]
      require(s[x].value == want, "a sum by block")
      require(e[x].value == want, "a sum by block of a dense loop")
      require(w[x].value == 2.0*want, "a fork of a sum by block")
      require(float64(z[x].value) == want, "a sum by block into a field")

  let further = expectedSums(five, coarserDims, 4)
  within Host:
    let
      s = direct.view(Read)
      t = twoLevels.view(Read)
    for x in coarser.sites(Dense):
      let want = further[coarser.globalLinear(x, UnsetParity)]
      require(s[x].value == want, "a sum over two levels of blocks")
      require(t[x].value == want, "a block sum of block sums")

type Site = Vector[Complex[S], 3]

proc siteValue(index, salt: int): Site =
  ## Small integers, whose sums are exact
  result = default(Site)
  for i in 0..<3:
    result.data[i] = Complex[S](
      float32((index*7 + i*3 + salt) mod 11 - 5),
      float32((index*5 + i + salt) mod 7 - 3)
    )

proc checkLibrary() =
  let
    fine = newLattice(dims)
    coarse = fine.coarsen([2, 2, 2, 2])
  var
    u = fine.newField(Site)
    v = fine.newField(Site)
    basis = fine.newField(Vector[Site, 2])
  within Host:
    var
      a = u.view(WriteDiscard)
      b = v.view(WriteDiscard)
      w = basis.view(WriteDiscard)
    for n in fine.sites(Dense):
      let k = fine.globalLinear(n, UnsetParity)
      a[n] = siteValue(k, 0)
      b[n] = siteValue(k, 1)
      var two = default(Vector[Site, 2])
      two.data[0] = siteValue(k, 2)
      two.data[1] = siteValue(k, 3)
      w[n] = two

  let
    sums = u.blockSum(coarse)
    dots = u.blockInnerProduct(v, coarse)
    norms = u.blockNorm2(coarse)
    projected = u.blockProject(basis, coarse)
    promoted = projected.blockPromote(basis)

  # The same on the host, by the global index of coarse sites
  var volume = 1
  for e in coarseDims: volume *= e
  var
    sum = newSeq[Vector[Complex[D], 3]](volume)
    dot = newSeq[Complex[D]](volume)
    norm = newSeq[float64](volume)
    projection = newSeq[Vector[Complex[D], 2]](volume)
  for n in fine.sites(Dense):
    let
      k = fine.globalLinear(n, UnsetParity)
      c = blockLinear(fine.globalCoords(n, UnsetParity), 0, coarseDims)
      x = siteValue(k, 0)
      y = siteValue(k, 1)
    for i in 0..<3:
      sum[c].data[i] = sum[c].data[i] + widen(x.data[i])
      dot[c] = dot[c] + widen(conj(x.data[i])*y.data[i])
      let (re, im) = (float64(x.data[i].re), float64(x.data[i].im))
      norm[c] += re*re + im*im
    for j in 0..<2:
      let b = siteValue(k, 2 + j)
      for i in 0..<3:
        projection[c].data[j] =
          projection[c].data[j] + widen(conj(b.data[i])*x.data[i])

  within Host:
    let
      s = sums.view(Read)
      d = dots.view(Read)
      m = norms.view(Read)
      p = projected.view(Read)
    for x in coarse.sites(Dense):
      let c = coarse.globalLinear(x, UnsetParity)
      for i in 0..<3:
        require(s[x][i] == sum[c].data[i], "blockSum")
      require(d[x] == dot[c], "blockInnerProduct")
      require(m[x].value == norm[c], "blockNorm2")
      for j in 0..<2:
        require(p[x][j] == projection[c].data[j], "blockProject")

  within Host:
    let r = promoted.view(Read)
    for n in fine.sites(Dense):
      let
        k = fine.globalLinear(n, UnsetParity)
        c = blockLinear(fine.globalCoords(n, UnsetParity), 0, coarseDims)
      var want = default(Site)
      for j in 0..<2:
        let
          z = projection[c].data[j]
          scale = Complex[S](float32(z.re), float32(z.im))
        want = want + siteValue(k, 2 + j)*scale
      for i in 0..<3:
        require(r[n][i] == want.data[i], "blockPromote")

remix.init()
checkMaps()
checkCheckerboards()
checkBlockSums()
checkLibrary()
remix.finalize()
