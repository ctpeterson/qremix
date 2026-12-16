#[
file: src/qremix/io/formats/openqcd.nim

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

## openQCD's gauge fields: little-endian double precision, SU(3). The file
## visits sites with an odd sum of coordinates, z fastest and t slowest. Each
## holds the eight links that touch it, forwards and backwards along t, x, y
## and z. The header is the lattice and three times the mean plaquette.

import qremix/field/expressions
import qremix/field/sitefields
import qremix/io/gauge
import qremix/io/records
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

const
  HeaderBytes = 24
  LinkBytes = 9*2*8

proc checkOpenQcd(
  site: SiteType;
  fields: int;
  l: Lattice[RemixLanes]
) {.raises.} =
  check(
    l.geometry.rank == 4 and l.geometry.checker < 0 and
      gaugeColors(site, fields, l) == 3,
    "openQCD files hold four-dimensional SU(3) gauge fields"
  )
  for n in l.fileDims:
    check(n mod 2 == 0, "openQCD files need even lattice extents")
  check(l.geometry.full[2] mod 2 == 0, "openQCD files need an even local z")

proc openQcdDims*(file: SharedFile): seq[int] {.raises.} =
  ## The lattice of an openQCD file, or nothing.
  result = @[]
  if file.size < HeaderBytes: return
  let head = file.get(0, 16)
  for i in [1, 2, 3, 0]:
    let n = number(head, 4*i, 4, false)
    if n == 0 or n > 4096'u64: return @[]
    result.add int(n)
  if file.size != HeaderBytes + volume(result)*4*LinkBytes: result = @[]

proc openQcdRecords*(file: SharedFile): seq[FieldRecord] {.raises.} =
  ## The one record of an openQCD file.
  @[FieldRecord(
    format: OpenQCD,
    datatype: "QDP_D3_ColorMatrix",
    dims: file.openQcdDims,
    offset: HeaderBytes,
    siteBytes: 4*LinkBytes
  )]

proc linksTransfer(l: Lattice[RemixLanes]; site: SiteType): Transfer =
  Transfer(
    offset: HeaderBytes,
    region: l.oneParity(Odd, [2, 1, 0, 3]),
    numbers: site.stored(1, ord(Float64))
  )

func forwards(mu: int): int =
  ## Where a site's link forwards along mu is among its eight. The one
  ## backwards follows it.
  2*((mu + 1) mod 4)

proc collect[T](
  links: var Field[Vector[T, 8]];
  u: Field[T];
  mu: int;
  behind: StencilGeometry
) {.untyped.} =
  ## Put the links in one direction on both of the sites that they join.
  let
    l = u.lattice
    ahead = forwards(mu)
    started = links.storageReady
  sequester Halo(behind):
    exchange(u)
    within Accelerator:
      let
        a = u.view(Read)
        s = behind.view(Read)
      var x = fusionWrite(executionContext, links, started)

      parallel for n in l.sites(Dense):
        var site = default(Vector[T, 8])
        if started: site = x[n].value
        site[ahead] = a[n]
        site[ahead+1] = a[n -> s[mu]]
        x[n] = site

proc distribute[T](
  links: Field[Vector[T, 8]];
  mu: int;
  next: StencilGeometry
): Field[T] {.untyped.} =
  ## Every link in one direction. Even sites find theirs at its far end.
  let
    l = links.lattice
    ahead = forwards(mu)
  result = l.newField(T)
  within Accelerator:
    let
      x = links.view(Read)
      s = next.view(Read)
    var y = result.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      if l.siteParity(l.globalCoords(n, UnsetParity)) == Odd:
        let site = x[n]
        y[n] = site[ahead]
      else:
        let site = x[n -> s[mu]]
        y[n] = site[ahead+1]

proc newLinks[P, N: static[int]; G](
  u: openArray[Field[TaggedMatrix[Complex[P], N, G]]]
): Field[Vector[TaggedMatrix[Complex[P], N, G], 8]] {.untyped.} =
  u[0].lattice.newField(Vector[TaggedMatrix[Complex[P], N, G], 8])

proc newLinks[P, N, K: static[int]; G](
  u: openArray[Field[Vector[TaggedMatrix[Complex[P], N, G], K]]]
): Field[Vector[TaggedMatrix[Complex[P], N, G], 8]] {.untyped.} =
  u[0].lattice.newField(Vector[TaggedMatrix[Complex[P], N, G], 8])

proc readOpenQcd*[T](
  file: SharedFile;
  r: FieldRecord;
  fs: var openArray[Field[T]]
) {.untyped, raises.} =
  ## Read an SU(3) gauge field. The file holds the links of the odd sites,
  ## and the even sites get theirs through a halo exchange.
  let
    l = fs[0].lattice
    site = siteType(fs[0])
  checkOpenQcd(site, fs.len, l)
  discard r.transfer(l, site.fit(fs.len, r.siteBytes))
  when isGauge(T):
    var links = newLinks(fs)
    var fields = asArray(links)
    discard load(file, linksTransfer(l, siteType(links)), fields)
    let next = l.neighbours(1)
    sequester Halo(next):
      exchange(links)
      for mu in 0..3: setLink(fs, mu, distribute(links, mu, next))
  else: check(false, NotLinks)

proc writeOpenQcd*[T](
  file: SharedFile;
  fs: openArray[Field[T]]
) {.untyped, raises.} =
  ## Write a four-dimensional SU(3) gauge field. Every link reaches the odd
  ## site at either end of it through a halo exchange.
  let l = fs[0].lattice
  checkOpenQcd(siteType(fs[0]), fs.len, l)
  when isGauge(T):
    var head = ""
    for mu in [3, 0, 1, 2]: head.addNumber(uint64(l.fileDims[mu]), 4, false)
    head.addNumber(cast[uint64](3.0*plaquette(fs)), 8, false)
    file.put(0, head)

    var links = newLinks(fs)
    let behind = l.neighbours(-1)
    for mu in 0..3: collect(links, link(fs, mu), mu, behind)
    discard store(file, linksTransfer(l, siteType(links)), asArray(links))
  else: check(false, NotLinks)
