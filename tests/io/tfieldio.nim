#[
file: tests/io/tfieldio.nim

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

## Write and read fields of many types in every file format. check-files.py
## passes a directory of independently made files, which must hold the same
## fields, and compares ours with them.

import qremix
import qremix/io/gauge
import qremix/io/sharedfile

import std/cmdline
import std/dirs
import std/paths
import std/syncio

type
  Gauge[P: static[int]] = Vector[Matrix[Complex[P], nc], 4]
  Propagator = Matrix[Matrix[Complex[S], nc], 4]

type
  Mixed = object
    count: int16
    weight: float64
    flag: bool
    pair: array[2, float32]
  Milc = object
    ## The layout of MILC's generator state.
    words: array[9, uint32]
    cached: bool
    spare: float64

var
  directory {.threadvar.}: string
  references {.threadvar.}: bool
  interleaved {.threadvar.}: bool ## Ranks take turns along the file.

proc getpid(): cint {.importc: "getpid", header: "<unistd.h>".}

proc lattice(dims: openArray[int]): Lattice[RemixLanes] {.untyped.} =
  let ranks = worldSize()

  if interleaved and dims[0] mod ranks == 0:
    var mpi: seq[int] = @[ranks]

    for d in 1..<dims.len: mpi.add 1
    newLattice(dims, mpi = mpi)
  else: newLattice(dims)

func sample(index, k: int): float64 =
  ## Number k of a site. Every precision represents it exactly.
  float64((7*index + 3*k) mod 61) + float64(k mod 16)/16.0

proc setNumbers[T: SomeFloat](x: var T; index: int; k: var int) {.untyped.} =
  x = T(sample(index, k))
  inc k

proc setNumbers(x: var Half; index: int; k: var int) =
  x = toHalf(float32(sample(index, k)))
  inc k

proc setNumbers[T: SomeInteger](x: var T; index: int; k: var int) {.untyped.} =
  x = T((7*index + 3*k) mod 100)
  inc k

proc setNumbers(x: var bool; index: int; k: var int) =
  x = (index + k) mod 2 == 1
  inc k

proc setNumbers[N: static[int]; T](
  x: var array[N, T];
  index: int;
  k: var int
) {.untyped.} =
  for i in 0..<N: setNumbers(x[i], index, k)

proc setNumbers[T: object|tuple](x: var T; index: int; k: var int) {.untyped.} =
  for member in fields(x): setNumbers(member, index, k)

proc site[T](t: typedesc[T]; index: int): T {.untyped.} =
  var k = 0

  result = default(T)
  setNumbers(result, index, k)

proc numbers[T: SomeNumber|bool](x: T; values: var seq[float64]) {.untyped.} =
  when T is bool: values.add float64(ord(x))
  else: values.add float64(x)

proc numbers(x: Half; values: var seq[float64]) =
  values.add float64(toSingle(x))

proc numbers[N: static[int]; T](
  x: array[N, T];
  values: var seq[float64]
) {.untyped.} =
  for i in 0..<N: numbers(x[i], values)

proc numbers[T: object|tuple](x: T; values: var seq[float64]) {.untyped.} =
  for member in fields(x): numbers(member, values)

func fileIndex(
  l: Lattice[RemixLanes];
  n: LaneIndex[RemixLanes];
  parity: int
): int =
  ## The place of a site in a file.
  let g = l.geometry
  var
    x = l.globalCoords(n, parity)
    stride = 1

  if g.checker >= 0: x[g.checker] = x[g.checker] div 2
  result = 0
  for d in 0..<g.rank:
    result += stride*x[d]
    stride *= l.fileDims[d]

proc blank[T](
  l: Lattice[RemixLanes];
  t: typedesc[T];
  layout: FieldLayout;
  parity: int
): Field[T] {.untyped.} =
  result = l.fieldWithLayout(T, layout)
  if parity != UnsetParity: result.setParity(parity)

proc fillSamples[T](f: var Field[T]) {.untyped.} =
  let
    l = f.lattice
    parity = f.parity

  within Host:
    var v = f.view(WriteDiscard)

    for n in l.sites(Dense): v[n] = site(T, fileIndex(l, n, parity))

proc requireSamples[T](f: Field[T]; what: string) {.untyped.} =
  let
    l = f.lattice
    parity = f.parity

  within Host:
    let v = f.view(Read)

    for n in l.sites(Dense):
      var found, expected: seq[float64] = @[]

      numbers(v[n], found)
      numbers(site(T, fileIndex(l, n, parity)), expected)
      if found != expected: panic("wrong values in " & what & "\n")

proc isolate() =
  ## Let no rank start on a file before the others are done with it.
  barrier()

template rejects(code: ErrorCode; what: string; body: untyped) {.untyped.} =
  block:
    var found = Success
    try: body
    except ErrorCode as raised: found = raised
    if found != code: panic("expected an error: " & what & "\n")

proc check[T](
  l: Lattice[RemixLanes];
  t: typedesc[T];
  name: string;
  parity: int = UnsetParity;
  precision: int = 0
) {.untyped, raises.} =
  ## Use the formats for every type, and both storage layouts.
  for format in [SciDAC, NumPy, Binary]:
    let
      ending =
        if format == SciDAC: ".lime" elif format == NumPy: ".npy" else: ".bin"
      path = directory & "/" & name & ending
      known = if format == Binary: Binary else: Automatic
    var
      a = l.blank(T, AoSoA, parity)
      b = l.blank(T, Lexicographic, parity)

    fillSamples(a)
    sequester IO[Write](path, format, precision): write(a)
    if references:
      sequester IO[Read](directory & "/reference/" & name & ending, known):
        read(b)
      requireSamples(b, "reference " & name & ending)
    if format != Binary or precision == 0:
      a = l.blank(T, AoSoA, parity)
      sequester IO[Read](path, known): read(b)
      requireSamples(b, name & ending)
      sequester IO[Write](directory & "/again" & ending, format, precision):
        write(b)
      sequester IO[Read](directory & "/again" & ending, known): read(a)
      requireSamples(a, name & ending & ", unpacked")

proc allTypes() {.raises.} =
  let four = lattice([4, 4, 4, 8])

  check(four, Real[D], "real")
  check(four, Real[S], "single")
  check(four, Real[H], "half")
  check(four, Complex[S], "complex")
  check(four, Complex[H], "halfcomplex")
  check(four, Vector[Complex[D], nc], "colorvector")
  check(four, Matrix[Complex[D], nc], "colormatrix")
  check(four, SpinorSite[S, 4], "diracfermion")
  check(four, SpinorSite[D, 2], "halffermion")
  check(four, Propagator, "propagator")
  check(four, Gauge[D], "gauge")
  check(four, Gauge[S], "gaugesingle")
  check(four, Vector[Real[S], 5], "realvector")
  check(four, Matrix[Real[D], 2], "realmatrix")
  check(four, array[3, float32], "array")
  check(four, float64, "float64")
  check(four, bool, "bool")
  check(four, int8, "int8")
  check(four, uint8, "uint8")
  check(four, int16, "int16")
  check(four, int32, "int32")
  check(four, uint32, "uint32")
  check(four, int64, "int64")
  check(four, uint64, "uint64")
  check(four, Vector[int32, 3], "intvector")
  check(four, tuple[a: float32, b: uint8], "tuple")
  check(four, Mixed, "mixed")
  check(four, Vector[Mixed, 2], "mixedvector")
  check(four, Milc, "milc")

  # Stored in another precision
  check(four, Gauge[D], "narrowed", precision = S)
  check(four, SpinorSite[S, 4], "widened", precision = D)
  check(four, Real[H], "fromhalf", precision = D)
  check(four, Real[D], "tohalf", precision = H)

  # Other lattices
  check(lattice([32]), Complex[D], "dims1")
  check(lattice([16, 8]), Complex[D], "dims2")
  check(lattice([3, 8, 8]), Complex[D], "dims3")
  check(lattice([3, 8, 8]), Vector[Matrix[Complex[D], nc], 3], "gauge3")
  check(lattice([2, 4, 4, 2, 8]), Complex[D], "dims5")

  # Both parities of a checkerboard
  let half = lattice([8, 4, 4, 8]).newCheckerboardLattice()
  for parity in [Even, Odd]:
    check(half, Vector[Complex[D], nc], "parity" & $parity, parity)

proc severalFields() {.raises.} =
  ## One record of several fields, and several records of one field.
  let
    l = lattice([4, 4, 4, 8])
    copy = directory & "/copy.lime"
  var
    links = [
      l.newField(Matrix[Complex[D], nc]), l.newField(Matrix[Complex[D], nc]),
      l.newField(Matrix[Complex[D], nc]), l.newField(Matrix[Complex[D], nc])
    ]
    gauge = l.newField(Gauge[D])
    phase = l.newField(Complex[S])
    mask = l.newField(uint8)

  fillSamples(gauge)
  for mu in 0..3: links[mu] = link(asArray(gauge), mu)
  for name in ["links.lime", "links.npy", "links.bin"]:
    let path = directory & "/" & name

    sequester IO[Write](path, if name == "links.bin": Binary else: Automatic):
      write(links)
    for mu in 0..3: links[mu].fill(default(Matrix[Complex[D], nc]))
    sequester IO[Read](path, if name == "links.bin": Binary else: Automatic):
      read(links)
    var fields = asArray(gauge)
    for mu in 0..3: setLink(fields, mu, links[mu])
    requireSamples(gauge, name)

  # The four links of one site make up a gauge field.
  gauge.fill(default(Gauge[D]))
  sequester IO[Read](directory & "/links.lime"): read(gauge)
  requireSamples(gauge, "a gauge field from links")

  # Several records in one file
  let path = directory & "/several.lime"

  fillSamples(phase)
  fillSamples(mask)
  sequester IO[Write](path, metadata = "<ensemble>7</ensemble>"):
    write(gauge, "<id>links</id>")
    write(phase, "<id>phase</id>")
    write(mask)

  phase.fill(default(Complex[S]))
  mask.fill(0'u8)
  let file = IO[Read](path)
  sequester file:
    require(
      file.len == 3 and file.metadata == "<ensemble>7</ensemble>" and
        file[1].metadata == "<id>phase</id>" and
        file[0].datatype == "QDP_D3_ColorMatrix" and
        file[1].dims == l.fileDims,
      "what a file says about its records"
    )
    read(mask, 2)
    read(phase, 1)
    rejects ValueError, "no such record": read(phase, 3)
    rejects ValueError, "a record of another type": read(phase, 0)
  requireSamples(phase, "the second record")
  requireSamples(mask, "the third record")

  # Copy records from one file to another, with both open.
  phase.fill(default(Complex[S]))
  mask.fill(0'u8)
  sequester file, IO[Write](copy):
    file.read(phase, 1)
    write(phase)
    file.read(mask, 2)
    write(mask)
  phase.fill(default(Complex[S]))
  mask.fill(0'u8)
  sequester IO[Read](copy):
    read(phase)
    read(mask, 1)
  requireSamples(phase, "the first copied record")
  requireSamples(mask, "the second copied record")

func unitary[P: static[int]](
  t: typedesc[Matrix[Complex[P], nc]];
  index: int
): Matrix[Complex[P], nc] {.untyped.} =
  ## An SU(3) matrix made of three rotations. check-files.py has the same.
  func rotation(
    t: typedesc[Matrix[Complex[P], nc]];
    i: int,
    j: int,
    k: int
  ): Matrix[Complex[P], nc] {.untyped.} =
    # A Pythagorean triple for exact cosines and sines
    const
      c = [0.6, 0.28, 0.8, -0.6, 0.96]
      s = [0.8, 0.96, -0.6, 0.8, 0.28]
    let
      n = k mod 5
      m = (k div 5) mod 5

    result = default(Matrix[Complex[P], nc])
    for a in 0..2: result[a, a] = makeComplex[P](1)
    result[i, i] = makeComplex[P](c[n])
    result[j, j] = makeComplex[P](c[n])
    result[i, j] = makeComplex[P](s[n]*c[m], s[n]*s[m])
    result[j, i] = makeComplex[P](-s[n]*c[m], s[n]*s[m])

  rotation(Matrix[Complex[P], nc], 0, 1, index)*
    rotation(Matrix[Complex[P], nc], 1, 2, index + 7)*
    rotation(Matrix[Complex[P], nc], 0, 2, 2*index + 3)

proc fillGauge[P: static[int]](u: var Field[Gauge[P]]) {.untyped.} =
  let l = u.lattice

  within Host:
    var v = u.view(WriteDiscard)

    for n in l.sites(Dense):
      var x = default(Gauge[P])

      for mu in 0..3:
        x[mu] = unitary(
          Matrix[Complex[P], nc], 4*l.globalLinear(n, UnsetParity) + mu
        )
      v[n] = x

proc distance[P: static[int]](
  u: Field[Gauge[P]];
  path: string;
  format: FileFormat
): float64 {.untyped, raises.} =
  var x = u.lattice.newField(Gauge[P])

  x.fill(default(Gauge[P]))
  let file = IO[Read](path)
  sequester file:
    require(file[0].format == format, "recognized format")
    read(x)
  var difference = x - u
  norm2(difference)/norm2(u)

proc gaugeFormats() {.raises.} =
  let l = lattice([4, 4, 4, 8])
  var
    u = l.newField(Gauge[D])
    single = l.newField(Gauge[S])

  fillGauge(u)
  fillGauge(single)
  for (name, format) in [
    ("su3.ildg", ILDG), ("su3.nersc", NERSC), ("su3.openqcd", OpenQCD),
    ("su3.milc", MILC)
  ]:
    let
      path = directory & "/" & name
      exact = if format == MILC: 1.0e-14 else: 1.0e-30
    var
      links: seq[Field[Matrix[Complex[D], nc]]] = @[]
      back = l.newField(Gauge[D])
      scalar = l.newField(Real[D])

    sequester IO[Write](path, format): write(u)
    require(distance(u, path, format) < exact, "gauge format round trip")
    require(distance(single, path, format) < 1.0e-14, "gauge in single")
    if references:
      let theirs = directory & "/reference/" & name
      require(distance(u, theirs, format) < exact, "gauge format reference")

    # An array of links is as good as one field.
    for mu in 0..3: links.add link(asArray(u), mu)
    sequester IO[Write](path & ".links", format): write(links)
    require(distance(u, path & ".links", format) < exact, "separate links")
    for mu in 0..3: links[mu].fill(default(Matrix[Complex[D], nc]))
    sequester IO[Read](path): read(links)
    var fields = asArray(back)
    for mu in 0..3: setLink(fields, mu, links[mu])
    back = back - u
    require(norm2(back)/norm2(u) < exact, "reading separate links")

    scalar.fill(makeReal[D](1))
    rejects ValueError, "scalar in a gauge format":
      sequester IO[Write](path & ".bad", format): write(scalar)
    rejects ValueError, "gauge field read as a scalar":
      sequester IO[Read](path): read(scalar)

  sequester IO[Write](directory & "/su3.nersc32", NERSC, S): write(u)
  sequester IO[Write](directory & "/su3.ildg32", ILDG): write(single)
  if references:
    for name in ["su3.nersc32", "su3.rows", "su3.little", "su3.milcbig"]:
      let
        theirs = directory & "/reference/" & name
        format = if name == "su3.milcbig": MILC else: NERSC
      require(distance(u, theirs, format) < 1.0e-13, "reference variety")

proc damage(path: string; offset: int) {.raises.} =
  ## Change one byte of a file, counted from its end if negative.
  if worldRank() == 0:
    var bytes = readFile(path)
    let at = if offset < 0: bytes.len + offset else: offset

    bytes[at] = char(ord(bytes[at]) xor 4)
    writeFile(path & ".damaged", bytes)
  isolate()

proc failures() {.raises.} =
  let
    l = lattice([4, 4, 4, 8])
    kept = directory & "/kept.lime"
  var
    u = l.newField(Gauge[D])
    x = l.newField(Real[D])
    other = lattice([8, 4, 4, 8]).newField(Real[D])
  fillGauge(u)
  fillSamples(x)

  # A checksum finds a damaged value.
  for (name, format, at) in [
    ("su3.ildg", ILDG, 4000), ("su3.nersc", NERSC, -9), ("su3.milc", MILC, 200)
  ]:
    let path = directory & "/" & name

    damage(path, at)
    rejects ValueError, "damaged " & name:
      sequester IO[Read](path & ".damaged"): read(u)

  # Matrices in an array have the shape of links, but no gauge routine knows
  # them.
  for (name, format) in [("arrays.nersc", NERSC), ("arrays.openqcd", OpenQCD)]:
    var arrays = l.newField(array[4, Matrix[Complex[D], nc]])

    rejects ValueError, "an array of matrices as " & name:
      sequester IO[Write](directory & "/" & name, format): write(arrays)

  rejects IOError, "no file":
    sequester IO[Read](directory & "/none.lime"): read(x)
  rejects IOError, "no directory":
    sequester IO[Write]("/proc/none/x.lime"): write(x)
  rejects ValueError, "unknown format":
    sequester IO[Read](directory & "/real.bin"): read(x)
  for name in ["real.lime", "real.npy"]:
    var text = l.newField(uint8)

    rejects ValueError, "another lattice":
      sequester IO[Read](directory & "/" & name): read(other)
    rejects ValueError, "another type":
      sequester IO[Read](directory & "/" & name): read(text)
  if worldRank() == 0:
    let bytes = readFile(directory & "/real.lime")
    writeFile(directory & "/short.lime", bytes[0..<bytes.len div 2])
  isolate()
  rejects ValueError, "half a file":
    sequester IO[Read](directory & "/short.lime"): read(x)
  rejects ValueError, "second record":
    sequester IO[Write](directory & "/two.npy"):
      write(x)
      write(x)
  rejects IOError, "an abandoned file":
    sequester IO[Read](directory & "/two.npy"): read(x)

  # Leaving the scope early keeps the old file.
  sequester IO[Write](kept): write(x)
  rejects ValueError, "an error after a record":
    sequester IO[Write](kept):
      write(u)
      raise ValueError
  sequester IO[Read](kept): read(x)
  requireSamples(x, "a file after a failed replacement")

proc run() {.raises.} =
  var id = uint64(getpid())

  broadcast(id)
  references = paramCount() > 0
  directory = if references: paramStr(1) else: "/tmp/remix-fieldio-" & $id
  if worldRank() == 0: createDir(path(directory))
  isolate()
  for turn in 0..<min(worldSize(), 2):
    # The files of the last turn stay for check-files.py.
    interleaved = turn == 0 and worldSize() > 1
    allTypes()
    severalFields()
    gaugeFormats()
    failures()
  isolate()
  if worldRank() == 0 and not references: removeDir(path(directory))

remix.init()
try: run()
except: panic("field I/O failed: " & exc.msg & "\n")
remix.finalize()
