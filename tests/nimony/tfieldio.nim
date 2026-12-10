#[
file: tests/nimony/tfieldio.nim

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

## Independent scalar coordinate formulas check the MPI-IO subarrays. Pass a
## scratch directory to retain files for an external NumPy comparison.

import qremix/comms/communicator
import qremix/backend/execution
import qremix/io/fieldio

import std/cmdline
import std/dirs
import std/paths
import std/syncio

proc getpid(): cint {.importc: "getpid", header: "<unistd.h>".}

func sample(c, x, y, z: int): float64 =
  float64(1000*c + 20*x - 3*y) + float64(z)/8.0

proc run() {.raises.} =
  remixInit()
  let
    ranks = worldSize()
    localRank = worldRank()
  var id = uint64(getpid())

  broadcast(id)
  let
    external = paramCount() > 0
    dir = if external: paramStr(1) else: "/tmp/remix-fieldio-" & $id
    shape = "[2,8," & $(4*ranks) & ",3]"
    scalarShape = "[8," & $(4*ranks) & ",3]"
    spec =
      "{\"arrays\":{\"data\":{\"file\":\"fields.bin\",\"dtype\":\"float32\",\"shape\":" &
      shape &
      ",\"order\":\"C\",\"byte_order\":\"little\"},\"mask\":{\"file\":\"mask.bin\",\"dtype\":\"uint8\",\"shape\":" &
      scalarShape & ",\"order\":\"C\",\"byte_order\":\"little\"}}}"

  if localRank == 0:
    createDir(path(dir))
    writeFile(dir & "/manifest.json", spec)
  barrier()
  let
    manifest = readManifest(dir)
    arrays = member(manifest, "arrays")
    data = member(arrays, "data")
    maskSpec = member(arrays, "mask")
    l = newLattice(
      [8, 4*ranks, 3],
      mpi = [1, ranks, 1],
      simd = [RemixLanes, 1, 1]
    )
  var fs = [l.newField(Real[D]), l.newField(Real[D], layout = Lexicographic)]

  for c in 0..<fs.len:
    within Host:
      var v = fs[c].view(WriteDiscard)

      for n in l.sites(Dense):
        let x = l.globalCoords(n.slot, UnsetParity)

        v[n] = real[D](sample(c, x[0], x[1], x[2]))
  saveFields(fs, dir, data)
  if localRank == 0:
    let payload = readArray[float64](dir, data)
    var
      mask = newSeq[uint8](8*4*ranks*3)
      i = 0

    for c in 0..1:
      for x in 0..<8:
        for y in 0..<4*ranks:
          for z in 0..<3:
            require(
              payload[i] == sample(c, x, y, z),
              "file C-order or channel error"
            )
            if c == 0: mask[i] = if (x + 2*y + z) mod 5 == 0: 255'u8 else: 0'u8
            inc i
    writeArray(dir, maskSpec, mask)
  barrier()
  let mask = readMask(l, dir, maskSpec)
  var back = [l.newField(float32, layout = Lexicographic), l.newField(float32)]

  loadFields(back, dir, data)
  within Host:
    let
      v = mask.view(Read)
      a = back[0].view(Read)
      b = back[1].view(Read)

    for n in l.sites(Dense):
      let
        x = l.globalCoords(n.slot, UnsetParity)
        expected = if (x[0] + 2*x[1] + x[2]) mod 5 == 0: 1.0 else: 0.0

      require(v[n].toDouble == expected, "mask mismatch")
      require(float64(a[n]) == sample(0, x[0], x[1], x[2]), "read channel zero")
      require(float64(b[n]) == sample(1, x[0], x[1], x[2]), "read channel one")
  # The metadata can be rejected before changing the destination. All ranks
  # then proceed with another collective on the same live communicator.
  var badLength = false

  try: readField(fs[0], dir & "/mask.bin", dtFloat64)
  except ErrorCode as code: badLength = code == ValueError
  require(badLength, "wrong payload size must report ValueError")
  var missing = false

  try: readField(fs[0], dir & "/absent.bin", dtFloat32)
  except ErrorCode as code: missing = code == IOError
  require(missing, "missing field file must report IOError")
  writeField(fs[1], dir & "/nested/one.bin", dtFloat64)
  readField(fs[0], dir & "/nested/one.bin", dtFloat64)
  within Host:
    let v = fs[0].view(Read)

    for n in l.sites(Dense):
      let x = l.globalCoords(n.slot, UnsetParity)

      require(
        v[n].toDouble == sample(1, x[0], x[1], x[2]),
        "single field round trip"
      )
  barrier()
  if localRank == 0:
    if not external: removeDir(path(dir))
    echo "checked collective array I/O on ", ranks, " rank(s)"
  remixFinalize()
try: run()
except: panic("field I/O test failed\n")
