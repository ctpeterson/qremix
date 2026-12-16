#[
file: tests/backend/tmemory.nim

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

## Exercise the reuse of device memory and the moves of fields off a device that
## is full. The suite also runs this with other values of REMIX_DEVICE_MEMORY.

import qremix
import qremix/backend/target

proc measure(x: Field[Real[D]]): float64 =
  ## With a field that the device has only for a moment
  within Accelerator:
    let y = 2.0*x
    result = norm2(y)

proc testReuse() =
  ## Repeating an operation asks the driver for no more memory.
  let grid = newLattice([16, 8])
  var x = grid.newField(Real[D])

  x.fill(makeReal[D](2.0))

  let
    norm = measure(x)
    first = deviceMemory()

  for i in 0..<10: require(measure(x) == norm, "norm changed on reuse")

  let last = deviceMemory()

  require(last.used == first.used, "an operation kept device memory")
  require(last.peak == first.peak, "an operation needed more device memory")
  # Without room for spare blocks every allocation goes to the driver.
  if remixBackend != "cpu" and last.limit > last.peak + last.spare:
    require(
      last.requests - first.requests == last.reused - first.reused,
      "a repeated operation allocated device memory"
    )
    require(last.reused > first.reused, "device memory was not reused")
    require(last.used >= grid.localSites*sizeof(Real[D]), "unaccounted field")

proc testRelease() =
  ## A destroyed field returns its memory.
  let
    grid = newLattice([16, 8])
    before = deviceMemory()

  block:
    var x = grid.newField(Real[D])
    x.fill(makeReal[D](1.0))

  let after = deviceMemory()

  require(after.used <= before.used, "a destroyed field kept device memory")
  require(after.spare <= after.peak, "more spare memory than the peak use")

proc testPressure() =
  ## Fields keep their values when they do not all fit on the device.
  const count = 8
  let
    grid = newLattice([64, 32])
    size = grid.localSites*sizeof(Real[D])
    before = deviceMemory()
  var fields: seq[Field[Real[D]]] = @[]

  for i in 0..<count:
    var f = grid.newField(Real[D])
    within Accelerator:
      var v = f.view(WriteDiscard)
      parallel for n in grid.sites(Dense):
        v[n] = makeReal[D](grid.globalLinear(n, UnsetParity) + i)
    fields.add(ensureMove f)

  for epoch in 0..<3:
    for i in 0..<count:
      # Each pair includes one field that has rested as long as it can.
      let j = (i + 1) mod count
      var total = grid.newField(Real[D])
      within Accelerator: total = fields[i] + fields[j]
      within Host:
        let v = total.view(Read)
        for n in grid.sites(Dense):
          let x = 2*grid.globalLinear(n, UnsetParity) + i + j
          require(v[n] == makeReal[D](x), "a field changed as it moved")

  let after = deviceMemory()

  if remixBackend != "cpu":
    require(after.used + after.spare <= after.limit, "over the memory limit")
    if after.limit < count*size:
      require(after.evictions > before.evictions, "no field left the device")
    elif before.used + before.spare + 4*count*size < after.limit:
      require(after.evictions == before.evictions, "a field left needlessly")

proc testHalo() =
  ## Moving a field does not make its halo stale.
  let
    grid = newLattice([64, 32])
    width = grid.geometry.globalDims[0]
    stencil = grid.newStencil()
    east = stencil.add([1, 0])
  var
    x = grid.newField(Real[D])
    y = grid.newField(Real[D])
    other = grid.newField(Real[D])

  within Accelerator:
    var v = x.view(WriteDiscard)
    parallel for n in grid.sites(Dense):
      v[n] = makeReal[D](grid.coordinate(n, 0, UnsetParity))

  sequester Halo(stencil):
    exchange(x)
    for epoch in 0..<3:
      other.fill(makeReal[D](float64(epoch)))
      within Accelerator:
        let
          v = x.view(Read)
          s = stencil.view(Read)
        var w = y.view(WriteDiscard)
        parallel for n in grid.sites(Packed): w[n] = v[n -> s[east]]
      within Host:
        let w = y.view(Read)
        for n in grid.sites(Dense):
          let next = (grid.coordinate(n, 0, UnsetParity) + 1) mod width
          require(w[n] == makeReal[D](next), "wrong halo")

remix.init()
testReuse()
testRelease()
testPressure()
testHalo()
remix.finalize()
