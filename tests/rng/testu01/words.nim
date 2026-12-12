#[
file: tests/rng/testu01/words.nim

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

## Supply native-endian 32-bit words to TestU01. The site mode interleaves
## persistent field streams in global site order, as in Peter Boyle's Grid
## driver (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/execution
import qremix/comms/communicator
import qremix/rng

import std/cmdline
import std/parseutils
import std/syncio

const Batch = 32768

proc word[R](r: var R): uint32 {.untyped.} =
  # Take equal-sized buckets; reject a partial final bucket. Join two
  # narrow draws so MILC's 24-bit alphabet can reach every 32-bit value.
  const top = uint64(R.high)
  when top == 0xffffffff'u64: uint32(r.next())
  elif top == high(uint64): uint32(r.next() shr 32)
  else:
    const
      base = top + 1
      span = when top < 0xffffffff'u64: base*base else: base
      bucket = span shr 32

    while true:
      var x = uint64(r.next())
      when top < 0xffffffff'u64: x = x*base + uint64(r.next())
      if x < (bucket shl 32): return uint32(x div bucket)

proc output(words: var array[Batch, uint32]) =
  if stdout.writeBuffer(addr words[0], sizeof(words)) != sizeof(words): quit(1)

proc stream[R](kind: typedesc[R]; mode: string; seed: uint64) {.untyped.} =
  var words = default(array[Batch, uint32])

  if mode == "scalar":
    var r = siteStream(R, seed, 0)

    while true:
      for i in 0..<Batch: words[i] = word(r)
      output(words)
  else:
    const sites = 32
    remix.init()
    require(worldSize() == 1, "Crush interleaves one complete lattice")
    let grid = newLattice([sites])

    within Host:
      var
        states = grid.newRNGField(R, seed)
        v = states.view(Write)

      while true:
        for n in grid.sites(Dense):
          var r = value(v[n])

          for i in 0..<Batch div sites: words[i*sites + n.slot] = word(r)
          v[n] = r
        output(words)

if paramCount() != 3: quit("expected engine, scalar|sites, and seed")
let
  engine = paramStr(1)
  mode = paramStr(2)
  seedText = paramStr(3)
var seed = 0'u64
if parseBiggestUInt(seedText, seed) != seedText.len: quit("invalid seed")
if mode != "scalar" and mode != "sites": quit("unknown source")
case engine
of "philox": stream(Philox4x64, mode, seed)
of "threefry": stream(Threefry4x64, mode, seed)
of "milc6": stream(RngMilcV6, mode, seed)
of "fuel": stream(RngFuel, mode, seed)
of "milc7": stream(RngMilcV7, mode, seed)
of "mrg32k3a": stream(MRG32k3a, mode, seed)
of "mt19937": stream(Mt19937, mode, seed)
of "ranlux48": stream(Ranlux48, mode, seed)
of "sitmo": stream(Sitmo, mode, seed)
of "counted-milc": stream(Milc6Generator, mode, seed)
of "counted-mrg": stream(Mrg32k3aGenerator, mode, seed)
of "concat-milc": stream(ConcatGenerator[Milc6Generator], mode, seed)
of "concat-mrg": stream(ConcatGenerator[Mrg32k3aGenerator], mode, seed)
else: quit("unknown generator")
