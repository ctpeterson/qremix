#[
file: tests/field/tcopies.nim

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

## Copies of fields: `{.copy.}` declares new fields with the values of
## others, and `:=` copies values into a field that keeps its storage.

import qremix

proc distance[T](a, b: Field[T]): float64 =
  ## |a - b|²
  result = 0.0
  within Accelerator: result = norm2(a - b)

proc doubled(u: Field[Real[D]]): float64 =
  ## |2 u|², from a copy that lives only in this procedure
  var twice {.copy.} = u
  within Accelerator:
    twice *= 2.0
    result = norm2(twice)

proc checkCopies() =
  let l = newLattice([8, 8, 8, 8])
  var
    rng = l.newRNGField(Philox4x64, 11'u64)
    u = l.newField(Real[D])
    total = 0.0
  rng.gaussian(u)
  within Accelerator: total = norm2(u)

  let original {.copy.} = u
  var trial {.copy.} = u
  require(distance(trial, u) == 0.0, "a copy has the values of its source")
  within Accelerator: trial *= 2.0
  require(distance(u, original) == 0.0, "changing a copy changed its source")
  require(distance(trial, u) > 0.0, "a copy did not change")
  require(doubled(u) == 4.0*total, "a copy in a procedure")

  # The copy keeps the values u had, and := puts them back.
  within Accelerator: u *= 3.0
  require(distance(u, original) > 0.0, "a copy changed with its source")
  u := original
  require(distance(u, original) == 0.0, ":= outside a context")
  within Accelerator:
    u *= 2.0
    u := original
  require(distance(u, original) == 0.0, ":= inside a context")

  # Copies have storage of their own.
  within Accelerator: u *= 5.0
  var check = 0.0
  within Accelerator: check = norm2(original)
  require(check == total, "a copy shares storage with its source")

proc checkKinds() =
  let half = newLattice([8*worldSize(), 8, 8, 8]).newCheckerboardLattice()
  var
    rng = half.newRNGField(Philox4x64, 12'u64, Odd)
    x = half.newField(Vector[Complex[D], nc], layout = Lexicographic)
  x.setParity(Odd)
  rng.gaussian(x)

  let y {.copy.} = x
  require(y.parity == Odd, "a copy keeps the parity of its source")
  within Host:
    let
      a = x.view(Read)
      b = y.view(Read)

    for n in half.sites(Dense):
      for i in 0..<3:
        require(a[n][i] == b[n][i], "a copy of a lexicographic field")

remix.init()
checkCopies()
checkKinds()
remix.finalize()
