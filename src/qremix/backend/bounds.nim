#[
file: src/qremix/backend/bounds.nim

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

## Checks inside kernels. One that fails stops the kernel, and a device
## reports that when its context waits. Nimony's own runtime checks print a
## message, so the link driver puts the checks below in their place on a
## device.

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

func trap() {.importc: "__builtin_trap", nodecl.}

func componentIndex*(i, upper: int): int {.acceleratorInline.} =
  ## An index that has to be within 0..upper. This is not checked in programs
  ## built with -d:danger or -d:remixUnchecked.
  when not (defined(danger) or defined(remixUnchecked)):
    if i < 0 or i > upper: trap()
  i

proc shadowAccess*(
  flags: pointer;
  offset: int,
  bytes: int,
  leaf: int,
  lanes: int,
  lane: int;
  writing: bool
) {.acceleratorInline.} =
  ## Record that bytes of a site are written, or check that they have been.
  ## The site is one lane of a packed word unless `lane` is negative.
  if cast[uint](flags) == 0: return
  let
    map = cast[ptr UncheckedArray[bool]](flags)
    stride = if lane < 0: 1 else: lanes
    first = offset + (if lane < 0: 0 else: lane*leaf)
  for c in 0..<bytes div leaf:
    for b in 0..<leaf:
      let at = first + c*leaf*stride + b
      if writing: map[at] = true
      elif not map[at]: trap()

func nimIcheckB(i, b: int): int {.exportc: "remix_nimIcheckB".} =
  componentIndex(i, b)

func nimIcheckAB(i, a, b: int): int {.exportc: "remix_nimIcheckAB".} =
  if i < a or i > b: trap()
  i - a

func nimUcheckB(i, b: uint): uint {.exportc: "remix_nimUcheckB".} =
  if i > b: trap()
  i

func nimUcheckAB(i, a, b: uint): uint {.exportc: "remix_nimUcheckAB".} =
  if i - a > b: trap()
  i - a

func nimCheckDiv(d: int64): int64 {.exportc: "remix_nimCheckDiv".} =
  if d == 0: trap()
  d
