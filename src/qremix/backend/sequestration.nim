#[
file: src/qremix/backend/sequestration.nim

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

## Extend sequestration with beginSequestration(kind) and
## endSequestration(state). Compound scopes unwind in reverse order. A kind
## may add completeSequestration(state), which runs before the end of a scope
## whose body was not left early.

template completeSequestration*[T](state: T) {.untyped.} =
  ## Nothing, for a kind that does not add its own.
  discard

template sequester*(kind, body: untyped): untyped {.untyped.} =
  ## Run the body in a scope of the kind. Its end runs however the body is
  ## left, and completeSequestration runs first if the body finished.
  block:
    var state = beginSequestration(kind)
    try:
      body
      completeSequestration(state)
    finally: endSequestration(state)

template sequester*(first, second, body: untyped): untyped {.untyped.} =
  ## Run the body in a scope of the second kind within one of the first.
  sequester first:
    sequester second: body
