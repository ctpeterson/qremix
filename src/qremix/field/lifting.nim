#[
file: src/qremix/field/lifting.nim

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

## Compile-time lifting into standalone, typed procedures.

import qremix/field/smooth
export smooth
import qremix/field/linearization
export linearization

template remixLift(
  mode: static[string]; routine: untyped
): untyped {.plugin: "../compiler/smoothing".}

template remixBuildLift*(
  mode: static[string]; active: typed; routine, output, inputs: untyped
): untyped {.plugin: "../compiler/smoothing".}

template lift*(f: IdentityFunctor; fn: untyped): untyped {.untyped.} =
  remixLift("identity", fn)

template lift*(f: TangentFunctor; fn: untyped): untyped {.untyped.} =
  remixLift("tangent", fn)

template lift*(f: CotangentFunctor; fn: untyped): untyped {.untyped.} =
  remixLift("cotangent", fn)

template lift*(f: GradientFunctor; fn: untyped): untyped {.untyped.} =
  remixLift("gradient", fn)

template lift*(f: LinearizationFunctor; fn: untyped): untyped {.untyped.} =
  remixLift("Linearization", fn)

template lift*(f: GaussNewtonFunctor; fn: untyped): untyped {.untyped.} =
  remixLift("GaussNewton", fn)

template lift*(f: AdjointLinearization; fn: untyped): untyped {.untyped.} =
  remixLift("AdjointLinearization", fn)
