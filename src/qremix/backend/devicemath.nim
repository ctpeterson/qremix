#[
file: src/qremix/backend/devicemath.nim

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

## Floating-point primitives mapped to the host and device math libraries.

{.passL: "-lm".}

func deviceSqrt*(
  x: float64
): float64 {.importc: "remix_math_sqrt", header: "${path}/remix_math.h".}

func deviceLog*(
  x: float64
): float64 {.importc: "remix_math_log", header: "${path}/remix_math.h".}

func deviceCos*(
  x: float64
): float64 {.importc: "remix_math_cos", header: "${path}/remix_math.h".}

func deviceLog1p*(
  x: float64
): float64 {.importc: "remix_math_log1p", header: "${path}/remix_math.h".}

func deviceSin*(
  x: float64
): float64 {.importc: "remix_math_sin", header: "${path}/remix_math.h".}

func deviceErfc*(
  x: float64
): float64 {.importc: "remix_math_erfc", header: "${path}/remix_math.h".}

func deviceExp*(
  x: float64
): float64 {.importc: "remix_math_exp", header: "${path}/remix_math.h".}

func deviceNextAfter*(
  x: float64,
  toward: float64
): float64 {.importc: "remix_math_nextafter", header: "${path}/remix_math.h".}

func deviceExpm1*(
  x: float64
): float64 {.importc: "remix_math_expm1", header: "${path}/remix_math.h".}

func deviceAcos*(
  x: float64
): float64 {.importc: "remix_math_acos", header: "${path}/remix_math.h".}

func deviceTanh*(
  x: float64
): float64 {.importc: "remix_math_tanh", header: "${path}/remix_math.h".}

func deviceAtan*(
  x: float64
): float64 {.importc: "remix_math_atan", header: "${path}/remix_math.h".}

func deviceAtan2*(
  y: float64,
  x: float64
): float64 {.importc: "remix_math_atan2", header: "${path}/remix_math.h".}

func deviceTrunc*(
  x: float64
): float64 {.importc: "remix_math_trunc", header: "${path}/remix_math.h".}

func deviceCopySign*(
  x: float64,
  sign: float64
): float64 {.importc: "remix_math_copysign", header: "${path}/remix_math.h".}

func deviceIlogb*(
  x: float64
): int32 {.importc: "remix_math_ilogb", header: "${path}/remix_math.h".}

func deviceScalbn*(
  x: float64;
  exponent: int32
): float64 {.importc: "remix_math_scalbn", header: "${path}/remix_math.h".}
