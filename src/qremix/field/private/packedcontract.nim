#[
file: src/qremix/field/private/packedcontract.nim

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

## Internal contiguous-lane kernel for two fully evaluated packed matrices.
## The caller supplies distinct output storage. Both inputs may be the same.

import qremix/field/tensors/half

func contractPacked*[Site, Left, Right; L, N: static[int]](
  outp: var Site;
  a: ptr Left;
  b: ptr Right
) {.untyped.} =
  ## outp = a*b, for N by N matrices of packed complex numbers of L lanes.
  ## The products and sums come in the order of `*`, so that both round alike.
  for i in 0..<N:
    for j in 0..<N:
      for lane in 0..<L:
        let
          ar = a[].data[i][0].re.data[lane]
          ai = a[].data[i][0].im.data[lane]
          br = b[].data[0][j].re.data[lane]
          bi = b[].data[0][j].im.data[lane]

        var
          re = ar*br
          im = ar*bi
        re = re - ai*bi
        im = im + ai*br
        outp.data[i][j].re.data[lane] = re
        outp.data[i][j].im.data[lane] = im
      for k in 1..<N:
        for lane in 0..<L:
          let
            ar = a[].data[i][k].re.data[lane]
            ai = a[].data[i][k].im.data[lane]
            br = b[].data[k][j].re.data[lane]
            bi = b[].data[k][j].im.data[lane]

          var
            re = outp.data[i][j].re.data[lane]
            im = outp.data[i][j].im.data[lane]
          re = re + ar*br
          re = re - ai*bi
          im = im + ar*bi
          im = im + ai*br
          outp.data[i][j].re.data[lane] = re
          outp.data[i][j].im.data[lane] = im
