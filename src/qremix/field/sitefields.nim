#[
file: src/qremix/field/sitefields.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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

## Common QrEmiX fields expressed as ordinary nested mathematical tensors.

import qremix/backend/execution

type
  SpinorSite*[P, spins: static[int]] = Vector[Vector[Complex[P], nc], spins]
    ## A color vector for each spin, at precision P

proc DiracFermion*(l: Lattice[RemixLanes]): Field[SpinorSite[D, 4]] =
  ## A new packed field of four-spin spinors at double precision
  l.newField(SpinorSite[D, 4])

proc HalfFermion*(l: Lattice[RemixLanes]): Field[SpinorSite[D, 2]] =
  ## A new packed field of two-spin spinors at double precision
  l.newField(SpinorSite[D, 2])

proc ColorVector*(l: Lattice[RemixLanes]): Field[Vector[Complex[D], nc]] =
  ## A new packed field of color vectors at double precision
  l.newField(Vector[Complex[D], nc])

proc ColorMatrix*(l: Lattice[RemixLanes]): Field[Matrix[Complex[D], nc]] =
  ## A new packed field of color matrices at double precision
  l.newField(Matrix[Complex[D], nc])
