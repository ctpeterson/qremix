#[
file: src/qremix/field.nim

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

## Lattice fields, site types, groups, arithmetic, reductions, transfers, and
## the smooth procedures that differentiate them.

import qremix/field/expressions
import qremix/field/reductions
import qremix/field/transfers
import qremix/field/slices
import qremix/field/sitefields
import qremix/field/smooth
import qremix/field/blocks
import qremix/field/groups
import qremix/field/linearops
import qremix/field/linearization
import qremix/field/lifting
import qremix/field/higherfunctors
import qremix/field/analysisfunctors
import qremix/field/executionfunctors
import qremix/field/geometryfunctors

export sitefields, smooth, blocks, groups, linearops
export expressions, reductions, transfers, slices
export linearization, higherfunctors, analysisfunctors, executionfunctors
export geometryfunctors, lifting
