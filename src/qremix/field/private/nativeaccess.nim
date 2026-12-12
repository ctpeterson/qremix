#[
file: src/qremix/field/private/nativeaccess.nim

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

## Internal entry point for completed native operations on a checked view.

import qremix/backend/execution
import qremix/backend/sitemoves
import accesskey

export sitemoves

proc viewBuffer*[T, M](v: FieldView[T, M]): pointer {.untyped.} =
  ## The storage of a view, which a native operation reads or writes whole
  nativeViewBuffer(v, NativeAccessKey())

proc sitesOf*[T, M](f: Field[T]; v: FieldView[T, M]): SitePlaces {.untyped.} =
  ## Where the sites of a field's view are
  places(viewBuffer(v), f.fieldLayout == AoSoA)

proc shapeOf*[T](f: Field[T]): SiteShape {.untyped.} =
  ## The bytes of a site of f, and of each of its numeric components
  SiteShape(bytes: sizeof(T), leaf: componentBytes(f))
