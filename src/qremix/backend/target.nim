#[
file: src/qremix/backend/target.nim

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

## The build target of a QrEmiX program, chosen on Nimony's command line:
##
##   nimony c -d:remixBackend=hip -d:remixArch=gfx1201 app.nim
##
## Importing this module makes Nimony finish the program with the QrEmiX link
## driver, which adds its device kernels.

const
  remixBackend* {.strdefine.} = "cpu" ## cpu, hip or cuda
  remixArch* {.strdefine.} = "" ## GPU architecture, e.g. gfx1201 or sm_90

when remixBackend != "cpu" and remixBackend != "hip" and
    remixBackend != "cuda":
  {.error: "remixBackend must be cpu, hip or cuda".}

{.bundle("nim c", "../compiler/remixlink.nim").}

# The driver reads its own options from the link flags.
{.passL: "--remixBackend:" & remixBackend.}
when remixArch != "": {.passL: "--remixArch:" & remixArch.}
