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
## Any module with a native counterpart imports this one, which makes Nimony
## finish the program with the QrEmiX link driver.

const
  remixBackend* {.strdefine.} = "cpu" ## cpu, hip, cuda or sycl
  remixArch* {.strdefine.} = "" ## GPU architecture, e.g. gfx1201 or sm_90

when remixBackend != "cpu" and remixBackend != "hip" and
    remixBackend != "cuda" and remixBackend != "sycl":
  {.error: "remixBackend must be cpu, hip, cuda or sycl".}

{.bundle("nim c", "../compiler/remixlink.nim").}

# The driver reads its own options from the link flags.
{.passL: "--remixBackend:" & remixBackend.}
when remixArch != "": {.passL: "--remixArch:" & remixArch.}
when defined(remixCheckDiscard): {.passL: "--remixCheckDiscard".}

# The driver compiles the native sources. Listing them with their headers
# relinks a program after one of them changes.
{.link: "runtime.cpp".}
{.link: "memory.inc".}
{.link: "remix_device_bounds.hpp".}
{.link: "remix_math.h".}
{.link: "../comms/comms_runtime.cpp".}
{.link: "../comms/comms_kernels.inc".}
{.link: "../field/reduction.inc".}
{.link: "../io/sharedfile.inc".}
{.link: "../io/sitecode.inc".}
{.link: "../io/siteplan.hpp".}
