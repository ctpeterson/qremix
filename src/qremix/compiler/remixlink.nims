# file: src/qremix/compiler/remixlink.nims
#
# The MIT License (MIT)
#
# Copyright (c) 2026 Curtis Taylor Peterson
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# The link driver reads Nimony's intermediate code with Nimony's own modules.
import std/os
import std/strutils

let nimony = getEnv("NIMONY_ROOT", findExe("nimony").parentDir.parentDir)

if not dirExists(nimony / "src/lengc"):
  quit "Put Nimony's bin directory on PATH, or set NIMONY_ROOT to its " &
    "source tree."

switch("path", nimony / "src/lib")
switch("path", nimony / "src/lengc")
switch("define", "nimonyBin=" & nimony / "bin")
switch("hints", "off")
switch("warnings", "off")

# Built, like the programs, with the C compiler that CC names, or else clang
let cc = getEnv("CC", "clang")
let family = if "clang" in gorgeEx(cc & " --version").output: "clang"
             else: "gcc"
switch("cc", family)
put(family & ".exe", cc)
put(family & ".linkerexe", cc)
