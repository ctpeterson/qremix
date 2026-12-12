#[
file: tests/base/tparams.nim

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

## The stateful interface reads independent configurations without touching
## the process options. Run the standalone program with -h for its CLI.

import qremix/base/params
import qremix/base/xml
import qremix/comms/communicator

import std/files
import std/paths
import std/strutils
import std/syncio

type Precision = enum single, double

type Options = object
  steps: int

proc getpid(): cint {.importc: "getpid", header: "<unistd.h>".}

template check(condition: bool; message: static[string]) =
  if not condition: panic(message)

template invalid(body: untyped) {.untyped.} =
  block:
    var rejected = false
    try: body
    except ErrorCode as code: rejected = code == ValueError
    check(rejected, "invalid setting was accepted")

proc checkParameters*() {.raises.} =
  ## Round-trip settings through Parameters objects, parameter files and XML
  ## input, and check that invalid input is rejected without changing them.
  let
    filename = "/tmp/remix-params-" & $getpid()
    special = "  a#b\t\n\r\"\\ "
  var
    p = default(Parameters)
    other = default(Parameters)

  writeFile(filename, "i 23 # comment\nprec double\n")
  defer: removeFile(path(filename))
  p.parseArguments(["arg", "-i:9", "-loadParams:" & filename, "-seq:1,2 4",
                    "-verbose", "-scale:0.125", "-name:" & special, "-unused"])
  check(p.getParam("i", 0) == 23, "file precedence")
  check(p.getParam("seq", @[0]) == @[1, 2, 4], "typed vector")
  check(p.getParam("prec", single) == double, "typed enum")
  check(p.getParam("verbose", false), "boolean flag")
  check(p.getParam("scale", 1'f32) == 0.125'f32, "typed float")
  check(p.getParam("limit", 255'u8) == 255'u8, "unsigned default")
  check(p.getParam("name", "") == special, "string setting")
  check(p.getParam("empty", "") == "", "empty setting")
  check(p.paramReport(true).contains("Unknown argument 'unused'"), "report")
  p.saveParams(filename)

  other.parseArguments(["-loadParams:" & filename, "-i:-8"])
  check(other.getParam("i", 0) == -8, "command line precedence")
  check(other.getParam("name", "") == special, "saved string")
  check(other.getParam("empty", "nonempty") == "", "saved empty string")
  check(other.getParam("limit", 0'u8) == 255'u8, "saved unsigned integer")
  check(other.getParam("seq", @[0]) == @[1, 2, 4], "saved vector")
  other.parseArguments(["-size:256", "-count:1x", "-on:maybe", "-bad:other"])
  invalid: discard other.getParam("size", 0'u8)
  invalid: discard other.getParam("count", 0)
  invalid: discard other.getParam("on", true)
  invalid: discard other.getParam("bad", single)
  writeFile(filename, "i 99\ninvalid \"unterminated")
  invalid: other.parseArguments(["-i:42", "-loadParams:" & filename])
  check(other.getParam("i", 0) == -8, "failed argument batch changed settings")
  invalid: other.loadParams(filename)
  check(other.getParam("i", 0) == -8, "failed file load changed settings")

  writeFile(filename, "<job><solve method='cg'><steps>23</steps>" &
            "<ids>1 3 5</ids><title>A&amp;B</title></solve></job>")
  letXml filename:
    solve:
      steps = 5
      ids = @[0]
      methodName = attr("method", "gmres")
      absent = true
  check(steps == 23 and ids == @[1, 3, 5], "XML options")
  check(methodName == "cg" and absent, "XML attributes and defaults")
  let xml = loadXml(filename)
  check(xml.rootName == "job", "root element")
  check(xml.xmlParam(["solve", "title"], "") == "A&B", "XML entity")
  check(xml.xmlAttr(["solve"], "other", 6) == 6, "missing attribute")
  invalid: discard parseXmlInput("<a><b></a>")
  invalid: discard parseXmlInput("<a/><b/>")
  invalid: discard parseXmlInput("<a n='1' n='2'/>")

proc positive(value: int32): bool = value > 0

proc checkProcessParameters*() =
  ## Read the process options and print them. -h prints the help and exits;
  ## -saveParams writes the options to a file.
  var
    options = Options(steps: 1)
    changed = false

  installStandardParams()
  letParam:
    i = 0
    f = 0.0
    repeats: int32 = 1
  assertParam(repeats, positive)
  CLIset(options, steps, "job"): changed = true
  check(changed == (options.steps != 1), "member change callback")
  processHelpParam()
  print "i=", i, " f=", f, " repeats=", repeats, " jobsteps=", options.steps
  processSaveParams()

when isMainModule:
  remix.init()
  try:
    checkParameters()
    checkProcessParameters()
  except: panic("parameter round trip failed")
  remix.finalize()
