#[
file: src/qremix/base/params.nim

The MIT License (MIT)

Copyright (c) 2017 James C. Osborn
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

## Typed run parameters. Command-line options use -name:value; -loadParams:file
## reads settings at that position, so later options override earlier ones.
## Applications may own an independent Parameters or use the process-main
## convenience procedures, which initialize from the command line on first use.

import qremix/base/parametertext
import qremix/comms/communicator

import std/cmdline
import std/strutils
import std/syncio

type
  Parameter = object
    name, supplied, current, help, source: string
    present, used: bool

  Parameters* = object
    entries: seq[Parameter]

func indexOf(p: Parameters; key: string): int =
  for i in 0..<p.entries.len:
    if p.entries[i].name == key: return i
  -1

proc entry(p: var Parameters; key: string): int =
  result = indexOf(p, key)
  if result < 0:
    result = p.entries.len
    p.entries.add(Parameter(name: key))

proc provide(p: var Parameters; key, value, source: string) {.raises.} =
  if key.len == 0 or key.find(Whitespace + {'#', ':', '"'}) >= 0:
    raise ValueError
  let i = entry(p, key)
  p.entries[i].present = true
  p.entries[i].used = false
  p.entries[i].supplied = value
  p.entries[i].source = source

func fileText(s: string): string {.raises.} =
  if s.len == 0 or s[0] != '"':
    let comment = s.find('#')
    return (if comment < 0: s else: s[0..<comment]).strip

  result = ""
  var i = 1
  while i < s.len:
    let ch = s[i]
    inc i
    if ch == '"':
      let tail = s[i..<s.len].strip
      if tail.len > 0 and tail[0] != '#': raise ValueError
      return
    if ch == '\\':
      if i == s.len: raise ValueError
      case s[i]
      of 'n': result.add('\n')
      of 'r': result.add('\r')
      of 't': result.add('\t')
      of '"', '\\': result.add(s[i])
      else: raise ValueError
      inc i
    else: result.add(ch)
  raise ValueError

func quoted(s: string): string =
  result = "\""
  for ch in s:
    case ch
    of '\\', '"':
      result.add('\\')
      result.add(ch)
    of '\n': result.add("\\n")
    of '\r': result.add("\\r")
    of '\t': result.add("\\t")
    else: result.add(ch)
  result.add('"')

proc readOptions(p: var Parameters; filename: string) {.raises.} =
  let contents = readFile(filename)
  for raw in contents.splitLines:
    let line = raw.strip
    if line.len == 0 or line[0] == '#': continue
    let ending = line.find(Whitespace + {'#'})
    if ending < 0: p.provide(line, "", filename)
    else:
      p.provide(line[0..<ending], fileText(line[ending..<line.len].strip),
                filename)

proc apply(p: var Parameters; options: Parameters) =
  for item in options.entries:
    let i = p.entry(item.name)
    p.entries[i] = item

proc loadParams*(p: var Parameters; filename: string) {.raises.} =
  ## Read whitespace-separated keys and values, with # comments. Double quotes
  ## preserve empty strings, whitespace, embedded newlines and literal # signs.
  var options = default(Parameters)
  options.readOptions(filename)
  p.apply(options)

proc parseArguments*(
  p: var Parameters;
  args: openArray[string];
  loadOption = "loadParams"
) {.raises.} =
  var options = default(Parameters)
  for opt in args:
    if opt.len < 2 or opt[0] != '-': continue
    let colon = opt.find(':')
    let key = if colon < 0: opt[1..<opt.len] else: opt[1..<colon]
    let value = if colon < 0: "" else: opt[colon + 1..<opt.len]
    if key == loadOption: options.readOptions(value)
    else: options.provide(key, value, "command line")
  p.apply(options)

proc getParam*[T](
  p: var Parameters;
  key: string;
  defaultValue: T;
  comment = ""
): T {.raises, untyped.} =
  ## Return a typed option and include its actual value in reports and saves.
  let i = entry(p, key)
  result = if p.entries[i].present:
    parseParameter(p.entries[i].supplied, defaultValue)
  else: defaultValue
  p.entries[i].used = true
  p.entries[i].current = parameterText(result)
  p.entries[i].help = comment

proc paramReport*(p: Parameters; warnUnknown = false): string =
  result = "Params:"
  for option in p.entries:
    if option.used:
      result &= "\n  " & option.name & ": " & option.current
      if option.help.len > 0: result &= "  " & option.help
    elif warnUnknown:
      result &= "\n  Unknown argument '" & option.name & "' from " &
                option.source

proc paramHelp*(p: Parameters; key = ""): string =
  result = "Options (-name:value):"
  for option in p.entries:
    if option.used and (key.len == 0 or key == option.name):
      result &= "\n  -" & option.name & ":" & option.current
      if option.help.len > 0: result &= "  " & option.help

proc saveParams*(p: Parameters; filename: string) {.raises.} =
  ## Save the effective values that the application has requested.
  var data = ""
  for option in p.entries:
    if option.used:
      data &= option.name & " " & quoted(option.current) & "\n"
  writeFile(filename, data)

var
  processParameters {.threadvar.}: Parameters
  processInitialized {.threadvar.}: bool
  loadName {.threadvar.}: string
  helpRequested {.threadvar.}: bool
  saveName {.threadvar.}: string

proc initialize() =
  if processInitialized: return
  if loadName.len == 0: loadName = "loadParams"
  var args: seq[string] = @[]
  for i in 1..paramCount(): args.add(paramStr(i))
  try: processParameters.parseArguments(args, loadName)
  except: quit("Cannot load QrEmiX command-line parameters", 1)
  processInitialized = true

proc setParam*[T](key: string; d: T; c = ""): T {.untyped.} =
  initialize()
  try: result = processParameters.getParam(key, d, c)
  except: quit("Invalid value for parameter '" & key & "'", 1)

template optionBindings(library: typedesc; body: untyped)
    {.plugin: "deps/parambindings".}

template letParam*(body: untyped) {.untyped.} =
  optionBindings(Parameters, body)

proc strParam*(s: string; d = ""; c = ""): string = setParam(s, d, c)
proc stringParam*(s: string; d = ""; c = ""): string = setParam(s, d, c)
proc intParam*(s: string; d = 0; c = ""): int = setParam(s, d, c)
proc uintParam*(s: string; d = 0'u; c = ""): uint = setParam(s, d, c)
proc floatParam*(s: string; d = 0.0; c = ""): float64 = setParam(s, d, c)
proc boolParam*(s: string; d = false; c = ""): bool = setParam(s, d, c)
proc intSeqParam*(s: string; d: seq[int] = @[]; c = ""): seq[int] =
  setParam(s, d, c)
proc floatSeqParam*(s: string; d: seq[float64] = @[]; c = ""): seq[float64] =
  setParam(s, d, c)

proc paramHelp*(key = ""): string =
  initialize()
  processParameters.paramHelp(key)

proc echoParamsX*(warnUnknown = false): string =
  initialize()
  processParameters.paramReport(warnUnknown)

proc echoParams*(warnUnknown = false) =
  if worldRank() == 0: echo echoParamsX(warnUnknown)

proc writeParamFile*(filename: string) {.raises.} =
  initialize()
  if worldRank() == 0: processParameters.saveParams(filename)

template assertParam*(value, predicate: untyped) {.untyped.} =
  if not predicate(value):
    quit("Invalid parameter " & astToStr(value) & "\n" &
         paramHelp(astToStr(value)), 1)

proc configureMember[T](
  value: var T;
  prefix, name: string
): bool {.untyped.} =
  let updated = setParam(prefix & name, value)
  result = updated != value
  if result: value = updated

template memberBinding(library: typedesc; target, member, prefix, body: untyped)
    {.plugin: "deps/parambindings".}

template CLIset*(
  target, member: untyped;
  prefix: string;
  onChange: untyped
) {.untyped.} =
  ## Read an object's member using its name, optionally with a common prefix.
  memberBinding(Parameters, target, member, prefix, onChange)

template CLIset*(target, member: untyped; prefix = "") {.untyped.} =
  CLIset(target, member, prefix):
    discard

proc installLoadParams*(p = "loadParams") =
  if processInitialized and p != loadName:
    quit("Install the QrEmiX load option before the first parameter lookup", 1)
  loadName = p

proc installHelpParam*(p = "h") =
  helpRequested = boolParam(p, false, "Print the help message")

proc installSaveParams*(p = "saveParams") =
  saveName = strParam(p, "", "Save effective parameters to a file")

proc installStandardParams*() =
  installLoadParams()
  installSaveParams()
  installHelpParam()

proc processHelpParam*() =
  if helpRequested:
    if worldRank() == 0: echo paramHelp()
    remixFinalize()
    quit(0)

proc processSaveParams*() =
  if saveName.len > 0:
    try: writeParamFile(saveName)
    except: quit("Cannot save QrEmiX parameters to '" & saveName & "'", 1)
