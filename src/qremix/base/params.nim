#[
file: src/qremix/base/params.nim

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
  ## Read -name:value options in order, so later ones override earlier ones.
  ## -loadParams:file, or loadOption in place of loadParams, reads a file of
  ## options at its place. Other arguments are skipped.
  var options = default(Parameters)
  for opt in args:
    if opt.len < 2 or opt[0] != '-': continue
    let
      colon = opt.find(':')
      key = if colon < 0: opt[1..<opt.len] else: opt[1..<colon]
      value = if colon < 0: "" else: opt[colon + 1..<opt.len]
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
  ## The options that the program has read, with their values and comments,
  ## and with warnUnknown also those that it has not.
  result = "Params:"
  for option in p.entries:
    if option.used:
      result &= "\n  " & option.name & ": " & option.current
      if option.help.len > 0: result &= "  " & option.help
    elif warnUnknown:
      result &= "\n  Unknown argument '" & option.name & "' from " &
                option.source

proc paramHelp*(p: Parameters; key = ""): string =
  ## The options that the program has read, as -name:value with their
  ## comments: all of them, or only key.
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

# The options of the process, read from the command line on first use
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
  ## The process's option key as a value of the type of d, or d if it is not
  ## given, with c to describe it. The first call reads the command line. An
  ## invalid value ends the program.
  initialize()
  try: result = processParameters.getParam(key, d, c)
  except: quit("Invalid value for parameter '" & key & "'", 1)

template optionBindings(
  library: typedesc;
  body: untyped
) {.plugin: "deps/parambindings".}

template letParam*(body: untyped) {.untyped.} =
  ## A let for each assignment, from the process's options:
  ##
  ##   letParam:
  ##     beta = 6.0
  ##     steps: int32 = 8
  ##
  ## The value assigned is the default. With a type, the option's value is
  ## converted to it.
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
  ## paramHelp of the process's options
  initialize()
  processParameters.paramHelp(key)

proc paramReport*(warnUnknown = false): string =
  ## paramReport of the process's options
  initialize()
  processParameters.paramReport(warnUnknown)

proc printParams*(warnUnknown = false) =
  ## Print the report of the process's options on the master rank.
  print paramReport(warnUnknown)

proc writeParamFile*(filename: string) {.raises.} =
  ## Save the process's options to the file, from the master rank.
  initialize()
  if worldRank() == 0: processParameters.saveParams(filename)

template assertParam*(value, predicate: untyped) {.untyped.} =
  ## End the program with the help for value unless predicate(value) holds.
  if not predicate(value):
    quit("Invalid parameter " & astToStr(value) & "\n" &
         paramHelp(astToStr(value)), 1)

proc configureMember[T](value: var T; prefix, name: string): bool {.untyped.} =
  let updated = setParam(prefix & name, value)
  result = updated != value
  if result: value = updated

template memberBinding(
  library: typedesc;
  target: untyped,
  member: untyped,
  prefix: untyped,
  body: untyped
) {.plugin: "deps/parambindings".}

template CLIset*(
  target: untyped,
  member: untyped;
  prefix: string;
  onChange: untyped
) {.untyped.} =
  ## Read an object's member using its name, optionally with a common prefix.
  ## onChange runs if the option changed the member.
  memberBinding(Parameters, target, member, prefix, onChange)

template CLIset*(target, member: untyped; prefix = "") {.untyped.} =
  CLIset(target, member, prefix): discard

proc installLoadParams*(p = "loadParams") =
  ## Name the option that reads a file of options, before the first lookup.
  if processInitialized and p != loadName:
    quit("Install the QrEmiX load option before the first parameter lookup", 1)
  loadName = p

proc installHelpParam*(p = "h") =
  ## Read the option that asks for help. processHelpParam acts on it.
  helpRequested = boolParam(p, false, "Print the help message")

proc installSaveParams*(p = "saveParams") =
  ## Read the option that names a file to save the options in.
  ## processSaveParams acts on it.
  saveName = strParam(p, "", "Save effective parameters to a file")

proc installStandardParams*() =
  ## Install the load, save and help options.
  installLoadParams()
  installSaveParams()
  installHelpParam()

proc processHelpParam*() =
  ## If help was asked for, print it, finalize remix and end the program.
  if helpRequested:
    print paramHelp()
    remix.finalize()
    quit(0)

proc processSaveParams*() =
  ## If a file was named, save the options that the program has read in it.
  if saveName.len > 0:
    try: writeParamFile(saveName)
    except: quit("Cannot save QrEmiX parameters to '" & saveName & "'", 1)
