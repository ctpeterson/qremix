#[
file: src/qremix/base/profile.nim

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

## Host-side timing with a monotonic clock. A tic starts a lexical scope.
## Each toc records an interval since the preceding tic or toc, and an optional
## FLOP count. Nested scopes keep their full path in the per-thread profile.

import qremix/backend/session

import std/monotimes

type
  TicType* = distinct int64
    ## A moment on the monotonic clock, in nanoseconds

type
  PerfInfo* = object
    ## Intervals measured under one label: how many, their FLOPs and seconds
    count*: int
    flops*, secs*: float64

  TimerEntry = object
    path, label: string
    stats: PerfInfo

  Timer = object
    start, last: TicType
    parent: string

type Usage {.importc: "struct rusage", header: "<sys/resource.h>".} = object
  ru_maxrss: clong

var
  records {.threadvar.}: seq[TimerEntry]
  currentPath {.threadvar.}: string
  frozen {.threadvar.}: bool

let ownUsage {.importc: "RUSAGE_SELF", header: "<sys/resource.h>",
               nodecl.}: cint

proc getUsage(
  who: cint;
  usage: ptr Usage
): cint {.importc: "getrusage", header: "<sys/resource.h>".}

proc maxRssMiB*(): float64 {.raises.} =
  ## Peak resident memory for the calling process, in mebibytes.
  # macOS counts bytes, and other systems kibibytes.
  let unit = if defined(macosx): 1048576.0 else: 1024.0
  var usage = default(Usage)
  if getUsage(ownUsage, addr usage) != 0: raise IOError
  float64(usage.ru_maxrss)/unit

proc getTics*(): TicType = TicType(getMonoTime().ticks)
func nsec*(t: TicType): int64 = int64(t)
func seconds*(t: TicType): float64 = float64(t.nsec)*1e-9
func `-`*(x, y: TicType): TicType = TicType(x.nsec - y.nsec)
func ticDiffSecs*(x, y: TicType): float64 = seconds(x - y)

proc clear*(stats: var PerfInfo) = stats = default(PerfInfo)

proc `+=`*(a: var PerfInfo; b: PerfInfo) =
  a.count += b.count
  a.flops += b.flops
  a.secs += b.secs

func `$`*(p: PerfInfo): string =
  result = $p.count & " calls, " & $p.secs & " s, " & $p.flops & " FLOPs"
  if p.secs > 0 and p.flops != 0:
    result &= ", " & $(1e-9*p.flops/p.secs) & " GFLOP/s"

func labelOrLocation(s, filename: string; line: int): string =
  if s.len != 0: s else: filename & ":" & $line

func childPath(parent, label: string): string =
  if parent.len == 0: label else: parent & "/" & label

proc startTimer(label: string): Timer =
  let now = getTics()
  result = Timer(start: now, last: now, parent: currentPath)
  currentPath = childPath(currentPath, label)

proc mark(t: var Timer; label: string; flops: float64) =
  let
    now = getTics()
    elapsed = ticDiffSecs(now, t.last)
  t.last = now
  if frozen: return

  let
    path = childPath(currentPath, label)
    interval = PerfInfo(count: 1, secs: elapsed, flops: flops)
  for i in 0..<records.len:
    if records[i].path == path and records[i].label == label:
      records[i].stats += interval
      return
  records.add(TimerEntry(path: path, label: label, stats: interval))

proc endTimer(t: Timer) = currentPath = t.parent

template tic*(s = "") {.untyped.} =
  ## The timer state belongs to this lexical block; leaving the block restores
  ## its parent even on return or when the block raises an error.
  let remixTicSite = instantiationInfo()
  var localTimer {.inject.} =
    startTimer(labelOrLocation(s, remixTicSite.filename, remixTicSite.line))
  defer: endTimer(localTimer)

template toc*(s = ""; flops: SomeNumber = 0) {.untyped.} =
  ## Record the time since the last tic or toc of this block under the label,
  ## or the file and line, with a count of FLOPs if there is one.
  let remixTocSite = instantiationInfo()
  mark(localTimer, labelOrLocation(s, remixTocSite.filename, remixTocSite.line),
       float64(flops))

template getElapsedTime*(): float64 {.untyped.} =
  ## Seconds since the tic of this block
  ticDiffSecs(getTics(), localTimer.start)

# While timers are frozen on a thread, tocs there record nothing.
proc freezeTimers*() = frozen = true
proc thawTimers*() = frozen = false
proc timersFrozen*(): bool = frozen

proc resetTimers*() =
  ## Discard accumulated measurements on this host thread.
  records.setLen(0)

proc timerStats*(label: string): PerfInfo =
  ## Combine intervals with this label across all nested timer scopes.
  result = default(PerfInfo)
  for entry in records:
    if entry.label == label: result += entry.stats

proc timerReport*(): string =
  ## What this thread has measured, one line for each path of labels
  result = "Timers:"
  for entry in records: result &= "\n  " & entry.path & ": " & $entry.stats

proc printTimers*() =
  ## Print timerReport on the master rank.
  print timerReport()

proc printHotspots*() =
  ## Group by interval label and print the most expensive labels first.
  var totals: seq[TimerEntry] = @[]
  for entry in records:
    var found = false
    for i in 0..<totals.len:
      if totals[i].label == entry.label:
        totals[i].stats += entry.stats
        found = true
        break
    if not found: totals.add(entry)

  print "Hotspots:"
  for i in 0..<totals.len:
    var largest = i
    for j in i + 1..<totals.len:
      if totals[j].stats.secs > totals[largest].stats.secs: largest = j
    if largest != i: swap(totals[i], totals[largest])
    print "  ", totals[i].label, ": ", $totals[i].stats

proc printProf*(def = 0) =
  ## Print the hotspots if def is 1, or else every timer.
  if def == 1: printHotspots()
  else: printTimers()
