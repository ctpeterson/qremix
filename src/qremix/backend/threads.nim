#[
file: src/qremix/backend/threads.nim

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

## Loops that share their work among this rank's threads. The loops' bodies
## are plain procedures with a pointer to what they need.
##
## Waking a thread takes longer than most loops, so threads that are done stay
## awake for the next loop for about a millisecond. OpenMP libraries do this
## on some processors but not on others. Two of their settings apply here too:
## OMP_NUM_THREADS, and OMP_PROC_BIND to keep threads on their processors.
##
## These are thread_for in Grid (https://github.com/paboyle/Grid). See
## ATTRIBUTION.md.

import std/atomics
import std/bitops
import std/cpuinfo
import std/envvars
import std/monotimes

const
  Patience = 1 shl 15 ## Looks at a signal before going to sleep
  CrowdedPatience = 1 shl 6 ## The same with more threads than processors
  Courtesy = 16 ## Looks at a signal before others may use the processor
  Absence = 1000 ## Nanoseconds that only another thread's turn takes
  Company = 2 ## Such turns before moving to another processor

type
  Progress* = proc() {.nimcall.}
    ## Called now and then while a loop runs or waits for threads
  RangeBody* = proc(env: pointer; first, past: int) {.cdecl.}
    ## The body of a loop, for the indices first..<past and what it needs

type
  Signal = object
    ## A number that threads wait to see changed. It has cache lines of its
    ## own.
    before: array[16, int64]
    value: uint32
    sleepers: int32
    behind: array[16, int64]

  Team = object
    begun: Signal ## Loops so far
    working: Signal ## Threads that have yet to finish the last one
    body: RangeBody
    env: pointer
    count, size, wanted, ranks, patience, joined: int
    busy: bool
    binding: Binding

  Binding = enum
    ## Where threads stay: anywhere, next to each other, or far apart
    Free, Close, Spread

type
  Processors = object
    ## A set of processors, as the system's affinity calls take it
    bits: array[16, uint64]

{.passC: "-pthread".}
{.passL: "-pthread".}

proc createThread(
  thread: ptr culong;
  attributes: nil pointer;
  body: proc(argument: pointer): nil pointer {.cdecl.};
  argument: pointer
): cint {.importc: "pthread_create".}

proc detachThread(thread: culong): cint {.importc: "pthread_detach".}

proc sysconf(name: cint): clong {.importc: "sysconf".}
let online {.importc: "_SC_NPROCESSORS_ONLN", header: "<unistd.h>",
             nodecl.}: cint

# Waiting

proc yieldProcessor(): cint {.importc: "sched_yield".}

when defined(linux):
  let futexNumber {.importc: "SYS_futex", header: "<sys/syscall.h>",
                    nodecl.}: clong

  proc futex(
    number: clong;
    value: ptr uint32;
    operation: cint;
    n: uint32;
    timeout: nil pointer
  ): clong {.importc: "syscall".}

  proc sleep(value: ptr uint32; old: uint32) =
    discard futex(futexNumber, value, 128, old, nil)

  proc wake(value: ptr uint32) =
    discard futex(futexNumber, value, 129, uint32(high(int32)), nil)
else:
  proc sleep(value: ptr uint32; old: uint32) = discard yieldProcessor()
  proc wake(value: ptr uint32) = discard

# A thread about to sleep first says so and then looks at the value again.
# One that changes the value looks for sleepers afterwards.

proc announce(s: ptr Signal) =
  if atomicLoad(s.sleepers) > 0: wake(addr s.value)

proc await(s: ptr Signal; old: uint32; patience: int) =
  ## Wait for another value. A thread with work may be on the same processor,
  ## where it would stand still until the system takes turns. The system moves
  ## neither of two threads that ran just now, but finds a free processor for
  ## one that wakes up.
  var turns = 0
  for i in 1..patience:
    if atomicLoad(s.value, moAcquire) != old: return
    if i mod Courtesy != 0:
      cpuRelax()
      continue
    let start = getMonoTime().ticks
    discard yieldProcessor()
    if getMonoTime().ticks - start > Absence: inc turns
    if turns == Company: break
  atomicInc(s.sleepers)
  while atomicLoad(s.value) == old: sleep(addr s.value, old)
  atomicDec(s.sleepers)

# Places

when defined(linux):
  proc allowed(
    thread: cint;
    bytes: csize_t;
    p: ptr Processors
  ): cint {.importc: "sched_getaffinity".}

  proc allow(
    thread: cint;
    bytes: csize_t;
    p: ptr Processors
  ): cint {.importc: "sched_setaffinity".}

  proc bindThread(t: ptr Team; worker: int) =
    ## Keep this thread on one of the processors that it may use now.
    var
      p = default(Processors)
      one = default(Processors)
      count = 0
    if t.binding == Free or
        allowed(0, csize_t(sizeof(p)), addr p) != 0: return
    for w in 0..<p.bits.len: count += countSetBits(p.bits[w])
    var place =
      if t.binding == Spread: worker*count div t.wanted else: worker mod count
    for i in 0..<64*p.bits.len:
      if (p.bits[i div 64] shr (i mod 64) and 1) == 0: continue
      if place == 0:
        one.bits[i div 64] = 1'u64 shl (i mod 64)
        break
      dec place
    discard allow(0, csize_t(sizeof(one)), addr one)
else:
  proc bindThread(t: ptr Team; worker: int) = discard

proc binding(): Binding =
  case getEnv("OMP_PROC_BIND")
  of "true", "TRUE", "close", "CLOSE": Close
  of "spread", "SPREAD": Spread
  else: Free

# The team

proc workRange(
  body: RangeBody;
  env: pointer;
  first: int,
  past: int;
  progress: nil Progress
) =
  if progress == nil: body(env, first, past)
  else:
    var i = first
    while i < past:
      progress()
      let last = min(past, i + 256)
      body(env, i, last)
      i = last

proc work(t: ptr Team; worker: int; progress: nil Progress = nil) =
  let
    n = t.count div t.size
    extra = t.count mod t.size
    first = n*worker + min(worker, extra)
    past = first + n + ord(worker < extra)
  if past > first: workRange(t.body, t.env, first, past, progress)

proc serve(team: pointer): nil pointer {.cdecl.} =
  let
    t = cast[ptr Team](team)
    worker = atomicFetchAdd(t.joined, 1) + 1
  var loops = 0'u32
  bindThread(t, worker)
  while true:
    await(addr t.begun, loops, t.patience)
    inc loops
    work(t, worker)
    discard atomicFetchSub(t.working.value, 1'u32)
    announce(addr t.working)
  result = nil

func leadingNumber(text: string): int =
  result = 0
  for c in text:
    if c notin {'0'..'9'} or result > 9999: break
    result = 10*result + ord(c) - ord('0')

proc open(t: ptr Team) =
  ## As many threads as OpenMP would have
  let processors = max(1, countProcessors())
  t.wanted = leadingNumber(getEnv("OMP_NUM_THREADS"))
  if t.wanted == 0: t.wanted = processors
  t.binding = binding()
  # A thread that stays awake may keep another one from its work.
  t.patience =
    if t.wanted > processors or t.wanted*t.ranks > int(sysconf(online)):
      CrowdedPatience
    else: Patience
  t.size = 1
  while t.size < t.wanted:
    var thread = culong(0)
    if createThread(addr thread, nil, serve, t) != 0: break
    discard detachThread(thread)
    inc t.size
  # New threads may use the same processors as this one, so it comes last.
  bindThread(t, 0)

proc newTeam(): ptr Team =
  result = cast[ptr Team](alloc0(sizeof(Team)))
  result.ranks = 1

let team = newTeam()

proc shareProcessors*(ranks: int) =
  ## Other ranks have threads on the same processors.
  team.ranks = ranks

proc hostThreads*(): int =
  ## Threads that run this rank's host loops. The first call starts them.
  if team.size == 0: open(team)
  team.size

proc shareRange*(
  count: int;
  env: pointer;
  body: RangeBody;
  least = 1;
  progress: nil Progress = nil
) =
  ## Divide 0..<count among the threads. A range shorter than `least` is not
  ## worth dividing.
  let t = team
  if count <= 0: return
  if count < least or count == 1 or hostThreads() == 1 or
      atomicExchange(t.busy, true):
    # A loop within another one's body stays on its thread.
    workRange(body, env, 0, count, progress)
    return

  t.body = body
  t.env = env
  t.count = count
  atomicStore(t.working.value, uint32(t.size - 1))
  atomicInc(t.begun.value)
  announce(addr t.begun)
  work(t, 0, progress)

  # Wait for the other threads to finish their parts.
  var left = atomicLoad(t.working.value, moAcquire)
  while left != 0:
    if progress == nil: await(addr t.working, left, t.patience)
    else: progress()
    left = atomicLoad(t.working.value, moAcquire)
  atomicStore(t.busy, false)
