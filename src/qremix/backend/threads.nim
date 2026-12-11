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

## Loops that share their work among this rank's OpenMP threads. The loops'
## bodies are plain procedures with a pointer to what they need.
##
## These are thread_for in Grid (https://github.com/paboyle/Grid). See
## ATTRIBUTION.md.

type
  RangeBody* = proc(env: pointer; first, past: int) {.cdecl.}
  Share = object
    body: RangeBody
    env: pointer
    count: int

{.passC: "-fopenmp".}
{.passL: "-fopenmp".}

# OpenMP is a feature of the C compiler, so this much of it is written in C.
{.emit: """
#include <omp.h>
void remix_fork(void (*body)(void*, int, int), void* env) {
  #pragma omp parallel
  body(env, omp_get_thread_num(), omp_get_num_threads());
}
""".}

proc fork(
  body: proc(env: pointer; worker, workers: cint) {.cdecl.};
  env: pointer
) {.importc: "remix_fork".}

proc maxThreads(): cint {.importc: "omp_get_max_threads", header: "<omp.h>".}

proc hostThreads*(): int = int(maxThreads())

proc work(env: pointer; worker, workers: cint) {.cdecl.} =
  let
    share = cast[ptr Share](env)
    n = share.count div int(workers)
    extra = share.count mod int(workers)
    first = n*int(worker) + min(int(worker), extra)
    past = first + n + ord(int(worker) < extra)
  if past > first: share.body(share.env, first, past)

proc shareRange*(count: int; env: pointer; body: RangeBody; least = 1) =
  ## Divide 0..<count among the threads. A range shorter than `least` is not
  ## worth dividing.
  if count <= 0: return
  if count < least or count == 1 or maxThreads() == 1: body(env, 0, count)
  else:
    var share = Share(body: body, env: env, count: count)
    fork(work, addr share)
