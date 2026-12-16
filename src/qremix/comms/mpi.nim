#[
file: src/qremix/comms/mpi.nim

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

## What QrEmiX uses of MPI. A call that fails ends the job. Messages and
## collectives of any length are split to suit MPI's counts.

const Header = "<mpi.h>"

type
  Comm* {.importc: "MPI_Comm", header: Header.} = object
  Window* {.importc: "MPI_Win", header: Header.} = object
  Datatype {.importc: "MPI_Datatype", header: Header.} = object
  Operator {.importc: "MPI_Op", header: Header.} = object
  Request {.importc: "MPI_Request", header: Header.} = object
  Status {.importc: "MPI_Status", header: Header.} = object
  Info {.importc: "MPI_Info", header: Header.} = object
  ErrorHandler {.importc: "MPI_Errhandler", header: Header.} = object

type
  Reduction* = enum
    ## How a reduction combines the numbers of the ranks
    Sum, Least, Greatest, Xor

type
  Message = object
    request: Request
    expected: cint ## Bytes to receive, or -1 in a message to send
  Messages* = object
    ## Messages on their way
    list: seq[Message] = @[]

let
  world* {.importc: "MPI_COMM_WORLD", header: Header, nodecl.}: Comm
  bytes {.importc: "MPI_BYTE", header: Header, nodecl.}: Datatype
  floats {.importc: "MPI_FLOAT", header: Header, nodecl.}: Datatype
  doubles {.importc: "MPI_DOUBLE", header: Header, nodecl.}: Datatype
  int32s {.importc: "MPI_INT32_T", header: Header, nodecl.}: Datatype
  int64s {.importc: "MPI_INT64_T", header: Header, nodecl.}: Datatype
  uint32s {.importc: "MPI_UINT32_T", header: Header, nodecl.}: Datatype
  uint64s {.importc: "MPI_UINT64_T", header: Header, nodecl.}: Datatype
  sums {.importc: "MPI_SUM", header: Header, nodecl.}: Operator
  minima {.importc: "MPI_MIN", header: Header, nodecl.}: Operator
  maxima {.importc: "MPI_MAX", header: Header, nodecl.}: Operator
  xors {.importc: "MPI_BXOR", header: Header, nodecl.}: Operator
  inPlace {.importc: "MPI_IN_PLACE", header: Header, nodecl.}: pointer
  noInfo {.importc: "MPI_INFO_NULL", header: Header, nodecl.}: Info
  funneled {.importc: "MPI_THREAD_FUNNELED", header: Header, nodecl.}: cint
  sameNode {.importc: "MPI_COMM_TYPE_SHARED", header: Header, nodecl.}: cint
  returned {.importc: "MPI_ERRORS_RETURN", header: Header,
             nodecl.}: ErrorHandler

template foreign(
  prefix: static[string],
  header: static[string];
  body: untyped
) {.plugin: "../compiler/foreign".}

proc exitProcess(code: cint) {.importc: "_exit", noreturn.}

foreign "MPI_", "<mpi.h>":
  proc Initialized(flag: ptr cint): cint = discard
  proc Finalized(flag: ptr cint): cint = discard
  proc Abort(c: Comm; code: cint): cint = discard
  proc Error_string(status: cint; text: pointer; length: ptr cint): cint =
    discard

proc started*(): bool =
  ## Whether MPI has been initialized, by QrEmiX or by the application.
  var flag = cint(0)
  discard Initialized(addr flag)
  flag != 0

proc ended*(): bool =
  ## Whether MPI has been finalized.
  var flag = cint(0)
  discard Finalized(addr flag)
  flag != 0

proc endJob*(problem: string) {.noreturn.} =
  ## Report a problem and end the program on every rank.
  writeErr "remix communication error: " & problem & "\n"
  if started() and not ended(): discard Abort(world, 1)
  exitProcess(1)

proc check(status: cint) =
  if status != 0:
    var
      text = newString(1024)
      length = cint(0)
    discard Error_string(status, beginStore(text, 1024), addr length)
    endStore(text)
    text.setLen(int(length))
    endJob(text)

# After check, which these wrappers call on the status that MPI returns.
foreign "MPI_", "<mpi.h>":
  proc Init_thread(argc, argv: nil pointer; level: cint; provided: ptr cint) =
    discard
  proc Is_thread_main(flag: ptr cint) = discard
  proc Query_thread(level: ptr cint) = discard
  proc Finalize() = discard

  proc Comm_dup(c: Comm; copy: ptr Comm) = discard
  proc Comm_free(c: ptr Comm) = discard
  proc Comm_rank(c: Comm; rank: ptr cint) = discard
  proc Comm_size(c: Comm; size: ptr cint) = discard
  proc Comm_set_errhandler(c: Comm; handler: ErrorHandler) = discard
  proc Comm_split_type(c: Comm; kind, key: cint; i: Info; part: ptr Comm) =
    discard

  proc Barrier(c: Comm) = discard
  proc Bcast(data: pointer; n: cint; t: Datatype; root: cint; c: Comm) = discard

  proc Allreduce(
    mine: pointer,
    all: pointer;
    n: cint;
    t: Datatype;
    op: Operator;
    c: Comm
  ) = discard

  proc Allgather(
    mine: pointer;
    n: cint;
    t: Datatype;
    all: pointer;
    nEach: cint;
    tEach: Datatype;
    c: Comm
  ) = discard

  proc Alltoall(
    mine: pointer;
    n: cint;
    t: Datatype;
    theirs: pointer;
    nEach: cint;
    tEach: Datatype;
    c: Comm
  ) = discard

  proc Alltoallv(
    mine: pointer;
    n: ptr cint,
    at: ptr cint;
    t: Datatype;
    theirs: pointer;
    nEach: ptr cint,
    atEach: ptr cint;
    tEach: Datatype;
    c: Comm
  ) = discard

  proc Type_contiguous(n: cint; t: Datatype; units: ptr Datatype) = discard
  proc Type_commit(t: ptr Datatype) = discard
  proc Type_free(t: ptr Datatype) = discard

  proc Isend(
    data: pointer;
    n: cint;
    t: Datatype;
    peer: cint,
    tag: cint;
    c: Comm;
    r: ptr Request
  ) = discard

  proc Irecv(
    data: pointer;
    n: cint;
    t: Datatype;
    peer: cint,
    tag: cint;
    c: Comm;
    r: ptr Request
  ) = discard

  proc Ibarrier(c: Comm; r: ptr Request) = discard
  proc Test(r: ptr Request; flag: ptr cint; s: ptr Status) = discard
  proc Wait(r: ptr Request; s: ptr Status) = discard
  proc Get_count(s: ptr Status; t: Datatype; n: ptr cint) = discard

  proc Win_allocate_shared(
    n: int;
    unit: cint;
    i: Info;
    c: Comm;
    base: pointer;
    w: ptr Window
  ) = discard

  proc Win_shared_query(
    w: Window;
    rank: cint;
    n: ptr int;
    unit: ptr cint;
    base: pointer
  ) = discard

  proc Win_lock_all(assertion: cint; w: Window) = discard
  proc Win_unlock_all(w: Window) = discard
  proc Win_sync(w: Window) = discard
  proc Win_free(w: ptr Window) = discard

# Starting and ending

proc start*(): bool =
  ## Start MPI unless the application has. Returns whether this did.
  var
    level = cint(0)
    main = cint(1)
  result = not started()
  if result: Init_thread(nil, nil, funneled, addr level)
  else:
    Is_thread_main(addr main)
    Query_thread(addr level)
  if main == 0 or level < funneled:
    endJob(
      "MPI must be initialized with MPI_THREAD_FUNNELED on the main thread"
    )

proc finish*() = Finalize()

# Communicators

proc duplicate*(c: Comm): Comm =
  ## Collectively copy a communicator. Its errors return to QrEmiX, which
  ## reports them and ends the job.
  result = default(Comm)
  Comm_dup(c, addr result)
  Comm_set_errhandler(result, returned)

proc node*(c: Comm): Comm =
  ## The ranks with which this one shares memory
  var mine = cint(0)
  result = default(Comm)
  Comm_rank(c, addr mine)
  Comm_split_type(c, sameNode, mine, noInfo, addr result)

proc free*(c: var Comm) = Comm_free(addr c)

proc rank*(c: Comm): int =
  var n = cint(0)
  Comm_rank(c, addr n)
  int(n)

proc size*(c: Comm): int =
  var n = cint(0)
  Comm_size(c, addr n)
  int(n)

# Collectives

func after(p: pointer; bytes: int): pointer =
  cast[pointer](cast[uint](p) + uint(bytes))

proc barrier*(c: Comm) = Barrier(c)

proc broadcast*(c: Comm; data: pointer; length, root: int) =
  ## Give every rank the root's bytes.
  var done = 0
  while done < length:
    let n = min(length - done, int(high(cint)))
    Bcast(after(data, done), cint(n), bytes, cint(root), c)
    done += n

proc broadcast*[T](c: Comm; value: var T; root: int) {.untyped.} =
  ## Give every rank the root's plain value.
  broadcast(c, addr value, sizeof(T), root)

template datatype(T: typedesc): untyped {.untyped.} =
  when T is float64: doubles
  elif T is float32: floats
  elif T is SomeSignedInt and sizeof(T) == 8: int64s
  elif T is SomeSignedInt and sizeof(T) == 4: int32s
  elif T is SomeUnsignedInt and sizeof(T) == 8: uint64s
  elif T is SomeUnsignedInt and sizeof(T) == 4: uint32s
  else:
    {.error: "collectives support 32/64-bit integers and reals".}
    bytes

proc reduce(
  c: Comm;
  data: pointer;
  count: int,
  width: int;
  kind: Datatype;
  how: Reduction
) =
  let op =
    case how
    of Sum: sums
    of Least: minima
    of Greatest: maxima
    of Xor: xors
  var done = 0
  while done < count:
    let n = min(count - done, int(high(cint)))
    Allreduce(inPlace, after(data, done*width), cint(n), kind, op, c)
    done += n

proc reduce*[T](c: Comm; data: ptr T; count: int; how: Reduction) {.untyped.} =
  ## Combine corresponding numbers of all ranks, and give them to each.
  reduce(c, data, count, sizeof(T), datatype(T), how)

proc reduced*[T](c: Comm; value: T; how: Reduction): T {.untyped.} =
  ## Combine one number of every rank, and return the result to each.
  result = value
  reduce(c, addr result, 1, how)

proc gathered*[T](c: Comm; mine: T): seq[T] {.untyped.} =
  ## The plain values of all ranks, in their order
  let n = cint(sizeof(T))
  var value = mine
  result = newSeq[T](c.size)
  Allgather(addr value, n, bytes, addr result[0], n, bytes, c)

proc traded*[T](c: Comm; mine: seq[T]): seq[T] {.untyped.} =
  ## Send one plain value to each rank, and receive one from each.
  let n = cint(sizeof(T))
  var values = mine
  result = newSeq[T](values.len)
  Alltoall(addr values[0], n, bytes, addr result[0], n, bytes, c)

proc tradeBlocks*(
  c: Comm;
  mine: pointer;
  counts: var seq[cint],
  starts: var seq[cint];
  theirs: pointer;
  countsEach: var seq[cint],
  startsEach: var seq[cint];
  width: int
) =
  ## Trade blocks of any number of units, each `width` bytes wide.
  var units = default(Datatype)
  Type_contiguous(cint(width), bytes, addr units)
  Type_commit(addr units)
  Alltoallv(
    mine, addr counts[0], addr starts[0], units,
    theirs, addr countsEach[0], addr startsEach[0], units, c
  )
  Type_free(addr units)

# Messages

proc post(
  m: var Messages;
  c: Comm;
  peer: int;
  data: pointer;
  length: int;
  sending: bool
) =
  var done = 0
  while done < length:
    let n = cint(min(length - done, int(high(cint))))
    var message = Message(
      request: default(Request), expected: if sending: -1 else: n
    )
    if sending:
      Isend(
        after(data, done), n, bytes, cint(peer), 0, c, addr message.request
      )
    else:
      Irecv(
        after(data, done), n, bytes, cint(peer), 0, c, addr message.request
      )
    m.list.add message
    done += int(n)

proc send*(m: var Messages; c: Comm; peer: int; data: pointer; length: int) =
  ## Start sending bytes to a peer. They must not change until the messages
  ## complete.
  post(m, c, peer, data, length, true)

proc receive*(m: var Messages; c: Comm; peer: int; data: pointer; length: int) =
  ## Start receiving bytes from a peer. They are there once the messages
  ## complete.
  post(m, c, peer, data, length, false)

proc publish*(m: var Messages; c: Comm) =
  ## Peers may read the shared packets after every rank has published them.
  var message = Message(expected: -1)
  Ibarrier(c, addr message.request)
  m.list.add message

proc checkMessage(message: Message; status: var Status) =
  if message.expected >= 0:
    var n = cint(0)
    Get_count(addr status, bytes, addr n)
    if n != message.expected: endJob("incomplete neighbor message")

proc arrived*(m: var Messages): bool =
  ## Advance MPI on its initializing thread; consume completed requests once.
  var i = m.list.len
  while i > 0:
    dec i
    var
      status = default(Status)
      done = cint(0)
    Test(addr m.list[i].request, addr done, addr status)
    if done != 0:
      checkMessage(m.list[i], status)
      m.list[i] = m.list[m.list.len-1]
      m.list.shrink(m.list.len - 1)
  m.list.len == 0

proc complete*(m: var Messages) =
  ## Wait for every message, and check the length of each one received.
  for i in 0..<m.list.len:
    var status = default(Status)
    Wait(addr m.list[i].request, addr status)
    checkMessage(m.list[i], status)
  m.list.setLen 0

# Memory that the ranks of a node share

proc newWindow*(c: Comm; length: int; base: var nil pointer): Window =
  ## Collectively allocate memory that every rank of a node can read.
  result = default(Window)
  Win_allocate_shared(length, 1, noInfo, c, addr base, addr result)
  Win_lock_all(0, result)

proc free*(w: var Window) =
  Win_unlock_all(w)
  Win_free(addr w)

proc sync*(w: Window) = Win_sync(w)

proc part*(w: Window; rank: int; length: var int): pointer =
  ## Another rank's part of a window, and its length
  var unit = cint(0)
  result = cast[pointer](0)
  Win_shared_query(w, cint(rank), addr length, addr unit, addr result)
  if unit != 1: endJob("invalid shared window extent")
