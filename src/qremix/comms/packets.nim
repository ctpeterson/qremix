#[
file: src/qremix/comms/packets.nim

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

## Transfers of sites between ranks. Each rank packs the sites that others
## want, in the order in which they expect them. Ranks on one node unpack
## from each other's packets directly, and other ranks get them in messages.
##
## Packets in memory that the ranks of a node share, on the host and through
## device IPC, follow Grid (https://github.com/paboyle/Grid). See
## ATTRIBUTION.md.

import qremix/backend/device
import qremix/backend/memory
import qremix/backend/sitemoves
import qremix/backend/threads
import qremix/comms/job
import qremix/layout/geometry

export sitemoves

# Bytes of the smallest device mailbox
const SmallestMailbox = 1 shl 16

type
  Slots* = object
    ## Sites of a lattice, as the slots of their storage
    lattice: Lattice[RemixLanes]
    dense: seq[int32]
    tables: array[2, nil Buffer] ## For lexicographic and for packed storage

  Share = object
    ## Sites for or from every rank, one rank after the other
    count, first: seq[int]
    total: int

type
  SitePacker* = proc(
    source: SitePlaces; target, keys: Address; count: int; device: bool
  )

  Packets* = ref object
    ## Which sites each rank sends to each other one, and where they go
    id: int
    sending, receiving: Share
    theirFirst: seq[int] ## Where this rank's sites are in each rank's packet
    outgoing, incoming: Slots
    keys: nil Buffer ## Projection key of each outgoing slot
    withinNode: bool ## Whether any ranks of this node trade with each other

  SiteRoute* = ref object
    ## Sites that go from one lattice's fields to another's
    packets: nil Packets ## None if all sites stay on their ranks
    source, target: Slots ## The sites which stay on this rank
    whole*: bool ## Whether all sites of this rank's target change

type
  Notice = object
    ## What one rank of a node is about to send
    length: int
    onDevice: bool

  Exchange = object
    ## Packets on their way
    shape: SiteShape
    onDevice: bool
    notices: seq[Notice] ## From the ranks of this node
    hosted: bool ## Whether packets have to be in memory of the host
    packet: Address
    ours, inbox, hostPacket, hostInbox: Scratch
    messages: Messages
    slot: int
    stream: Stream

  Mailbox = ref object
    ## Device memory that the ranks of a node can read
    memory: Scratch
    bytes: int
    peers: seq[Address] ## Where every rank's mailbox is, or nil if it cannot
    complete: bool      ## be reached. All ranks reach all if it is complete.
    busy: bool

  PendingFetch* = ref object
    ## A fetch that overlaps with computation. Its data can be read once it is
    ## ready.
    packets: Packets
    exchange: Exchange
    data*: Buffer
    target: SitePlaces
    work: Work
    onDevice, unpacked, retired: bool
    ready*: bool

var mailboxes {.threadvar.}: seq[Mailbox]
var transfers {.threadvar.}: seq[PendingFetch]

proc product*(a, b: int): int =
  ## The product of two sizes. The job ends if it overflows.
  if b > 0 and a > high(int) div b: endJob("halo size overflow")
  a*b

# Tables of slots

proc newSlots*(l: Lattice[RemixLanes]): Slots =
  ## An empty table of sites of a lattice. The job ends if a rank has more
  ## than int32 can number.
  if l.localSites > int(high(int32)): endJob("too many sites on one rank")
  Slots(lattice: l, dense: @[], tables: [nil, nil])

proc add*(s: var Slots; slot: int) =
  ## Append one of this rank's sites. The job ends for any other number.
  if slot < 0 or slot >= s.lattice.localSites:
    endJob("invalid site of a transfer")
  s.dense.add int32(slot)

func len*(s: Slots): int = s.dense.len

func `[]`*(s: Slots; i: int): int = int(s.dense[i])

proc table(s: var Slots; packed: bool): Buffer =
  let made = s.tables[ord(packed)]
  if made != nil: return made
  if packed:
    var slots = newSeq[int32](s.dense.len)
    for i in 0..<slots.len:
      slots[i] = int32(s.lattice.packedSlot(int(s.dense[i])))
    result = newTable(slots)
  else: result = newTable(s.dense)
  s.tables[ord(packed)] = result

proc arrange(source, target: var Slots) =
  ## Put pairs of sites in the order of the second ones' packed slots. Whole
  ## words can then be copied at once.
  let l = target.lattice
  var
    pair = newSeq[int32](l.localSites) # One more than where the pair is
    sources: seq[int32] = @[]
    targets: seq[int32] = @[]
  for i in 0..<target.len:
    let slot = l.packedSlot(target[i])
    if pair[slot] != 0: return # Not an order, and an error
    pair[slot] = int32(i + 1)
  for i in pair:
    if i != 0:
      sources.add source.dense[i - 1]
      targets.add target.dense[i - 1]
  source.dense = sources
  target.dense = targets

proc open(s: var Slots; p: SitePlaces; onDevice: bool): SitePlaces =
  ## The slots' sites in some field
  at(p, open(table(s, p.packed), onDevice, Reading))

proc close(s: var Slots; p: SitePlaces; onDevice: bool) =
  close(table(s, p.packed), onDevice, Reading)

# Planning

proc newShare(j: Job): Share =
  Share(count: newSeq[int](j.size), first: newSeq[int](j.size))

proc finish(s: var Share) =
  for r in 0..<s.count.len:
    s.first[r] = s.total
    if s.count[r] < 0 or s.total > high(int) - s.count[r]:
      endJob("halo index table overflow")
    s.total += s.count[r]

proc newPackets*(
  source: Lattice[RemixLanes];
  wanted: seq[seq[int32]];
  incoming: Slots;
  keys: seq[int] = @[]
): Packets =
  ## Collectively ask every rank for some of its sites, in any order. They
  ## are placed into the slots of `incoming`, one rank's after another's.
  let j = activeJob()
  result = Packets(
    id: newPlan(j), sending: newShare(j), receiving: newShare(j),
    theirFirst: @[], outgoing: newSlots(source), incoming: incoming
  )
  for r in 0..<j.size: result.receiving.count[r] = wanted[r].len
  result.sending.count = traded(j.everyone, result.receiving.count)
  finish(result.sending)
  finish(result.receiving)

  var
    requests = wanted
    sites = newSeq[int32](result.sending.total)
    messages = Messages()
  for r in 0..<j.size:
    let n = result.sending.count[r]
    if n > 0:
      receive(
        messages, j.everyone, r, addr sites[result.sending.first[r]],
        n*sizeof(int32)
      )
  for r in 0..<j.size:
    let n = requests[r].len
    if n > 0:
      send(messages, j.everyone, r, addr requests[r][0], n*sizeof(int32))
  complete(messages)
  if keys.len == 0:
    for site in sites: add(result.outgoing, int(site))
  else:
    # Each key group occupies a separate range of site numbers. The
    # stencil size bound keeps the combined index within int32.
    var outgoing = newSeq[int](sites.len)
    for i in 0..<sites.len:
      let site = int(sites[i])
      outgoing[i] = keys[site div source.localSites]
      add(result.outgoing, site mod source.localSites)
    result.keys = newTable(outgoing)

proc reverse(p: Packets) =
  swap(p.sending, p.receiving)
  swap(p.outgoing, p.incoming)

proc finish*(p: Packets) =
  ## Collectively agree on where everything is.
  let j = activeJob()
  p.theirFirst = traded(j.everyone, p.sending.first)
  if j.sharing and j.nodeSize > 1:
    var trades = 0
    for i in 0..<j.nodeSize:
      let r = j.members[i]
      if p.sending.count[r] + p.receiving.count[r] > 0: trades = 1
    p.withinNode = reduced(j.node, trades, Greatest) == 1

func received*(p: Packets): int = p.receiving.total

func receivedMessages*(p: Packets): int =
  ## One logical message per peer that supplies sites.
  result = 0
  for r in 0..<p.receiving.count.len:
    if p.receiving.count[r] > 0: inc result

func receivedFrom*(p: Packets; rank: int): int =
  ## Where a rank's sites start among those received
  p.receiving.first[rank]

func idle*(p: Packets): bool =
  ## Whether neither this rank nor its node takes part
  not p.withinNode and p.sending.total == 0 and p.receiving.total == 0

func identity*(p: Packets): uint64 =
  ## The plan's number, the same on every rank, for agree
  agreed(p.id)

proc newRoute*(
  local: Lattice[RemixLanes],
  remote: Lattice[RemixLanes];
  sites: seq[int32];
  owners: seq[int32],
  places: seq[int32];
  scatter: bool
): SiteRoute =
  ## Collectively plan to copy sites of a remote lattice to local ones, or
  ## the other way around for a scatter. A remote site is a slot on the rank
  ## that owns it. If no local sites are given, they are all in order.
  let
    j = activeJob()
    targets = (if scatter: remote else: local).localSites
  var
    wanted = newSeq[seq[int32]](j.size)
    here = newSeq[seq[int32]](j.size)
    source = newSlots(remote)
    target = newSlots(local)
    incoming = newSlots(local)
    seen = newSeq[bool](targets)
  for i in 0..<owners.len:
    let
      owner = int(owners[i])
      site = if sites.len > 0: int(sites[i]) else: i
    if owner < 0 or owner >= j.size: endJob("invalid transfer mapping")
    if owner == j.rank:
      add(source, int(places[i]))
      add(target, site)
    else:
      wanted[owner].add places[i]
      here[owner].add int32(site)
  for r in 0..<j.size:
    for site in here[r]: add(incoming, int(site))

  if scatter: arrange(target, source)
  else: arrange(source, target)
  let packets = newPackets(remote, wanted, incoming)
  result = SiteRoute(packets: packets, source: source, target: target)
  if scatter:
    reverse(packets)
    swap(result.source, result.target)

  # Two sites that write the same one can be on different ranks.
  let kept = result.target.len
  for i in 0..<kept + packets.incoming.len:
    let site =
      if i < kept: result.target[i] else: packets.incoming[i - kept]
    if seen[site]: endJob("two coordinate transfers write the same destination")
    seen[site] = true
  result.whole = kept + packets.receiving.total == targets
  finish(packets)

proc newLocalRoute*(source, target: Slots): SiteRoute =
  ## Plan to copy sites on every rank by itself, one to the other.
  SiteRoute(packets: nil, source: source, target: target)

# Packets that the ranks of a node can read

proc reserve(m: Mailbox; j: Job; bytes: int) =
  ## Collectively make all mailboxes of the node this large.
  type Name = object
    memory: MemoryName
    valid: bool
  var
    name = default(Name)
    reached = 0
  if m.bytes >= bytes: return
  for i in 0..<m.peers.len:
    if m.peers[i] != nil: releaseMemory(m.peers[i])
  barrier(j.node)

  # A new mailbox, named for the other ranks
  m.memory = Scratch()
  m.bytes = max(bytes, SmallestMailbox)
  m.memory = newScratch(m.bytes, true)
  name.valid = exportMemory(m.memory.data, name.memory)

  let names = gathered(j.node, name)
  m.peers = newSeq[Address](j.nodeSize)
  for i in 0..<j.nodeSize:
    if i != j.nodeRank and names[i].valid:
      m.peers[i] = importMemory(names[i].memory)
    if i == j.nodeRank or m.peers[i] != nil: inc reached
  m.complete = reduced(j.node, reached, Least) == j.nodeSize

proc viaNode(j: Job; rank: int): bool = j.sharing and j.onNode[rank] >= 0

proc viaPeer(e: Exchange; j: Job; rank: int): bool =
  ## Whether a rank's packet can be read from device to device
  let i = j.onNode[rank]
  e.onDevice and j.peering and viaNode(j, rank) and e.notices[i].onDevice and
    mailboxes[e.slot].peers[i] != nil

proc prepare(e: var Exchange; j: Job; length: int) =
  ## Collectively find space for the packets of this node's ranks. Some may
  ## be on the host and others on their devices.
  var
    longest = 0
    devices = 0
  while e.slot < mailboxes.len and mailboxes[e.slot].busy: inc e.slot
  if e.slot == mailboxes.len:
    mailboxes.add Mailbox(memory: Scratch(), peers: @[])
  let mailbox = mailboxes[e.slot]
  mailbox.busy = true
  e.notices = gathered(j.node, Notice(length: length, onDevice: e.onDevice))
  for i in 0..<j.nodeSize:
    longest = max(longest, e.notices[i].length)
    if e.notices[i].onDevice: inc devices
  if devices > 0 and j.peering: reserve(mailbox, j, longest)
  # Some devices cannot read each other's memory.
  e.hosted = devices < j.nodeSize or not j.peering or not mailbox.complete
  let window =
    if e.hosted: sharedMemory(j, longest, e.slot) else: cast[pointer](0)

  if not e.onDevice: e.packet = window
  elif j.peering: e.packet = mailbox.memory.data

func after(p: Address; bytes: int): Address =
  cast[Address](cast[uint](p) + uint(bytes))

# Exchanging

proc start(
  p: Packets;
  source: SitePlaces;
  shape: SiteShape;
  onDevice: bool;
  overlap = false;
  pack: nil SitePacker = nil
): Exchange =
  ## Collectively pack the sites of a field and send them.
  let
    j = activeJob()
    width = shape.bytes
    length = product(p.sending.total, width)
    expected = product(p.receiving.total, width)
    staged = onDevice and not j.gpuAware
  var
    sends = false
    receives = false
    boxed = false
  result = Exchange(
    shape: shape, onDevice: onDevice, notices: @[], packet: nil,
    ours: Scratch(), inbox: Scratch(), hostPacket: Scratch(),
    hostInbox: Scratch(), messages: Messages()
  )

  if p.withinNode: prepare(result, j, length)
  if result.packet == nil:
    result.ours = newScratch(length, onDevice)
    result.packet = result.ours.data
  if length > 0:
    let sites = open(p.outgoing, source, onDevice)
    if pack == nil:
      moveSites(sites, places(result.packet), p.sending.total, shape, onDevice)
    else:
      let keys = p.keys
      if keys == nil: endJob("missing projection keys")
      pack(sites, result.packet, open(keys, onDevice, Reading),
           p.sending.total, onDevice)
      close(keys, onDevice, Reading)
    close(p.outgoing, source, onDevice)
  elif onDevice:
    # Messages do not wait for kernels that use the memory they go to.
    finish(mainStream())

  for r in 0..<j.size:
    if not viaNode(j, r):
      sends = sends or p.sending.count[r] > 0
      receives = receives or p.receiving.count[r] > 0
    if p.receiving.count[r] > 0:
      # Others can be unpacked from where they are.
      boxed = boxed or not viaNode(j, r) or
        (onDevice and not viaPeer(result, j, r))
  if boxed: result.inbox = newScratch(expected, onDevice)
  if staged and sends:
    result.hostPacket = newScratch(length, false)
    copyBytes(result.hostPacket.data, result.packet, length)
  if staged and receives: result.hostInbox = newScratch(expected, false)
  let
    origin = if staged: result.hostPacket.data else: result.packet
    target = if staged: result.hostInbox.data else: result.inbox.data

  if p.withinNode:
    if result.hosted:
      if onDevice: copyBytes(ownMemory(j, result.slot), result.packet, length)
      syncMemory(j, result.slot)
    publish(result.messages, j.node)
  if onDevice:
    result.stream = if overlap: sideStream() else: mainStream()

  for r in 0..<j.size:
    let n = p.receiving.count[r]*width
    if n > 0 and not viaNode(j, r):
      receive(
        result.messages, j.everyone, r,
        cast[pointer](after(target, p.receiving.first[r]*width)), n
      )
  for r in 0..<j.size:
    let n = p.sending.count[r]*width
    if n > 0 and not viaNode(j, r):
      send(
        result.messages, j.everyone, r,
        cast[pointer](after(origin, p.sending.first[r]*width)), n
      )

proc unpack(
  p: Packets;
  e: Exchange;
  packet: Address;
  rank: int;
  target: SitePlaces
) =
  let
    sites = after(target, p.receiving.first[rank])
    n = p.receiving.count[rank]
  if e.onDevice: startMove(places(packet), sites, n, e.shape, e.stream)
  else: moveSites(places(packet), sites, n, e.shape, false)

proc readNode(p: Packets; e: Exchange; target: SitePlaces) =
  ## Unpack from what ranks of this node share.
  let
    j = activeJob()
    width = e.shape.bytes
  if e.hosted: syncMemory(j, e.slot)
  for i in 0..<j.nodeSize:
    let
      r = j.members[i]
      n = p.receiving.count[r]*width
      start = p.theirFirst[r]*width
    if n == 0: continue
    if viaPeer(e, j, r):
      unpack(p, e, after(mailboxes[e.slot].peers[i], start), r, target)
      j.received[DevicePeer] += n
      continue
    let shared = theirMemory(j, i, start, n, e.slot)
    if e.onDevice:
      let packet = after(e.inbox.data, p.receiving.first[r]*width)
      startCopy(packet, shared, n, e.stream)
      unpack(p, e, packet, r, target)
    else: unpack(p, e, shared, r, target)
    j.received[SharedMemory] += n

proc unpackAll(p: Packets; e: Exchange; target: SitePlaces) =
  let
    j = activeJob()
    width = e.shape.bytes
  if p.withinNode: readNode(p, e, target)
  for r in 0..<j.size:
    let
      n = p.receiving.count[r]*width
      start = p.receiving.first[r]*width
    if n == 0 or viaNode(j, r): continue
    if e.hostInbox.data != nil:
      startCopy(
        after(e.inbox.data, start), after(e.hostInbox.data, start), n, e.stream
      )
    unpack(p, e, after(e.inbox.data, start), r, target)
    j.received[GlobalMpi] += n

proc releasePacket(p: Packets; e: Exchange) =
  if p.withinNode:
    # All readers must finish before the next owner repacks the mailbox.
    barrier(activeJob().node)
    mailboxes[e.slot].busy = false

proc finish(p: Packets; e: var Exchange; target: SitePlaces) =
  complete(e.messages)
  unpackAll(p, e, target)
  if e.onDevice: finish(e.stream)
  releasePacket(p, e)

proc apply*(
  t: SiteRoute;
  source: SitePlaces,
  target: SitePlaces;
  shape: SiteShape;
  onDevice: bool
) =
  ## Collectively copy sites between two fields.
  let
    n = t.source.len
    a = open(t.source, source, onDevice)
    b = open(t.target, target, onDevice)
    p = t.packets
  if p == nil:
    if onDevice: startMove(a, b, n, shape, mainStream())
    else: moveSites(a, b, n, shape, false)
  else:
    agree(
      activeJob(), Shifting, identity(p), agreed(shape.bytes),
      agreed(shape.leaf)
    )
    var e = start(p, source, shape, onDevice)
    let c = open(p.incoming, target, onDevice)

    # A device copies the sites that stay here while the others travel.
    if onDevice:
      let stream = sideStream()
      startMove(a, b, n, shape, stream)
      finish(p, e, c)
      finish(stream)
    else:
      moveSites(a, b, n, shape, false)
      finish(p, e, c)
    close(p.incoming, target, onDevice)
  close(t.source, source, onDevice)
  close(t.target, target, onDevice)

proc fetch*(
  p: Packets;
  source: SitePlaces;
  shape: SiteShape;
  packed: bool,
  onDevice: bool;
  pack: nil SitePacker = nil
): Buffer =
  ## Collectively receive sites into a new buffer.
  let
    lanes = if packed: RemixLanes else: 1
    words = (p.receiving.total + lanes - 1) div lanes
  agree(
    activeJob(), Exchanging, identity(p), agreed(shape.bytes),
    agreed(shape.leaf)
  )
  result = newBuffer(product(words*lanes, shape.bytes))
  let sites = places(open(result, onDevice, Overwriting), packed)
  if not idle(p):
    var e = start(p, source, shape, onDevice, false, pack)
    finish(p, e, sites)
  close(result, onDevice, Overwriting)

proc startFetch*(
  p: Packets;
  source: SitePlaces;
  shape: SiteShape;
  packed: bool,
  onDevice: bool;
  pack: nil SitePacker = nil
): PendingFetch =
  ## Collectively start to receive sites into a new buffer. Computation can
  ## go on meanwhile; finishFetch ends the exchange.
  let
    lanes = if packed: RemixLanes else: 1
    words = (p.receiving.total + lanes - 1) div lanes
    data = newBuffer(product(words*lanes, shape.bytes))
  agree(
    activeJob(), StartingExchange, identity(p), agreed(shape.bytes),
    agreed(shape.leaf)
  )
  result = PendingFetch(
    packets: p, data: data, onDevice: onDevice,
    target: places(open(data, onDevice, Overwriting), packed),
    work: Work(), unpacked: idle(p)
  )
  if not result.unpacked:
    result.exchange = start(p, source, shape, onDevice, true, pack)
    transfers.add result

proc progressing*(): bool =
  ## Whether this thread has fetches whose messages are still on their way
  transfers.len > 0

proc receiveHalo(t: PendingFetch) =
  unpackAll(t.packets, t.exchange, t.target)
  if t.onDevice: started(t.work, t.exchange.stream)
  t.unpacked = true

proc progressTransfers*() =
  ## Local progress only. A rank can compute a different amount than its peers.
  var i = transfers.len
  while i > 0:
    dec i
    let t = transfers[i]
    if arrived(t.exchange.messages):
      receiveHalo(t)
      transfers.delete i

proc waitWithProgress*(work: Work) =
  ## Drive pending transfers on the MPI thread while the accelerator runs.
  while progressing() and not finished(work): progressTransfers()
  wait(work)

proc computeWithProgress*(
  count: int;
  env: pointer;
  body: RangeBody;
  least = 1
) =
  ## Divide 0..<count among the threads as shareRange does, and progress
  ## pending fetches while they work.
  if progressing(): shareRange(count, env, body, least, progressTransfers)
  else: shareRange(count, env, body, least)

proc makeReady*(t: PendingFetch) =
  ## No collective here: ranks can need their boundary at different times.
  if t.ready: return
  if not t.unpacked:
    complete(t.exchange.messages)
    receiveHalo(t)
    transfers.delete transfers.find(t)
  waitWithProgress(t.work)
  close(t.data, t.onDevice, Overwriting)
  t.ready = true

proc available*(t: PendingFetch): bool =
  ## Whether the fetched data can be read, without waiting for them.
  if t.unpacked and finished(t.work): makeReady(t)
  t.ready

proc finishFetch*(t: PendingFetch) =
  ## Collectively end the exchange: wait for its data, and release its
  ## mailbox.
  if t.retired: return
  agree(activeJob(), ClosingExchange, identity(t.packets))
  makeReady(t)
  releasePacket(t.packets, t.exchange)
  t.retired = true
