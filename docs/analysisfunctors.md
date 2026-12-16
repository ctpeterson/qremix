<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License. See LICENSE. -->

# Measuring a call

`Cost` and `Communication` collect a local report while a procedure executes. In this example, `step` updates a field in place and returns a residual.

```nim
var
  cost = newFunctor(Cost)
  comm = newFunctor(Communication)

let residual = comm.apply cost.apply step(y, x, stencil)

print cost.flops, " modeled FLOPs, ", cost.unmodeledKernels, " unknown loops"
print cost.bytesRead, " bytes read, ", cost.bytesWritten, " bytes written"
print cost.arithmeticIntensity, " FLOPs per byte"
print comm.haloBytes, " halo bytes in ", comm.messages, " incoming messages"
print comm.interiorSites, " interior and ", comm.boundarySites, " boundary sites"
```

The nested calls evaluate `step` once. A call with no return value can be written as a statement such as `cost.apply axpy(y, x, a)`. Each `apply` replaces that functor's previous report. An outer observation includes inner observations of the same kind. The counters live on the submitting thread. Reading them introduces no collective operations, waits or device synchronization. To sum a reported count across ranks, call `globalSum` on every rank outside the measurement.

## Cost

The compiler emits a host-side model at each outlined site loop, before any split into interior and boundary work. It scales the per-site arithmetic by the local site count. Packed and dense loops over the same field use the same count. No counting code runs inside the site kernel.

- `kernels` counts outlined site loops. `unmodeledKernels` counts those for which the compiler could not derive a FLOP count.
- `flops` includes recognized whole-site assignments with real and complex addition, subtraction and multiplication, scalar scaling, and matrix-vector or matrix-matrix products. A real addition or multiplication costs one FLOP, a complex addition two and a complex multiplication six. A real fused multiply-add counts as two. Sign changes and copies cost zero. For example, `w[n] = w[n] + a*v[n]` on real fields costs two FLOPs per site.
- `bytesRead` and `bytesWritten` describe the logical field footprint of views opened during the call. A read charges the full field once, a write that preserves existing values charges both directions, and a discard write charges only the output. The projected view charges the full source field for local reads. Repeated accesses through one view do not change its footprint. This estimate excludes caches, temporary buffers, MPI payloads and host-device transfers.
- `arithmeticIntensity` divides modeled FLOPs by the sum of these byte counts. The result is zero if the denominator is zero.

The compiler marks unsupported site computations, including opaque helper calls, control flow, projections and reductions, as unmodeled. Their view traffic still contributes. Host arithmetic outside outlined loops, vendor routines, packing and transport are outside the automatic FLOP model. For a procedure with an independent model, wrap its implementation in `modelCost`. For example, a native routine that doubles each element of a real field and stores the result in another field has the following model.

```nim
let
  n = x.lattice.localSites
  bytes = n*sizeof(Real[D])
modelCost(n, bytes, bytes):
  nativeDouble(y, x)
```

The three arguments are rank-local totals for FLOPs, input bytes and output bytes. These replace any automatic counts inside the block, including its kernel counts, and increment `explicitModels`. They are evaluated only under an active cost observation, when leaving the block. An enclosing explicit model takes precedence. Communication counts are independent.

## Communication

For each stencil exchange or refresh initiated inside `apply`, the report uses the actual schedule. An asynchronous exchange is attributed to the call that starts it even if a later call waits for its completion.

| Counter | Per-rank meaning |
| --- | --- |
| `exchanges` | Number of stencil and field bindings exchanged, including local-only ones |
| `messages` | Incoming nonempty peer payloads across all transports, one per sending peer per exchange |
| `remoteSites` | Incoming entries after deduplication by site and projection key |
| `haloBytes` | Incoming entries times the wire size of each entry, excluding padding and protocol metadata |
| `interiorSites`, `boundarySites` | Sites with all local neighbours, and sites needing at least one remote neighbour, summed over exchanges |
| `reductions`, `reductionBytes` | Number of global reduction calls and total bytes contributed by this rank |

Shared memory, device peers and MPI all count as logical peer messages. Message counts exclude control traffic and collectives. Partitions count scalar sites in each route, even when a packed kernel must delay a whole word or a kernel uses several routes. A first observation may build the route's cached site partition.

For example, two periodic offsets that need the same remote site and different components request two incoming entries. The boundary count for the destination site is still one. [The regression test](../tests/comms/tanalysisfunctors.nim) compares the predicted payload with the received transport bytes and checks the arithmetic model against known operations.
