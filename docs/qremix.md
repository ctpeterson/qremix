<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Lattice fields in QrEmiX

Much of the design described here comes from the Grid library. [Attribution](../ATTRIBUTION.md) lists what QrEmiX takes from Grid and QEX.

## Geometry and tensors

Pass the global periodic extents to `newLattice(dimensions, mpi = rankGrid, simd = laneGrid)`. Either grid can be omitted. The process grid has one factor per dimension and its product must match the communicator size. MPI Cartesian rank numbering varies fastest in the last dimension. Local coordinates, outer sites and SIMD lanes vary fastest in dimension zero. The default logical SIMD width is four across all precisions. Set it for the build with `--define RemixLanes=8`, for example. The SIMD factors must divide the local extents and multiply to that width. The descriptor supports one through eight dimensions.

`Real[H]`, `Real[S]` and `Real[D]` store half, single and double precision. For a real scalar field, write `var psi = lattice.newField(Real[D])` and construct site values with `makeReal[D](value)`. Use `makeComplex[S](re, im)` for a single-precision complex value. Omitting the imaginary part sets it to zero. The same `Vector[T,N]` and `Matrix[T,N]` value types work in kernels and in field constructors. Use `nc` for the number of colors, which defaults to three. `Matrix[T, N]` is an alias for `TaggedMatrix[T, N, General]`. Set `--define nc=5` at build time to change it. Unlabelled matrix multiplication contracts the outermost axis. Scalar addition to a matrix adds the scalar along its diagonal. `lattice.DiracFermion()` and `lattice.HalfFermion()` allocate double-complex fields with four or two spin components and `nc` colors. An explicit `lattice.newField(SpinorSite[S,4])` selects single precision. A gauge field has a matrix for each direction: `lattice.newField(Vector[Matrix[Complex[D], nc], 4])` in four dimensions, or `Vector[Matrix[Complex[D], nc], N]` in `N`. Use `applyAt(a, v, 1)` for contraction along the inner axis of nested vectors. `tensorProduct(a, b)` puts the left operand’s indices on the outside.

A matrix can name the group or Lie algebra it is in. `SpecialUnitaryMatrix[D, 3]` is an SU(3) matrix and `SpecialUnitaryAlgebraMatrix[D, 3]` an element of su(3). The same names exist for `Orthogonal`, `SpecialOrthogonal`, `Unitary`, `Symplectic` and `SpecialSymplectic`. Each takes the precision and the matrix size. For representations other than `Fundamental`, append `In` to the name and pass `Adjoint`, `TwoIndexSymmetric` or `TwoIndexAntisymmetric` as the third argument. The size is that of the matrix, so `SpecialUnitaryMatrixIn[D, 8, Adjoint]` is SU(3) in its adjoint representation. Orthogonal matrices hold real numbers, and the others complex ones. These are ordinary matrices, with the same layout and packing, whose type also records their set. A product of two matrices of one group stays in it, and so do sums and real multiples of elements of one algebra. Any other result is an ordinary `Matrix`. An algebra element is the X whose exponential is in the group: antisymmetric, or antihermitian and for SU(N) traceless, as in lattice codes. `SpecialUnitaryVector[D, 3]` and the other vector names are the ordinary vectors that these matrices act on.

```nim
var links = lattice.newField(Vector[SpecialUnitaryMatrix[D, 3], 4])
let
  u = identity(SpecialUnitaryMatrix[D, 3])
  v = u*u                                       # still SU(3)
  m = u + v                                     # an ordinary Matrix
  w = trusted(SpecialUnitaryMatrix[D, 3], 0.5*m)
links.fill(Vector[SpecialUnitaryMatrix[D, 3], 4](data: [u, v, w, u]))
```

`general(u)` gives the same matrix as an ordinary one, for procedures written for `Matrix[T, N]`. `trusted` takes a matrix to be in a set without checking it. The site algorithms put a matrix in a set when it is not already in one.

`lattice.newField(T)` uses packed AoSoA storage. `lattice.newField(T, layout = Lexicographic)` stores local scalar sites in lexicographic order. Explicit conversion is available through `convertLayout`. Each field retains its mathematical domain. Two independent lattice constructions have separate identities even if the extents match.

## Contexts

`within Host` runs site loops on the rank's threads. On accelerator builds, `within Accelerator` queues kernels on the rank's selected device. CPU builds run this context on threads as well.

A device runs its kernels one after the other, and a context does not wait for its own when it ends. Whatever gets data from a device waits for the kernels that make it: views on the host, reductions, exchanges and files. A program calls `remix.wait()` only to measure how long kernels take. A kernel that traps, for example at an index out of bounds, stops the program at the next wait.

A procedure that opens views or launches loops needs a context of its own.

## Views

A view opens a field in a context, for one kind of use. The field's data follows it there.

| View | Contract |
| --- | --- |
| `Read` | Read initialized data. Multiple readers can share a field. |
| `Write` | Read or update initialized data. Untouched values are preserved. |
| `WriteDiscard` | Initialize or replace all values. Every component must be written before a subsequent read. |

```nim
within Accelerator:
  let
    links = u.view(Read)
    x = psi.view(Read)
  var y = chi.view(WriteDiscard)

  parallel for n in lattice.sites(Packed):
    y[n] = links[n][0]*x[n]
```

Each field remembers whether its current values are on the host, on the device, or on both. Opening a view copies them if they are not where the context runs, except for `WriteDiscard`, which needs none of them. Reading a field on both sides leaves both copies valid, and writing to one makes the other out of date.

`view[n]` is the value at a site. Vectors and matrices take further indices, as in `view[n][spin][row, col]`, for reading and for writing. A loop then loads or stores just that part.

Declare a view with `let` to read and `var` to write. Views stay open until their context ends, and keep their storage alive until then. Some mistakes cannot happen:

- Writing to a `Read` view does not compile.
- Views that conflict, such as `Read` and `Write` of one field, are refused when the second is opened. Use a fresh context, or a block, to go from one use of a field to another, or from its views to whole-field arithmetic.
- Reading a field that was never written stops the program, and so does using a view after its context has ended.
- Building with `-d:remixCheckDiscard` finds loops that leave part of a `WriteDiscard` view unwritten.

Access checks of sites and components take time. Programs that work can be built [without them](build.md#choosing-a-target).

## Loops over sites

`parallel for` runs a loop over the sites of a lattice on all threads of the rank, or as a kernel of its device. `total.reduce for` runs the loop and writes the sum to `total`.

| Sites | What the body gets |
| --- | --- |
| `lattice.sites(Dense)` | One site at a time, on every target. `globalCoords(n, parity)` gives its coordinates. |
| `lattice.sites(Packed)` | A SIMD word of sites on a CPU, and its lanes one by one on a GPU. The same arithmetic works for both. |

`Dense` loops accept packed and lexicographic fields, even together. If every field in the loop is packed, it visits the lanes of a word together. `Packed` loops require packed fields, and are the fast ones on CPUs.

The body is ordinary code. It can use the views, numbers and stencils around it, call numerical procedures from any module, declare variables, branch and loop. An `if` or a `case` on the packed words of a CPU is [data parallel](#choosing-values-site-by-site). It cannot use strings, sequences or fields, only views of them, and cannot call itself through other procedures. The compiler diagnoses this. Sites run in no particular order, so a site must not read what another site of the same loop writes.

Every procedure that a loop's body calls, directly or through others, has the pragma `acceleratorInline`, as the functions that Grid's kernels call have `accelerator_inline`:

```nim
type Link = Matrix[Complex[D], 3]

func staple(a, b, c: Link): Link {.acceleratorInline.} =
  a*b*adj(c)
```

Write a numerical helper for one site. A call such as `staple(u[n], v[n], w[n])` works with three link views in either loop mode. On the CPU, QrEmiX also checks a packed overload when the parameter types change. This includes a word of one lane. The packed overload keeps the dimensions and tags of matrices, including matrices inside vectors. A helper that branches on site values takes one site. Call it inside [`for y in n.unpack():`](#choosing-values-site-by-site).

On a CPU, `inline` is a hint. GPU kernels inline each call and use individual sites. A GPU build reports any remaining call to application code that lacks the pragma. Define helpers in the order they depend on one another, with callees first.

### Checked helpers

A field view has type `FieldView[T, Read]`, `FieldView[T, Write]` or `FieldView[T, WriteDiscard]`. A view of a named stencil has type `StencilView[Pattern]`. Use `Site` for the index of one site. A helper with a `Site` parameter expands in the loop so that QrEmiX sees which neighbours it reads. The [stencil example](#parity-and-neighbours) uses both named and numbered neighbours.

For a generic linear solver, `LinearField` requires `scaled`, `copyField`, `norm2`, `realInner`, `addScaled`, `scaleAdd` and `subtractScaled`. A `FieldOperator[F]` supplies `apply(operator, destination, source)`. The [conjugate gradient solver](../benchmarks/qremix/fermions.nim) uses both concepts.

A generic helper can also have a checked body. For example, [`secondTangent`](../src/qremix/linalg/expderivatives.nim) takes three matrices, a scale factor and the squaring counts. Its caller computes the norm once the element type is known. A count is an integer for one site and a word of integers for packed sites. Only the selection between successive values needs to distinguish a Boolean from a mask inside the loop.

Write `untyped` when a template takes a block of code that only makes sense where it expands. For example, [`bench`](../benchmarks/qremix/bench.nim) inserts its body in a timing loop. Nimony needs to defer checking that block until expansion.

### Loops that return

```nim
within Accelerator:
  let p = psi.view(Read)
  var energy: float64
  energy.reduce for n in lattice.sites(Packed):
    return 0.5*norm2(p[n])
```

The result is the sum of what all sites return, over threads, devices and ranks. All ranks must reach the loop, in the same order as other collective operations.

| Sites return | The result |
| --- | --- |
| `float32`, `float64`, `Real` | `float64` |
| Integers, `bool` | `int`. For `bool`, how many are true. |
| `Complex` | `Complex[D]` |
| `Vector`, `Matrix` | The same, in double precision |
| Tuples of these | A tuple of the corresponding result types |

In `Packed` loops on a CPU, sites return the words that arithmetic on views gives.

- `largest.reduce(max) for` and `least.reduce(min) for` find the largest and smallest of real numbers or integers.
- `return` can be anywhere in the body, except in an inner loop if it is the last one. Sites that end without it do not count. Every `return` must give the same type.
- Sites can write to views before they return, which is cheaper than two loops.
- Declare a mutable destination before the loop. To return the sum from a procedure, write `result.reduce for n in lattice.sites(Packed):` and return each contribution inside the loop.
- Loops that read neighbours [overlap](#overlapping-halo-exchange-with-computation) their halo exchange.

The result does not depend on the number of threads, as sites are always added up in the same order. It can differ in the last digits between builds with different lanes, backends or ranks.

`sum`, `norm2` and `innerProduct` of whole fields are such loops. `sliceSum(field, axis)` returns one sum for each global plane perpendicular to that axis. A reduction on a device waits for its result, so a loop that returns two values is faster than two that return one each.

## Lattices of a family

A lattice made from another is of its family:

```nim
let
  four = newLattice([16, 16, 16, 32])
  five = four.extend(8)                # a dimension 0 of 8 sites in front
  coarse = four.coarsen([4, 4, 4, 4])  # sites that are blocks of 4⁴ sites
```

`extend` adds a dimension that is never divided among ranks or lanes, like the fifth dimension of domain-wall fermions. `coarsen` keeps the rank grid and the SIMD lanes of its lattice, so a block has to fit in the sites that one lane of a rank holds. A block that does not fit fails when the lattice is made, naming the dimension. A checkerboard of `five` whose mask leaves out dimension 0, `five.newCheckerboardLattice([0, 1, 1, 1, 1], 1)`, goes with the checkerboard of `four`.

A loop over one lattice reads the fields of coarser lattices of its family:

```nim
parallel for n in five.sites(Packed):
  d[n] = u[n -> four]*psi[n] + v[n -> four -> s.forward[mu]]
```

`n -> four` is the site of `four` that holds n: the same coordinates without dimension 0, or the block that n is in. A view read there has to be a Read view, since many sites read it, and cannot be written. `n -> four -> s.forward[mu]` reads a neighbour on `four`, whose halo the loop overlaps like any other. A view is read at the sites of one lattice in a loop. Patterns with four dimensions also serve a stencil of `five`, moving within each slice.

A loop over a coarse lattice goes through the sites of each block, and can write them. `x.unpack()` goes through the sites of a packed word one at a time, the sites that a `Dense` loop visits. `w[y]` is the value of site y in a packed value w, and `w[y] = v` sets it. On a GPU a site is a lane already, and `x.unpack()` gives x.

```nim
parallel for x in coarse.sites(Packed):
  for n in four.sites(x): w[n] = c[x]

parallel for n in four.sites(Packed):
  let word = u[n]
  for y in n.unpack(): d[y] = 2.0*word[y]
```

### Sums by block

Use a field on `coarse` as the destination. Each site of that field receives the sum over its block. For complex scalar inputs, the following loops compute sums, squared norms and inner products.

```nim
var
  c = coarse.newField(Complex[D])
  norms = coarse.newField(Real[D])
c.reduce(coarse) for n in five.sites(Packed):
  return psi[n]
norms.reduce(coarse) for n in four.sites(Packed):
  return norm2(psi[n])
c.reduce(coarse) for n in five.sites(Packed):
  return dot(chi[n], psi[n])
```

Sites return one value: a real or complex number, or a vector or a matrix of these. The destination field receives the sums at its own precision. The field can have views right after the loop. Blocks are summed in parts, at most 16 of them, and then the parts are added. The parts and their order depend only on the lattices, so the sums do not depend on the number of threads or ranks.

`blockSum(f, coarse)`, `blockInnerProduct(a, b, coarse)` and `blockNorm2(f, coarse)` are such loops. A basis is one field of `Vector[T, N]`, whose sites hold N vectors of the type T of another field. `f.blockProject(basis, coarse)` gives the components of f along it in each block, and `c.blockPromote(basis)` makes a field like f from them, as multigrid does.

## Field expressions

Inside a context, expressions such as `y = a*x + y` lower to the same site-loop machinery as explicit kernels. Unary negation, conjugation, matrix adjoint and trace can also participate in a fused expression, for example `t = trace(adj(a)*a)`. A field can be divided by a number or by a field of the same type, and a number by a field of real or complex numbers. `+=`, `-=`, `*=` and `/=` change a field in place, so `y += 2.0*x` is `y = y + 2.0*x`. They also change the values of sites in kernels and host loops, as in `v[n][i] += z`. A typed compiler plugin recognizes QrEmiX arithmetic, acquires deduplicated views and handles an in-place destination. Function calls with side effects and completed shifts retain ordinary evaluation order.

### Copies

Use `{.copy.}` to give a new field its own storage. Use `:=` to copy into an existing field. Plain `=` never copies a field.

```nim
var trial {.copy.} = u  # an independent field that can change
let old {.copy.} = u    # an independent field that can only be read
trial := old            # restore the values in the storage of trial
```

A field declared with `{.copy.}` has the lattice, the layout and the parity of its source, and storage of its own. `:=` takes a field of the same type on its right, inside a context or outside one. Assign an expression with `=`. A field that has no storage yet gets its own from `:=`.

### Choosing values site by site

Comparing fields gives a field of bools, as in Grid: `x < 0.0`, `x <= y`, `x == y`, and `!=`, `>` and `>=`. Fields of bools combine with `and`, `or`, `xor` and `not`, and fields of integers have `mod` and `div`. `lattice.coordinate(axis)` is the field of each site's global coordinate along an axis, Grid's `LatticeCoordinate`; `lattice.coordinate(axis, parity)` is that of a checkerboard.

An `if` or a `case` whose conditions are fields, or packed words in a kernel, is data parallel. Its branches are written as usual:

```nim
within Accelerator:
  y = if x < 0.0: -x else: x           # one loop over sites
  if (lattice.coordinate(0) + lattice.coordinate(1)) mod 2 == 1: t = -x
  else: t = x

  parallel for n in lattice.sites(Packed):
    b[n] = case lattice.coordinate(n, 0, UnsetParity)
      of 0, 15: makeReal[D](1)
      of 1..3: makeReal[D](2)
      elif a[n] > 0.0: makeReal[D](3)
      else: makeReal[D](4)
    if a[n] < -10.0:
      e[n] = 2.0*a[n]
      f[n] = makeReal[D](-1)
    elif a[n] > 10.0:
      e[n] += 1
```

Every branch is computed at every site, and each site takes the values of the branch that holds there. Where the conditions are bools and the selector is one value, as in `Dense` loops, in `Packed` loops on a GPU and outside loops, the `if` or `case` is ordinary and runs one branch.

- With fields or masks, branches assign, update with `+=` and the like, declare `let`s, and hold more such `if`s and `case`s. Their statements run in order, as in any branch: each reads what those before it have assigned, and a later assignment replaces an earlier one. A branch that assigns a part of a target, such as `v[n][0]`, cannot then read the whole of it. A target keeps its value at sites where no branch assigns it, so it needs one before, and an `if` or a `case` with a value needs an `else`. The compiler diagnoses the rest.
- The branches of an `if` or a `case` with a value give one type, as in Nim: `else: makeReal[D](0)`, not `else: 0.0`. This holds on every target, since the same code runs as it is written where conditions are bools, as on a GPU.
- In a `case`, `of` takes values of the selector, ranges such as `1..3` or `4..<6`, and `of true` or `of false` for a mask, which need no `else` together. `elif` adds a condition. Nimony's own `case` has neither `elif` nor `..<`, but a `case` in a context has both, with bools as with masks.
- Since every branch runs, an integer division by zero in one that does not hold still traps, and an expensive branch costs at every site.
- QrEmiX reads `if` and `case` in contexts and the kernels in them, not in the procedures that kernels call.
- A site in a reduction can return a mask, which counts its true lanes, or `if a[n] < 0.0: 1 else: 0`.

A procedure that branches takes one site. A `Packed` loop calls it at each site of its word with [`n.unpack()`](#lattices-of-a-family), which on a GPU gives the site `n` itself, and keeps its words for the rest:

```nim
proc magnitude(x: Real[D]): Real[D] {.acceleratorInline.} =
  if x < 0.0: -x else: x

parallel for n in lattice.sites(Packed):
  let w = 2.0*a[n]
  for y in n.unpack():
    b[y] = magnitude(a[y])   # a view at one site
    c[y] = magnitude(w[y])   # one site of a word that the loop computed
```

Given a word, such a procedure does not compile on a CPU: a `Real[D]` parameter does not take one, and the `if` of a generic procedure gets a mask where it expects a `bool`.

## Parity and neighbours

`full.newCheckerboardLattice(mask = mask, checkerDim = d)` halves the specified masked dimension. The default mask covers all dimensions. Select a half-field's `Even` or `Odd` tag before opening a view, or initialize it with `pickCheckerboard(parity, half, fullField)`. To write its sites back, use `setCheckerboard(fullField, half)` on an initialized full field. Physical parity comes from global masked coordinates, including the rank origin.

A stencil stores the geometry for reads of the form `source(x + displacement)` with periodic boundaries. Declare named entries and indexed families on the lattice. The loop keys are compile-time integers. A kernel can select among them with a runtime integer, or use a flat ordinal in declaration order.

```nim
func axial(mu, distance: int): array[2, int] =
  result = [0, 0]
  result[mu] = distance

let stencil = lattice.newStencil:
  for mu in 0..<2:
    forward[mu]: axial(mu, 1)
    backward[mu]: axial(mu, -1)

sequester Halo(stencil):
  psi.exchange()

  within Accelerator:
    let
      p = psi.view(Read)
      s = stencil.view(Read)
    var d = gradient.view(WriteDiscard)

    parallel for n in lattice.sites(Packed):
      d[n] = 0.5*(p[n -> s.forward[0]] - p[n -> s.backward[0]])

  within Accelerator:
    let
      p = psi.view(Read)
      s = stencil.view(Read)
    var d = laplacianX.view(WriteDiscard)

    parallel for n in lattice.sites(Packed):
      d[n] = p[n -> s[0]] + p[n -> s[1]] - 2.0*p[n]
```

A scalar declaration such as `east: [1, 0]` gives `s.east`. Nested loops can declare multi-key families such as `hop[mu, sign]`, including signed keys. For displacements known only at runtime, `let st = lattice.newStencil()` and `let k = st.add(delta)` give an ordinal for `s[k]`. Adding an entry after an exchange requires a fresh exchange. On a checkerboard, pass the source parity to the constructor. Each shifted read must select an entry that reaches the parity of the output field.

The [3D stencil construction test](../tests/comms/tstencilconstruction.nim) declares axial neighbors, three-link hops, and all twelve face diagonals in one block. Its packed kernel reads each diagonal as `p[n -> s.diagonal[mu, nu, a, b]]`, where `mu < nu` selects the plane and `a` and `b` select the signs.

`sequester Halo(near, far)` opens a scope for two stencils. In it, `psi.exchange(chi)` exchanges both fields for both stencils, and `near.exchange(eta)` one field for one stencil. Each field keeps its own compact halo for each stencil until the end of the scope. For an ordinary exchange all entries share one packing schedule, and each remote site is requested once per peer and field. Local neighbors read directly from the source field. A packed entry selects a source word and its lane permutation. Irregular words, including ones that span a rank boundary, use a per-lane table. Sites whose neighbours lie in the same directions share one row of offsets, so a site needs four bytes for all its neighbours. Only sites near a rank's boundary have rows of their own. The outliner binds each field and stencil before launching the kernel.

After writing an exchanged field, call `psi.refresh()` on every rank before its next shifted read. This refreshes all exchanges of that field in the active Halo scope, including ranks where its local data stayed current. Subsequent contexts can reopen the field and stencil and reuse the same halo.

### Stencil patterns

A pattern is the entries of a stencil as a value known during compilation. Functions can make one, and `lattice.newStencil(pattern)` gives a stencil of type `Stencil[pattern]`. That type can be a function's result or argument, or part of an object.

```nim
const Near = axialStencil(4)

proc newNear(l: Lattice[RemixLanes]): Stencil[Near] = l.newStencil(Near)

func difference(
  x: FieldView[Real[D], Read]; h: StencilView[Near]; n: Site
): Real[D] {.acceleratorInline.} =
  x[n -> h.forward[0]] - x[n -> h.backward[0]]

proc gradient(y: var Field[Real[D]]; x: Field[Real[D]]; s: Stencil[Near]) =
  let l = x.lattice
  sequester Halo(s), Async:
    x.exchange()
    within Accelerator:
      let
        v = x.view(Read)
        h = s.view(Read)
      var d = y.view(WriteDiscard)
      parallel for n in l.sites(Packed): d[n] = 0.5*difference(v, h, n)
```

These patterns are provided. The first argument is the number of dimensions.

| Pattern | Entries |
| --- | --- |
| `axialStencil(4)` | `forward[mu]` and `backward[mu]` |
| `axialStencil(4, 3)` | The same, three sites away |
| `axialStencil(4, [1, 3])` | `forward[mu, length]` and `backward[mu, length]` |
| `forwardStencil`, `backwardStencil` | One half of an axial stencil, with the same arguments |
| `stapleStencil(4)` | `forward[mu]`, `backward[mu]`, and `side[mu, nu]`, which is forward along `mu` and backward along `nu` |
| `planarStencil(4)` | `forward[mu]`, `backward[mu]`, and `diagonal[mu, nu, a, b]` for `mu < nu`, which is `a` steps along `mu` and `b` along `nu`, each 1 or −1 |
| `hypercubicStencil(4)` | `offset[a, b, c, d]`, every site within one step along each axis. A second argument allows more steps. |

Write others as functions, with the same entries, loops and conditions as in a `newStencil` block. Arguments can set the dimensions and distances:

```nim
func move(dims, mu, a, nu, b: int): seq[int] =
  result = newSeq[int](dims)
  result[mu] = a
  result[nu] = b

func knight(dims: int): StencilPattern =
  stencilPattern:
    for mu in 0..<dims:
      for nu in 0..<dims:
        if mu != nu: jump[mu, nu]: move(dims, mu, 2, nu, 1)

let stencil = lattice.newStencil(knight(4))
require(stencil.points == 12, "one jump per ordered pair of axes")
```

On a checkerboard, put the source parity first: `half.newStencil(Odd, Near)`. Making a stencil takes time, so keep one that is used repeatedly. [Pattern tests](../tests/comms/tstencilpatterns.nim) · [Standard patterns](../src/qremix/comms/stencilpatterns.nim)

### How the stencil chooses the halo

At construction, QrEmiX wraps each displacement by the lattice periods. If every entry moves along at most one axis, the stencil is **axial**. The origin is allowed. Named patterns and entries added at runtime use the same test. Adding a point to a finished stencil causes the next construction to consider the whole set again.

An axial hop translates the local box along one axis. It reaches at most two rank boxes, even when it skips several ranks. On each remote rank it needs planes at the start or end of that box. QrEmiX combines these ranges per peer, keeps gaps between disjoint ranges and includes overlapping planes only once. For example, if a rank has eight planes along an axis and its neighbour requests forward hops of two and five sites, the two planes are already among the five.

On a checkerboard only sites of the source parity enter the halo. The selected sites are placed in packed order so whole SIMD words stay together where possible. A stencil with any diagonal uses the general site-by-site construction for all its entries. Both paths produce the same kind of lookup tables and communicate each requested site once per peer, field and projection key in an exchange. Selection happens when building the [route](../src/qremix/comms/routes.nim), outside the kernel and subsequent exchanges.

### Projected exchanges

A kernel can use a different part of a neighbour in each direction. Pass a projection type to `exchange` and keep the returned handle. For example, `SpinProject` reads a four-spinor and returns a two-spinor.

```nim
let near = lattice.newStencil(axialStencil(4))
var
  psi = lattice.DiracFermion()
  dst = lattice.HalfFermion()

psi.fill(default(SpinorSite[D, 4]))
sequester Halo(near), Async:
  let half = psi.exchange(SpinProject)
  within Accelerator:
    let
      h = half.view(Read)
      s = near.view(Read)
    var w = dst.view(WriteDiscard)

    parallel for n in lattice.sites(Packed):
      w[n] = h[n -> s.forward[0]] + h[n -> s.backward[0]]
```

`psi.view(Read)` still gives full spinors. The read-only view of `half` accepts shifted indices only, since the stencil entry selects the projection. Full shifted reads require an ordinary `psi.exchange()` in the same scope. Both exchanges can coexist. After writing the source, `psi.refresh()` updates both. The handle belongs to the enclosing `Halo` scope. Each view belongs to its execution context.

`SpinProject` uses the first two spin components of `(1 + sign(delta) gamma_mu) psi` in Grid's basis, without a factor of one half. It accepts a nonzero hop on one axis, in X, Y, Z, T order. On an extended lattice it uses the last four axes. The sign comes from the original displacement, even when periodic wrapping takes opposite directions to the same site. The two-spinor carries all the information in this projection at the original precision. It cannot recover the full source spinor.

#### Defining a projection

A projection type supplies two operations. This example takes the second vector component for negative X displacements and the first otherwise.

```nim
type Component = object

func projectionKey(p: typedesc[Component]; entry: StencilEntry): int =
  ord(entry.offset[0] < 0)

func project(
  p: typedesc[Component]; v: Vector[Real[D], 2]; key: int
): Real[D] = v[key]
```

- `projectionKey` runs on the host. The entry contains its flat `ordinal`, the lattice rank `dimensions` and its original `offset` with leading zeros for omitted dimensions. Keys must agree on all ranks. Give entries the same key when they need the same transformation.
- `project` takes the type, a site and a key. It must give the same result during packing and in a kernel. Its result determines the halo type. A packed overload can process a local SIMD word together. Without one, QrEmiX applies the scalar operation to each lane.

For a source field named `x`, use `let part = x.exchange(Component)`. A checked site helper can take the resulting view as `ProjectedView[Vector[Real[D], 2], Real[D], Component]`. Named and flat selectors use the same route.

For each peer, the planner combines overlapping planes or sites separately for each key. The sender projects directly into the outgoing packet. A local read projects the source in the kernel, a remote read takes the received value, and a mixed SIMD word combines both. No projected lattice field is allocated. Two distinct projections of one site use two payloads, so total traffic depends on how the requested sites overlap. [Projection implementation](../src/qremix/comms/projections.nim) · [Transport tests](../tests/comms/tneighbours.nim)

### Overlapping halo exchange with computation

Inside `Halo`, the default exchange mode is `Sync`. Both `phi.exchange()` and `phi.refresh()` finish before they return. A nested `sequester Async` starts each exchange at its call and finishes all outstanding exchanges on exit, including an early return. The mode applies to calls made by helpers in the same halo scope. An inner `sequester Sync` can select synchronous communication for its own block.

```nim
sequester Halo(stencil):
  sequester Async:
    phi.exchange()

    within Accelerator:
      let
        p = phi.view(Read)
        s = stencil.view(Read)
      var d = gradient.view(WriteDiscard)
      parallel for n in lattice.sites(Packed):
        d[n] = 0.5*(p[n -> s.forward[0]] - p[n -> s.backward[0]])

    # The gradient can now be the input to another exchange or reduction.
    gradient.exchange()
```

An independent loop can run while the transfers progress. For a shifted loop that needs pending halos, QrEmiX runs the sites whose stencil points are all local, waits for the halos the loop uses, then runs the remaining sites with the same kernel body. A CPU packed word goes in the boundary pass if any of its lanes needs remote data. The partition covers every point of each pending stencil used by the loop, including dynamically selected points. With ready halos the loop uses one launch. Later kernels, exchanges and reductions see the complete result in program order.

Each asynchronous exchange holds its source for reading until its `Async` scope exits. Local reads and exchanges for different stencils can share that field. To write the source or refresh the same binding, finish its scope first. Several fields can be in flight together. All ranks must start the same collective exchanges and close their scopes in matching order. The enclosing `Halo` keeps the snapshots available after `Async` exits.

`Cshift(f, mu, d)` materializes a completed field with `result(x) = f(x + d*unit(mu))`. A stencil read inside a kernel avoids allocating and writing that whole shifted field.

**Deprecated.** `NeighbourPlan`, `NeighbourPoint`, `newNeighbourPlan` and the associated point and `prepare` operations remain available for existing programs. For neighbour reads, use [`newStencil` and `sequester Halo`](#parity-and-neighbours). For direction-dependent projection use a [projected exchange](#projected-exchanges).

## Smooth procedures

A smooth procedure is a `proc` with the pragma `smooth`. It promises a forward rule by setting `tangent`, and a reverse rule by setting `cotangent`:

```nim
proc action(u: Gauge; beta {.fixed.}: float64): float64 {.smooth.} =
  var gradient = newGauge(u.lattice)
  result = gaugeAction(gradient, u, beta)
  within Accelerator: tangent = innerProduct(gradient, u.tangent).re
  cotangent = proc (sigma: float64) =
    within Accelerator: u.cotangent += sigma*gradient
```

- `tangent` is the derivative of the result along the tangents of the arguments, which it reads as `x.tangent`.
- `cotangent` is a procedure. It receives `sigma`, the cotangent of the result, and adds what each argument contributes to `x.cotangent`. It runs once the forward pass is over, so it can use what the procedure computed.
- A tangent or cotangent has the type of its value, with every matrix an ordinary `Matrix`: those of a field of `SpecialUnitaryMatrix[D, 3]` are fields of `Matrix[Complex[D], 3]`, since a tangent of SU(3) is not in SU(3). The two are paired by `inner(a, b)`, which is Re⟨a, b⟩: Re tr(a† b) over every site for a field of matrices.
- Fields and `float64` parameters are differentiated, unless they are marked `{.fixed.}`. Other parameters, such as stencils, never are.
- A procedure that sets neither rule has both derived from the smooth procedures and the `float64` arithmetic it calls. A rule that one of those lacks is a compile error where a functor asks for it.
- A plain call runs neither rule, and leaves out what only the rules need.

A [named functor](functors.md) transforms a call with `apply` or builds a reusable procedure with `lift`. The forward and reverse functors identify variables by address. Keep the arguments to a reverse call alive and unchanged through `seed`.

```nim
var forward = newFunctor(Tangent)
forward.tangent(u) = duplicate(t) # Other arguments have zero tangent.
let (value, along) = forward.apply hisq(u, staples)

var reverse = newFunctor(Cotangent)
let energy = reverse.apply hamiltonian(u, p, phi, beta, mass, stencils)
reverse.seed 1.0 # the cotangent of the result
within Accelerator: p -= dt*reverse.cotangent(u)
```

`reverse.apply` returns the value and records the call. `seed` propagates its output cotangent back to the arguments. A new call replaces that recording. Use `duplicate(reverse.cotangent(u))` to keep a field beyond the current recording.

For a real scalar action, `newFunctor(Gradient)` supplies the unit seed and provides the result through `gradient.wrt(u)`. See [named functors](functors.md) for matrix-free operators, higher derivatives, Lie algebra conventions and measurements.

Another type can be differentiated once it has `differentiable`, `zeroOf`, `duplicate` and `accumulate`, as fields and `float64` have. Rules for an operation that is not a smooth procedure are overloads that take `TangentPass()` or `CotangentPass()` first, like the ones for the arithmetic of `float64` in [smooth.nim](../src/qremix/field/smooth.nim).

[tsmooth.nim](../tests/smooth/tsmooth.nim) differentiates a scalar action. [thisq.nim](../tests/smooth/thisq.nim) differentiates a pseudofermion on HISQ-smeared links with the Lüscher–Weisz gauge action, and checks the forward and reverse rules against each other and against finite differences.

## MPI and devices

Begin every program with `remix.init()`, on the process's main thread, and end it with `remix.finalize()`. An application that initializes MPI itself must request at least `MPI_THREAD_FUNNELED`. The QrEmiX job communicator is duplicated from the world communicator. `MPI_Comm_split_type` discovers ranks on each physical node. The node rank selects a local device by default. `REMIX_DEVICE` overrides its index. A library that holds something on the device, such as a handle of the vendor's BLAS, gives `remix.atFinalize` a procedure that releases it: `remix.finalize()` runs these once the device has done its work and before MPI ends, the last given first.

Importing QrEmiX exports the `remix` object, which also describes what the process runs on. After `remix.init()` it holds:

| | |
| --- | --- |
| `remix.worldRank`, `remix.worldSize` | This process and the number of processes in the job |
| `remix.nodeRank`, `remix.nodeSize` | The same on this node |
| `remix.threads` | Threads of each rank |
| `remix.backend`, `remix.arch` | The target of the build |
| `remix.device`, `remix.deviceName`, `remix.deviceRanks` | The index and name of this rank's device, and how many ranks share it |
| `remix.deviceMemory` | Memory in use on the device now |
| `remix.localTransport`, `remix.gpuAwareMpi`, `remix.checksCollectives` | The communication settings in effect, described below |
| `remix.transportBytes(route)` | Bytes received so far by `SharedMemory`, `DevicePeer` or `GlobalMpi` |

A kernel cannot read `remix`. Copy what it needs to a local variable first.

`print` is `echo` on the master rank, world rank 0. Every rank evaluates its arguments, so `print sum(x).toDouble` is safe.

Fields, halos and stencil tables move between the host and the device as views need them. When the device is full, those that have gone unused for longest move back to the host. Open views stay where they are and can exceed the limit until their context closes. Freed device memory is kept for later allocations of the same size. `deviceMemory()` reports what a rank has on its device.

On a node, host halos can go through MPI shared windows. CUDA and HIP try device IPC for capable peers. The hardware and driver select the physical interconnect, including NVLink where available. Other local device transfers stage through shared memory. Off-node halos use nonblocking sends and receives on the job communicator. A GPU-aware MPI implementation can exchange device buffers directly. A synchronous exchange completes before returning. An asynchronous exchange can progress while local work runs, and its scope waits for completion.

| Runtime setting | Effect |
| --- | --- |
| `REMIX_LOCAL_TRANSPORT=auto` | Select available device IPC or shared-memory transport for on-node peers. |
| `REMIX_LOCAL_TRANSPORT=shared` | Use shared windows for on-node traffic, including staged device transfers. |
| `REMIX_LOCAL_TRANSPORT=mpi` | Route on-node traffic through the global MPI path. |
| `REMIX_GPU_AWARE_MPI=auto` | Query supported vendor MPI capabilities. |
| `REMIX_GPU_AWARE_MPI=0` | Stage MPI traffic through host buffers. |
| `REMIX_GPU_AWARE_MPI=1` | Use device MPI buffers on supported backends. Requires a GPU-aware MPI installation. |
| `REMIX_DEVICE_MEMORY=12G` | Keep at most this much on the device, in bytes or with the suffix `K`, `M` or `G`. The default is 90% of the device, divided among the ranks that share it. |
| `OMP_NUM_THREADS=8` | Threads of each rank. The default is the number of processors that the rank may use. |
| `OMP_PROC_BIND=close` | Keep each thread on a processor, next to each other or, with `spread`, far apart. |
| `REMIX_CHECK_COLLECTIVES=1` | Check that ranks entering QrEmiX collectives submit the same operation and arguments. |

Call collective operations in the same order on every rank. `nimble transport` runs coordinate, route-counter, and communicator-lifetime checks. The suite has passed on one host on CPU threads and with HIP. The HIP IPC check (`python3 tests/comms/test_transport.py --backend hip --require-ipc`) used two ranks on one GPU. A four-process fixture creates two shared domains on that host to test a stencil that crosses both kinds of boundary. The CUDA path has been compiled for `sm_80`. Physical multi-node communication, inter-GPU NVLink and GPU-aware MPI require verification on a suitably equipped cluster.

## Algorithms and data

### Files

File operations can raise exceptions. The examples below belong in a procedure marked `{.raises.}` or inside a `try` block with an `except` handler.

`sequester IO[Read](path)` and `sequester IO[Write](path)` open a file until the end of the scope. Fields of any type support `field.read()` and `field.write()`. Reading detects the file format.

```nim
sequester IO[Write]("lattice.lime"): u.write()             # SciDAC
sequester IO[Write]("lattice.nersc", NERSC): u.write()
sequester IO[Write]("psi.npy", precision = S): psi.write() # for numpy.load

sequester IO[Read]("lattice.lime"): u.read()
```

| Format | What it holds |
| --- | --- |
| `SciDAC` | Any fields, in the files of QIO, QEX and Grid. The default, unless the name ends in `.npy`. |
| `ILDG` | Four-dimensional SU(3) gauge fields, in SciDAC files with ILDG's records |
| `NERSC` | Four-dimensional gauge fields. Files without the last row of each matrix can be read. |
| `MILC` | Four-dimensional SU(3) gauge fields in single precision, MILC's version 5 |
| `OpenQCD` | Four-dimensional SU(3) gauge fields in double precision |
| `NumPy` | Any fields, as arrays `a[x, y, z, t, i, j]` |
| `Binary` | The values of any fields and nothing else. Name this format to read it. |

A field's sites can hold reals and complex numbers of every precision, integers, vectors, matrices, and objects such as the states of random number generators. Saving the field from `newRNGField` saves the generators. Reading converts between precisions, and `precision = S` or `D` selects the one to write. A gauge field is either one field of `Vector[Matrix[Complex[D], nc], 4]` or an array of matrix fields, and one can be read from a file of the other.

A file is the same for every number of ranks and every storage layout. Reading verifies its checksum if it has one. A new file takes the place of an old one only when it is complete. All ranks must open, read and write it together, and all raise the same error: `IOError` if the file cannot be read or written, `ValueError` if its contents are wrong.

If an error ends a scope early, its new file does not appear.

A SciDAC file can hold several records:

```nim
sequester IO[Write]("ensemble.lime", metadata = "<beta>6</beta>"):
  u.write("<name>links</name>")
  rng.write()

sequester IO[Read]("ensemble.lime"):
  u.read()
  rng.read(1)  # records count from 0
```

`u.read()` and `u.write()` use the innermost open file. Use `file.read(u)` to select a particular open file.

```nim
let file = IO[Read]("ensemble.lime")
sequester file, IO[Write]("links.lime"):
  echo file.len, " records, ", file[0].datatype, " ", file.metadata
  file.read(u)
  u.write()
```

`IO[Update](path)` changes a file in place. `writeRegion` and `readRegion` move a rectangular region's values to and from any offset of the open file, and `writeTimeslice` and `readTimeslice` one plane and its checksum. `saveFields`, `loadFields` and `readMask` use arrays listed in a JSON manifest. Every format has a module in [io/formats](../src/qremix/io/formats).

### Random numbers

`import qremix/rng` provides the scalar engines. The QEX choices are `Philox4x64`, `Threefry4x64`, `RngMilcV6`, `RngFuel`, and `MRG32k3a`. Grid-HISQ’s configured choices also include `RngMilcV7`, `Mt19937`, `Ranlux48`, and `Sitmo`. QEX’s `Milc6Generator` and `Mrg32k3aGenerator` count raw draws. Wrapping either with `concatGenerator(r)` joins two consecutive digits, most significant first. [Generator sources](../src/qremix/rng/generators) · [Upstream credits](../ATTRIBUTION.md#random-number-generators-and-statistical-tests)

For a reproducible stream inside a kernel, pass the global site number to `siteStream(Philox4x64, seed, globalSite)`. For successive field fills, keep the field returned by `lattice.newRNGField(Philox4x64, seed)` and call `rng.gaussian(phi)` or `rng.uniform(phi)`. Each fill advances that site’s saved stream through its tensor components. Both stream constructors accept all the engines above and owning concatenated generators. [Per-site sampling](../src/qremix/rng/sitevalues.nim) · [Field examples](../tests/rng/trandomfields.nim)

QrEmiX chooses streams by global coordinate across MPI decompositions. For MT19937 and RANLUX48 it seeds the standard engine with a C++ seed sequence containing the low and high 32-bit words of the seed followed by the low and high words of the site number. This differs from Grid’s hierarchical seeding for those two engines. SITMO derives the key from the two seed words and puts the site number in Grid’s high counter word. Use `seedScalar` on these three engines to reproduce the independent C++ scalar-seed sequences. [Integer reference cases](../tests/rng/tgridengines.nim) · [Statistical tests](../tests/README.md#random-number-generators)

### Site linear algebra

`import qremix` includes `qremix/linalg`, dense linear algebra on the matrices of one site, in kernels on every backend, and many of the same algorithms on whole fields of them. Each algorithm has one name for every group, Lie algebra and general matrix, and the type of the matrix chooses the method: closed forms for the small groups where they are faster, and general methods for any size. A matrix whose type names no set is a general matrix.

```nim
import qremix

var
  rng = lattice.newRNGField(Philox4x64, seed)
  u = lattice.newField(Vector[SpecialUnitaryMatrix[D, 3], 4])
  p = lattice.newField(Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4])
haar(rng, u)                        # a random gauge field
gaussianAlgebra(rng, p)             # momenta of hybrid Monte Carlo
let
  v = exp(p)                        # SU(3) on every link
  x = log(v)                        # su(3) on every link
  d = determinant(u)                # Vector[Complex[D], 4] on every site
print norm2(x), " ", norm2(d)
```

A procedure of the last column applies the site procedure of the same name at every site, on fields of matrices and on fields of vectors of them, as gauge fields hold them. Most of those that map matrices smoothly have their tangent and cotangent beside them, at a site and on fields, as `expTangent` and `expCotangent`, and on fields many are [smooth procedures](#smooth-procedures), `exp`, `log`, `inverse`, `polar`, the projections and the Hermitian square roots, logarithm and exponential among them. `expFlops` and the like count the floating-point operations of a site procedure. `eachSite` and `eachLink` of [sitewise](../src/qremix/linalg/sitewise.nim) make a field procedure of any other site procedure.

| Category | At a site | Also on fields |
| --- | --- | --- |
| Exponentials and logarithms ([exponentials](../src/qremix/linalg/exponentials.nim), [expderivatives](../src/qremix/linalg/expderivatives.nim), [logarithms](../src/qremix/linalg/logarithms.nim), [cayley](../src/qremix/linalg/cayley.nim), [powers](../src/qremix/linalg/powers.nim)) | `exp`, `log`, `dexp`, `dexpInverse`, `expSecondTangent`, `expProjectionLogJacobian`, `cayley`, `cayleyInverse`, `dcay`, `dcayInverse`, `power`, `geodesic` | `exp`, `log`, `dexp`, `dexpInverse`, `cayley`, `cayleyInverse`, `dcay`, `dcayInverse`, `power`, `geodesic` |
| Lie algebras and representations ([algebraprojections](../src/qremix/linalg/algebraprojections.nim), [generators](../src/qremix/linalg/generators.nim), [adjoint](../src/qremix/linalg/adjoint.nim), [representations](../src/qremix/linalg/representations.nim), [random](../src/qremix/linalg/random.nim)) | `lieAlgebraProjection`, `coordinates`, `fromCoordinates`, `generators`, `structureConstants`, `adjointAction`, `representation`, `gaussianAlgebra` | `lieAlgebraProjection`, `coordinates`, `fromCoordinates`, `adjointAction`, `representation`, `gaussianAlgebra` |
| Groups ([groupprojections](../src/qremix/linalg/groupprojections.nim), [random](../src/qremix/linalg/random.nim), [deviation](../src/qremix/linalg/deviation.nim), [subgroups](../src/qremix/linalg/subgroups.nim), [compressed](../src/qremix/linalg/compressed.nim)) | `lieGroupProjection`, `haar`, `haarFromGaussian`, `deviation`, `subgroupCount`, `extractSubgroup`, `embedSubgroup`, `applySubgroup`, `overrelaxation`, `compressed`, `reconstructed` | `lieGroupProjection`, `haar` |
| Inverses and factorizations ([inverses](../src/qremix/linalg/inverses.nim), [factorizations](../src/qremix/linalg/factorizations.nim), [pseudoinverses](../src/qremix/linalg/pseudoinverses.nim)) | `inverse`, `determinant`, `adjugate`, `solve`, `characteristicPolynomial`, `logDeterminant`, `luDecomposition`, `cholesky`, `qrDecomposition`, `gramSchmidt`, `pseudoInverse`, `leastSquares`, `conditionNumber` | `inverse`, `determinant`, `logDeterminant` |
| Spectra and functions of Hermitian matrices ([eigensystems](../src/qremix/linalg/eigensystems.nim), [polar](../src/qremix/linalg/polar.nim), [hermitian](../src/qremix/linalg/hermitian.nim)) | `eigenvalues`, `generalEigenvalues`, `eigensystem`, `eigenphases`, `singularValues`, `singularValueDecomposition`, `sylvester`, `polar`, `polarDecomposition`, `hermitianSqrt`, `hermitianInverseSqrt`, `hermitianLog`, `hermitianExp`, `hermitianPower`, `hermitianFunction` | `eigenvalues`, `eigenphases`, `singularValues`, `polar`, `hermitianSqrt`, `hermitianInverseSqrt`, `hermitianLog`, `hermitianExp`, `hermitianPower` |
| Products and norms ([basics](../src/qremix/linalg/basics.nim), [norms](../src/qremix/linalg/norms.nim)) | `commutator`, `anticommutator`, `gram`, `hermitianPart`, `lieNorm2`, `lieNorm`, `lieInnerProduct`, `norm`, `oneNorm`, `infinityNorm`, `maxNorm`, `operatorNorm` | |

[Field procedures](../src/qremix/linalg/fields.nim) · [Tests](../tests/linalg) · [Upstream credits](../ATTRIBUTION.md)

Each module's documentation gives its methods, the papers they come from, and where closed forms take over. A group or algebra has its own norm, under its own name: `lieNorm2(x)` of an element of an algebra is the sum of the squares of its coordinates, 2 Re tr(x†x) in the fundamental representation, and `lieNorm2(u)` of an element of a group in its fundamental representation is its squared geodesic distance from the identity, +∞ for an orthogonal matrix of determinant −1. `lieNorm` and `lieInnerProduct` go with it. `norm2` and `innerProduct` stay the Frobenius norm and tr(a†b) of every matrix, at a site as in the reductions of fields.

For now, a HIP build for GFX12, or without `-d:remixArch`, stops the general method of `exp` and of its tangent and second derivative at 7 × 7, with a message at compile time, since LLVM miscompiles their kernels of larger matrices there (llvm/llvm-project pull request 248078). That stops `dexp`, `power` and `geodesic` of the larger groups as well. On any GPU, a kernel that needs more scratch memory per thread than LLVM allows, 131,056 bytes on CDNA 3, fails to build with LLVM's message.

`import qremix/linalg/vendor` adds the batched routines of the GPU vendor's BLAS and LAPACK (rocBLAS and rocSOLVER, cuBLAS and cuSOLVER) on whole fields of matrices: products, inverses, solves, determinants, Hermitian eigensystems, singular values and singular value decompositions. It links those libraries, so `import qremix` leaves it out and a program imports it by name, and its procedures do not compile for the CPU. Every rank calls them together, and those that can fail at a site return the number of sites, on all ranks, where they did. The CUDA build has not yet run. [Vendor routines](../src/qremix/linalg/vendor/batched.nim)

## Compiler and runtime boundaries

Field arithmetic lives in `src/qremix/field/expressions.nim`. Assignment and view preparation live in `src/qremix/field/fieldexpressions.nim`, which the execution module includes so generated kernel code can use the same view operations. The package entry point is `src/qremix.nim`. Applications can use `import qremix` or import individual modules such as `qremix/field/expressions`, `qremix/backend/execution`, and `qremix/comms/communicator`.

The statement pass in `src/qremix/compiler/remixstatements.nim` selects candidate assignments and initializers. It runs before types are known, so it also emits each `if` and `case` twice under a `when` on the type of the conditions: as written, for bools and single values, and for fields and masks with every branch run in order and each target given the value of the branch that holds. The typed pass in `src/qremix/compiler/pointwise.nim` recognizes resolved QrEmiX operations, tracks repeated operands, and emits an ordinary site loop. The same outliner processes that loop and a handwritten `parallel for`. It validates captured views and binds the induction variable to the selected lattice domain.

On a CPU the typed pass can evaluate a packed tensor expression such as `p = a*f + b*p` one element at a time. The loop reads all operands of one element before storing it, so an input can also be the result. A packed complex matrix product `c = x*y` needs elements from several rows and columns. When `c` shares storage with either input, the outliner keeps the full product until it can write it safely. With separate storage it can write directly into `c`. Dense loops and GPU lanes keep the whole site expression.

For accelerators, `src/qremix/compiler/deviceclosure.nim` walks Nimony's lowered symbol graph from the outlined kernel entry points. The link driver, `src/qremix/compiler/remixlink.nim`, emits one device translation unit with the required private procedures and data, and embeds the compiled image in the program. Each kernel's entry point calls its body, and on HIP the body is inlined into the entry point however large it is: a separate device function of more than 128 KiB of code can lose its return address to the long branches that it needs. For the same reason, every procedure that a kernel reaches must have the pragma `acceleratorInline` of `src/qremix/backend/accelerator.nim`, whose plugin, `src/qremix/compiler/acceleratorinline.nim`, gives it Nimony's `inline`. The library's modules declare the pragma for themselves as `{.pragma: acceleratorInline, inline.}`, which Nimony applies before it checks any body, so that their procedures can stay in the order that reads best. The device closure gives every procedure that a kernel reaches the attribute `always_inline`, except Nimony's checks of indices, and stops the link at one without `inline` or `alwaysInline`, unless it is a kernel or a hook, or Nimony's library defines it. On a CPU the pragma stays a hint: Nimony's optimizer inlines `alwaysInline` whatever the size, and would copy whole algorithms into each of their callers. A procedure that should stay a call on a CPU adds `noinline`, which the device closure drops. Everything else is Nimony too: streams and device memory are in `src/qremix/backend/device.nim` and `src/qremix/backend/memory.nim`, threads in `src/qremix/backend/threads.nim`, and MPI in `src/qremix/comms/mpi.nim`. The compiler plugins use the Nimony plugin interface. A kernel can capture ordinary numerical values and use directly called numerical routines. A GPU receives what a kernel captures at every launch, so the loop's lattice comes as the shape of its slots. A lattice that the body only asks for the coordinates of its sites, with `globalCoords(n, parity)`, `globalLinear`, `coordinate` or `siteParity`, comes as the few numbers that they need. Any other use of a lattice captures the whole of it. Indirect calls, recursion, managed captures and unapproved host FFI are diagnosed during compilation.

The plugin in `src/qremix/compiler/smoothing.nim` compiles each smooth procedure into overloads of its name: the plain procedure, and the tangent and cotangent faces that take `TangentPass()` or `CotangentPass()` first. It derives the rules a procedure does not set from the faces of what it calls. Nimony passes a procedure with the pragma to the template `smooth`, which runs the plugin. Set `REMIX_SMOOTH_DUMP` to a file name to have the plugin append what it generates there.

The public numerical checks can be rerun with `nimble grid`. In the geometry case, Grid's full-field shifts supply the reference for the QrEmiX composed checkerboard shifts. Grid's red-black scatter routine aborts for an odd displacement on an axis split across both SIMD and MPI at the pinned revision. The [projected-spinor case](../tests/grid/projected.nim) compares Grid's projection after shifting a full field with QrEmiX's `psi.exchange(SpinProject)` for two directions.

## Performance measurements

The same benchmarks are written with QrEmiX, Grid and QEX, for CPUs and GPUs. They run whole-field arithmetic, gauge and scalar forces and trajectories, smearing, fermion operators and solvers, and check that all three compute the same numbers. [Running them, and what they measure](../benchmarks/README.md)
