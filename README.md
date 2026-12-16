<p align="center"><img src="qremix.png" alt="QrEmiX" width="558"></p>

**[Documentation](docs/README.md)** · [Quickstart](docs/first-program.md) · [API reference](docs/reference.md)

QrEmiX ("Remix" for short) is a portable lattice field theory framework that reworks the design of [Quantum EXpressions](https://github.com/jcosborn/qex) (QEX) around syntactic elegance, performance, and portability. Its core structures combine ideas from both QEX and [Grid](https://github.com/paboyle/Grid). It is written entirely in [Nimony](https://github.com/nim-lang/nimony), a modern implementation of the elegant [Nim](https://nim-lang.org) programming language. 

Understanding that researchers these days deploy agentic workflows to write their code, Remix is intended to make writing software in this manner safe, inspectable, and performant. 

Remix is currently under development. 

Here is a complete program:

```nim
import qremix

proc main() =
  let lattice = newLattice([16, 16, 16, 32])
  var
    x = lattice.newField(Complex[D])
    y = lattice.newField(Complex[D])

  within Accelerator:
    var xv = x.view(WriteDiscard)

    parallel for n in lattice.sites(Dense): # a GPU kernel
      xv[n] = makeComplex[D](lattice.globalLinear(n, UnsetParity))

  within Accelerator:
    y = 2.0*x + x # a whole-field expression

  print norm2(y) # summed over all MPI ranks

remix.init()
main()
remix.finalize()
```

The `remix` script builds and runs it. The same source builds for CPUs, and for GPUs with HIP or CUDA. The first time, the script also builds the Nimony compiler.

```sh
./remix run first.nim -n 2                    # two MPI ranks on the CPU
./remix run first.nim -n 2 -b hip -a gfx90a   # on an AMD GPU
```

## Lattices and fields

A lattice divides its sites among MPI ranks and SIMD lanes. A field holds one value on each site. The value can be a number, or a vector or matrix of other values.

```nim
let lattice = newLattice([16, 16, 16, 32])
var
  phi = lattice.newField(Real[D])                      # a real number
  chi = lattice.newField(Real[D])
  psi = lattice.newField(Vector[Complex[S], nc])           # a color vector
  u = lattice.newField(Vector[Matrix[Complex[D], nc], 4])  # a gauge field
```

`H`, `S` and `D` stand for half, single and double precision.

Assigning a field with `=` never copies it. Copies are written out:

```nim
var trial {.copy.} = u   # a new field with the values of u, to change
let old {.copy.} = u     # the same, which can only be read
trial := old             # the values of old, into the field trial already has
```

## `within`: where code runs

`within Accelerator` runs on the GPU, or on CPU threads in a CPU build. `within Host` always runs on the CPU. Arithmetic on whole fields needs nothing else. Each line becomes a single loop:

```nim
within Accelerator:
  chi = 2.0*phi + phi
  chi += 0.5*phi

print norm2(chi), " ", innerProduct(phi, chi)
```

## Views: what code does with a field

To get at the values of a field, open a view. It says what you are going to do with them, and that is all Remix needs to know to keep the CPU and the GPU in step. Data moves only when it has to.

| View | What you do | What gets copied |
| --- | --- | --- |
| `Read` | Read values | Values that were last changed on the other side |
| `Write` | Read and change values | The same |
| `WriteDiscard` | Replace every value | Nothing |

```nim
within Host:
  var p = phi.view(WriteDiscard)
  for n in lattice.sites(Dense):
    p[n] = makeReal[D](lattice.coordinate(n, 0, UnsetParity))

within Accelerator:
  let p = phi.view(Read)         # copied to the GPU
  var c = chi.view(WriteDiscard) # not copied, as its values are about to change
```

`p[n]` is the value at site `n`. In a view `links` of a gauge field, `links[n][mu]` is a matrix and `links[n][mu][i, j]` is one of its entries. A view closes by itself when its context ends. Writing to a `Read` view does not compile, and opening views that conflict stops the program.

## `parallel for`: loops over sites

Put `parallel` in front of a loop over sites, and it becomes a GPU kernel, or a loop over CPU threads and SIMD words.

```nim
within Accelerator:
  let p = phi.view(Read)
  var c = chi.view(WriteDiscard)

  parallel for n in lattice.sites(Packed):
    let square = p[n]*p[n]
    c[n] = 0.5*square + 0.1*square*square
```

There is no kernel language, no list of captures, and only one version of the code. The body uses the views and numbers around it by name, calls procedures from any module, and branches and loops as it likes.

`Dense` visits the sites one by one. `Packed` maps SIMD lanes as [Grid](https://github.com/paboyle/Grid) does, for arithmetic that is the same on every site:

- On a CPU, each step of the loop computes a whole SIMD word of sites.
- On a GPU, each thread computes one lane. Neighbouring threads take neighbouring lanes of the same word, so their reads and writes coalesce.

An `if` or a `case` works on SIMD words as well. A condition can hold in some lanes and not others, so every branch is computed and each lane takes the values of its own branch, as in Grid. The same goes for whole fields: [more](docs/qremix.md#choosing-values-site-by-site).

```nim
within Accelerator:
  chi = if phi < 0.0: -phi else: phi # one loop over sites

  let p = phi.view(Read)
  var c = chi.view(WriteDiscard)

  parallel for n in lattice.sites(Packed):
    if p[n] < 0.0: c[n] = -p[n]
    else: c[n] = p[n]
```

## Reductions over sites

Declare the destination and call its `reduce` method. It sums the values returned by sites across threads, GPUs and MPI ranks, replacing the previous value.

```nim
within Accelerator:
  let p = phi.view(Read)

  var action: float64
  action.reduce for n in lattice.sites(Packed):
    let square = p[n]*p[n]
    return 0.5*square + 0.1*square*square

  print action
```

Sites can change fields before they return, so a single pass through memory updates a field and measures it. With views of two color vector fields `r` and `q`, this is the heart of a conjugate gradient solver:

```nim
var norm: float64
norm.reduce for n in lattice.sites(Packed):
  r[n] -= alpha*q[n]
  return norm2(r[n])
```

They can return several values at once, or vectors and matrices. `largest.reduce(max) for` and `least.reduce(min) for` find the largest and the smallest instead, and a site that returns nothing does not count.

```nim
var sums = default((float64, Complex[D]))
sums.reduce for n in lattice.sites(Packed):
  return (norm2(r[n]), dot(r[n], q[n]))
let (rr, rq) = sums

var largest: float64
largest.reduce(max) for n in lattice.sites(Packed):
  return abs(p[n])

var positive: int
positive.reduce for n in lattice.sites(Dense):
  if p[n] > 0.0: return 1
```

A loop can also read the fields of a coarser lattice made from its own, or of the lattice that `extend` gave a fifth dimension, and `blocks.reduce(coarse) for` sums over each block of a coarse lattice into a field on it:

```nim
let
  five = lattice.extend(8)
  coarse = lattice.coarsen([4, 4, 4, 4])

parallel for n in five.sites(Packed):
  d[n] = u[n -> lattice]*psi[n]

var blocks = coarse.newField(Real[D])
blocks.reduce(coarse) for n in five.sites(Packed):
  return norm2(psi[n])
```

[More on loops](docs/qremix.md#loops-over-sites) · [Lattices of a family](docs/qremix.md#lattices-of-a-family)

## `sequester`: how long something is held

`sequester` holds a resource for as long as its block runs, and lets go of it however the block ends.

**Neighbours.** A stencil names the neighbours of a site. Its `Halo` holds the sites that `phi.exchange()` fetches from other ranks, and `n -> s.forward[mu]` reads a neighbour. After changing `phi`, call `phi.refresh()` on every rank before the next shifted read.

```nim
func step(mu, distance: int): array[4, int] =
  result = [0, 0, 0, 0]
  result[mu] = distance

let stencil = lattice.newStencil:
  for mu in 0..<4:
    forward[mu]: step(mu, 1)
    backward[mu]: step(mu, -1)

sequester Halo(stencil):
  phi.exchange()

  within Accelerator:
    let
      p = phi.view(Read)
      s = stencil.view(Read)
    var c = chi.view(WriteDiscard)

    parallel for n in lattice.sites(Packed): # the Laplacian
      var total = -8.0*p[n]
      for mu in 0..<4:
        total = total + p[n -> s.forward[mu]] + p[n -> s.backward[mu]]
      c[n] = total
```

Halo exchanges are synchronous by default. To overlap communication with computation, put the exchange and the work inside `sequester Async` within the `Halo` block. Write a shifted site loop once. QrEmiX runs its interior while the halo is in flight and its boundary once the data is ready. [Example](docs/qremix.md#overlapping-halo-exchange-with-computation)

**Files.** `IO` holds a file open. A new file appears only once it is complete. Remix writes SciDAC, ILDG, NERSC, MILC, openQCD and NumPy files, and recognizes them when it reads.

```nim
sequester IO[Write]("checkpoint.lime"):
  phi.write()
  u.write()

sequester IO[Read]("checkpoint.lime"):
  phi.read()
  u.read(1) # the second record
```

## `smooth`: procedures that differentiate

A `smooth` procedure is a `proc` with the pragma `smooth`, and promises its derivatives by setting two variables: `tangent`, how its result changes along the tangents of its arguments, and `cotangent`, a procedure that carries the cotangent of its result back to theirs. A field's `phi.tangent` and `phi.cotangent` are fields like it.

```nim
proc action(phi: Field[Real[D]]; coupling {.fixed.}: float64): float64 {.smooth.} =
  let l = phi.lattice
  var force = phi.newLike()
  within Accelerator:
    let p = phi.view(Read)
    var f = force.view(WriteDiscard)

    result.reduce for n in l.sites(Packed):
      let square = p[n]*p[n]
      f[n] = p[n] + 4.0*coupling*square*p[n]
      return 0.5*square + coupling*square*square
  within Accelerator: tangent = innerProduct(force, phi.tangent)
  cotangent = proc (sigma: float64) =
    within Accelerator: phi.cotangent += sigma*force
```

A smooth procedure that sets neither rule derives both from the smooth procedures and arithmetic it calls. A plain call evaluates just the value. Parameters marked `{.fixed.}` stay constant during differentiation.

```nim
var forward = newFunctor(Tangent)
forward.tangent(phi) := direction
let (value, slope) = forward.apply action(phi, 0.1)

var gradient = newFunctor(Gradient)
let energy = gradient.apply action(phi, 0.1)
within Accelerator: momentum -= 0.1*gradient.wrt(phi)
```

`Gradient` supplies the unit seed for a real scalar objective. For an arbitrary output seed, use `newFunctor(Cotangent)` and call `seed` after `apply`. The functor owns the accumulated cotangent. Use `let force {.copy.} = gradient.wrt(phi)` to keep an independent field.

The [functor reference](docs/functors.md#selecting-a-transformation) lists the inputs, results and rules for each transformation. For example, [`Jet`](docs/higherfunctors.md) computes Taylor coefficients automatically for supported `float64` arithmetic. Field jets require an overload for the requested order.

The [smooth procedure guide](docs/qremix.md#smooth-procedures) describes how to write derivative rules.

## Random numbers

Every site has its own generator, so the numbers do not depend on how many ranks there are.

```nim
var rng = lattice.newRNGField(Philox4x64, 1234'u64)
rng.gaussian(phi)
```

A field of generators can be written to a file like any other.

## Checks

Remix stops with a message when a program reads a field that was never written, opens conflicting views, mixes fields of different lattices, or uses a halo that is out of date.

## Where to go next

- [Installation](docs/install.md)
- [Building programs](docs/build.md)
- [Guide to the library](docs/qremix.md)
- [Tests](tests/README.md), which are also examples
- [Attribution](ATTRIBUTION.md): what Remix takes from Grid and QEX
