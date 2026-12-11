# QrEmiX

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
      xv[n] = Complex[D](lattice.globalLinear(n, UnsetParity))

  within Accelerator:
    y = 2.0*x + x # a whole-field expression

  print norm2(y) # summed over all MPI ranks

remix.init()
main()
remix.finalize()
```

The `remix` script builds and runs it. The same source builds for CPUs, and for GPUs with HIP, CUDA or SYCL. The first time, the script also builds the Nimony compiler.

```sh
./remix run first.nim -n 2                    # two MPI ranks on the CPU
./remix run first.nim -n 2 -b hip -a gfx1201  # on an AMD GPU
```

## Lattices and fields

A lattice divides its sites among MPI ranks and SIMD lanes. A field holds one value on each site. The value can be a number, or a vector or matrix of other values.

```nim
let lattice = newLattice([16, 16, 16, 32])
var
  phi = lattice.newField(Real[D])                   # a real number
  chi = lattice.newField(Real[D])
  psi = lattice.newField(Vector[Complex[S]])        # a color vector
  u = lattice.newField(Lorentz[Matrix[Complex[D]]]) # a gauge field
```

`H`, `S` and `D` stand for half, single and double precision.

## `within`: where code runs

`within Accelerator` runs on the GPU, or on CPU threads in a CPU build. `within Host` always runs on the CPU. A view says what the code will do with a field, and Remix moves the data to where it is needed.

```nim
within Accelerator:
  var p = phi.view(WriteDiscard) # replace every value

  parallel for n in lattice.sites(Dense):
    p[n] = Real[D](lattice.coordinate(n, 0, UnsetParity))

within Accelerator:
  let p = phi.view(Read)
  var c = chi.view(WriteDiscard)

  parallel for n in lattice.sites(Packed):
    c[n] = 2.0*p[n] + p[n] # SIMD on CPUs, coalesced on GPUs
```

`Dense` visits the sites one by one. `Packed` maps SIMD lanes as [Grid](https://github.com/paboyle/Grid) does, for arithmetic that is the same on every site:

- On a CPU, each step of the loop computes a whole SIMD word of sites.
- On a GPU, each thread computes one lane. Neighbouring threads take neighbouring lanes of the same word, so their reads and writes coalesce.

Expressions of whole fields need no views. Each becomes a single loop:

```nim
within Accelerator:
  chi = 2.0*phi + phi

print norm2(chi), " ", innerProduct(phi, chi)
```

## `sequester`: how long something is held

`sequester` holds a resource for as long as its block runs, and lets go of it however the block ends.

**Neighbours.** A stencil names the neighbours of a site. Its `Halo` holds the sites that `exchange` fetches from other ranks, and `n -> s.forward[mu]` reads a neighbour.

```nim
func step(mu, distance: int): array[4, int] =
  result = [0, 0, 0, 0]
  result[mu] = distance

let stencil = lattice.newStencil:
  for mu in 0..<4:
    forward[mu]: step(mu, 1)
    backward[mu]: step(mu, -1)

sequester Halo(stencil):
  exchange(phi)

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

**Files.** `IO` holds a file open. A new file appears only once it is complete. Remix writes SciDAC, ILDG, NERSC, MILC, openQCD and NumPy files, and recognizes them when it reads.

```nim
sequester IO[Write]("checkpoint.lime"):
  write(phi)
  write(u)

sequester IO[Read]("checkpoint.lime"):
  read(phi)
  read(u, 1) # the second record
```

## Random numbers

Every site has its own generator, so the numbers do not depend on how many ranks there are.

```nim
var rng = lattice.newRNGField(Philox4x64, 1234'u64)
gaussian(phi, rng)
```

A field of generators can be written to a file like any other.

## Checks

Remix stops with a message when a program reads a field that was never written, opens conflicting views, mixes fields of different lattices, or uses a halo that is out of date.

## Where to go next

- [Installation](INSTALL.md)
- [Building programs](BUILD.md)
- [Guide to the library](docs/qremix.md)
- [Tests](tests/README.md), which are also examples
- [Attribution](ATTRIBUTION.md): what Remix takes from Grid and QEX
