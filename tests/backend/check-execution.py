#!/usr/bin/env python3
# file: tests/backend/check-execution.py
#
# The MIT License (MIT)
#
# Copyright (c) 2026 Curtis Taylor Peterson
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Probe invalid lattices, fields and kernels. Each failure must have its own diagnostic."""
import argparse
import os
import signal
from pathlib import Path
import subprocess
import tempfile

fixtures=Path(__file__).resolve().parent/'fixtures'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--backend',choices=['cpu','hip','cuda'],default='cpu')
args=p.parse_args()
# Open MPI takes noticeable time to scan PCI devices for these short runs.
env={**os.environ,'OMP_NUM_THREADS':'2'}
env.setdefault('HWLOC_COMPONENTS','-pci')

def build(source,binary,*options):
    return ['nimony','c',f'--nimcache:{binary.parent/source.stem}',
            f'-d:remixBackend={args.backend}',*options,f'-o:{binary}',source]

domains = {
    'projectedOnly':'field has no exchange',
    'expiredProjection':'projected exchange belongs to a different Halo scope',
    'staleProjection':'stale halo',
    'orphanAsync':'exchange modes require sequester Halo',
    'pendingWrite':'conflicting field views',
    'pendingRefresh':'halo exchange already pending',
    'missingHalo':'field has no exchange',
    'wrongStencil':'field has no exchange',
    'editedStencil':'field has no exchange',
    'expiredStencil':'stencil view belongs to a different execution context',
    'staleHalo':'stale halo',
    'noHalo':'exchange requires sequester Halo',
    'period':'invalid extent',
    'mpisize':'MPI factor',
    'lanes':'SIMD grid product',
    'mask':'halved dimension must be masked',
    'oddaxis':'odd periodic extent',
    'family':'a map needs a coarser lattice of the same family',
    'finer':'a lattice maps only to one whose sites are as large or larger',
    'block':'a block has to divide the sites that each SIMD lane of a rank holds',
    'blockTarget':'a block sum goes to a field on the lattice of the reduce',
    'mismatch':'field assignment requires the same lattice',
    'parity':'field assignment requires the same parity',
    'source':'stencil exchange lattice or parity mismatch',
    'displacement':'stencil displacement rank differs from lattice',
    'held':'conflicting field views',
}
cases = {
    'stale':'outside its execution context',
    'stalecomponent':'outside its execution context',
    'parity':'different parity',
    'alias':'conflicting field views',
    'uninitialized':'reading uninitialized',
    'packedproductread':None,
    'incomplete':'WriteDiscard closed with uninitialized components',
    'domain':'lattice identities differ',
    'serialtoken':'invalid scalar-site token',
    'lexpacked':'requires a packed field',
    'context':'different execution context',
    'untagged':'select a checkerboard parity'
}
compile_failures = {
    'badProjectionResult':'must be discarded',
    'badProjectionIndex':'ProjectedView[',
    'badStencilLabel':'duplicate stencil label',
    'badStencilKey':'duplicate stencil label',
    'badPattern':'duplicate stencil label',
    'badStencilArity':'incorrect number of stencil family indices',
    'badRead':'cannot write a Read view',
    'badMutation':'cannot pass fixed to var/out',
    'badCapture':'to var/out T parameter',
    'badHelper':'direct indexing by the current site',
    'badWriteHelper':'direct indexing by the current site',
    'badFixedSite':'direct indexing by the current site',
    'badPointer':'kernel capture contains a pointer',
    'badIndirect':'indirect calls are unsupported',
    'badIterator':'parallel requires one library site loop',
    'badGlobal':'host/global storage is unsupported',
    'badHostGlobal':'host/global storage is unsupported',
    'badExternal':'external procedure needs a device implementation',
    'badRecursion':'recursive dependency is unsupported',
    'badCopyWrite':'cannot pass kept to var/out',
    'badCopy':'`:=` copies a field of the same type',
    'badCopyValue':'remixFieldCopy',
    'badDeclaration':'copy requires a field initializer',
    'badMappedWrite':'sites of a coarser lattice hold many of the loop',
    'badTwoLattices':'a view is read or written at the sites of one lattice',
    'badMappedMode':'a view read at `n -> lattice` has to be a Read view',
    'badBlockLattice':'a reduction is a sum, min or max, or by the blocks',
    'badBlockTuple':'a sum by block is of one value',
    'badBlockSites':'name the lattice of `sites` with a variable',
}
# A kernel for an accelerator inlines every procedure that it calls, which
# says so with the pragma acceleratorInline.
if args.backend!='cpu':
    compile_failures['badUnmarked']='need the pragma acceleratorInline'
# An if or a case on fields or masks, whose branches are computed at every site
choice_failures = {
    'badLinearField':'does not match constraint',
    'badMaskCall':'branches of an if or a case on fields or masks assign',
    'badMaskPart':'reads b[n] after assigning a part of it',
    'badMaskElse':'that has a value needs an else',
    'badMaskType':'give values of one type',
    'badMaskLanes':'give values of one type',
}
if args.backend=='cpu':
    choice_failures['badSiteBranch']='for y in n.unpack():'
with tempfile.TemporaryDirectory() as temp:
    binary=Path(temp)/'domaincontracts.exe'
    subprocess.run(build(fixtures/'domaincontracts.nim',binary),check=True)
    for mode,diagnostic in domains.items():
        run=subprocess.run([binary,mode],capture_output=True,text=True,timeout=60,env=env)
        if run.returncode==0 or diagnostic not in run.stderr:
            raise SystemExit(f'{mode} failed: exit={run.returncode}\n{run.stderr}')
    binary=Path(temp)/'fieldcontracts.exe'
    subprocess.run(build(fixtures/'fieldcontracts.nim',binary,'-d:remixCheckDiscard'),check=True)
    for mode,diagnostic in cases.items():
        run=subprocess.run([binary,mode],capture_output=True,text=True,timeout=60,env=env)
        # An initialized-byte check inside an outlined host kernel is a native trap.
        if diagnostic is None:
            if run.returncode not in (-signal.SIGILL,-signal.SIGTRAP):
                raise SystemExit(f'{mode} expected a kernel trap, got {run.returncode}')
        elif run.returncode==0 or diagnostic not in run.stderr:
            raise SystemExit(f'{mode} failed: exit={run.returncode}\n{run.stderr}')
    for mode,diagnostic in compile_failures.items():
        run=subprocess.run(build(fixtures/'kernelcontracts.nim',binary,f'-d:{mode}'),
                           capture_output=True,text=True,timeout=120)
        if run.returncode==0 or diagnostic not in run.stdout+run.stderr:
            raise SystemExit(f'{mode} failed: exit={run.returncode}\n{run.stdout}{run.stderr}')
    for mode,diagnostic in choice_failures.items():
        run=subprocess.run(build(fixtures/'choicecontracts.nim',binary,f'-d:{mode}'),
                           capture_output=True,text=True,timeout=120)
        if run.returncode==0 or diagnostic not in run.stdout+run.stderr:
            raise SystemExit(f'{mode} failed: exit={run.returncode}\n{run.stdout}{run.stderr}')
compiled=len(compile_failures)+len(choice_failures)
print(f'{len(domains)+len(cases)} runtime and {compiled} compiler contract checks passed ({args.backend})')
