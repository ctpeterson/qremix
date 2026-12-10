#!/usr/bin/env python3
# file: tests/nimony/check-execution.py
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

"""Probe invalid field states. A contract failure must have its own diagnostic."""
import argparse
import os
import signal
from pathlib import Path
import subprocess
import tempfile

root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--backend',choices=['cpu','hip','cuda','sycl'],default='cpu')
args=p.parse_args()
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
}
with tempfile.TemporaryDirectory() as temp:
    binary=Path(temp)/'fieldcontracts'
    subprocess.run([root/'tools/remix-build','--backend',args.backend,'--check-discard',
                    '--nimcache',temp,'-o',binary,
                    root/'tests/nimony/fixtures/fieldcontracts.nim'],check=True)
    for mode,diagnostic in cases.items():
        run=subprocess.run([binary,mode],capture_output=True,text=True,timeout=60,
                           env={**os.environ,'OMP_NUM_THREADS':'2'})
        # An initialized-byte check inside an outlined host kernel is a native trap.
        if diagnostic is None:
            if run.returncode not in (-signal.SIGILL,-signal.SIGTRAP):
                raise SystemExit(f'{mode} expected a kernel trap, got {run.returncode}')
        elif run.returncode==0 or diagnostic not in run.stderr:
            raise SystemExit(f'{mode} failed: exit={run.returncode}\n{run.stderr}')
    for mode,diagnostic in compile_failures.items():
        run=subprocess.run([root/'tools/remix-build','--backend',args.backend,
                            '--define',mode,'--nimcache',temp,'-o',binary,
                            root/'tests/nimony/fixtures/kernelcontracts.nim'],
                           capture_output=True,text=True,timeout=120)
        if run.returncode==0 or diagnostic not in run.stdout+run.stderr:
            raise SystemExit(f'{mode} failed: exit={run.returncode}\n{run.stdout}{run.stderr}')
print(f'{len(cases)} runtime and {len(compile_failures)} compiler contract checks passed ({args.backend})')
