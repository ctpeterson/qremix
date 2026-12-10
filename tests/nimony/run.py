#!/usr/bin/env python3
# file: tests/nimony/run.py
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

"""Build and run the Nimony API tests with one and multiple MPI ranks."""
import argparse
import os
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--backend',choices=['cpu','hip','cuda','sycl'],default='cpu')
p.add_argument('--ranks',type=int,default=2)
args = p.parse_args()
if args.ranks <= 0:
    p.error('--ranks must be positive')

env = dict(os.environ)
env.setdefault('OMP_NUM_THREADS','2')
env.setdefault('HWLOC_COMPONENTS','-pci')
out = root/'build/nimony-tests'/args.backend
out.mkdir(parents=True,exist_ok=True)
launcher = env.get('MPIEXEC','mpiexec')

def run(*command,extra=None):
    subprocess.run(command,check=True,env={**env,**(extra or {})},timeout=300)

for test in sorted(here.glob('t*.nim')):
    exe = out/test.stem
    print(f'Building {test.stem} ({args.backend})',flush=True)
    run(root/'tools/remix-build','--backend',args.backend,'-o',exe,test)
    run(exe)
    if args.ranks > 1 and test.stem not in {'trandom','ttensors'}:
        run(launcher,'-n',str(args.ranks),exe)
    if test.stem == 'tneighbours' and args.ranks > 1:
        for route in ['shared','mpi']:
            run(launcher,'-n',str(args.ranks),exe,extra={'REMIX_LOCAL_TRANSPORT':route})

# Compile the same expression once more using the ordinary eager operators.
exe = out/'texpressions-eager'
run(root/'tools/remix-build','--backend',args.backend,'--define','remixNoFusion','-o',exe,here/'texpressions.nim')
run(exe)
exe = out/'domaincontracts'
run(root/'tools/remix-build','--backend',args.backend,'-o',exe,here/'fixtures/domaincontracts.nim')
for case, diagnostic in {
    'period': 'invalid extent', 'mpisize': 'MPI factor', 'lanes': 'SIMD grid product',
    'mask': 'halved dimension must be masked', 'oddaxis': 'odd periodic extent',
    'mismatch': 'field assignment requires the same lattice',
    'parity': 'field assignment requires the same parity',
    'source': 'neighbour source domain mismatch', 'point': 'point belongs to another plan',
    'held': 'conflicting field views',
}.items():
    result = subprocess.run([exe,case],capture_output=True,text=True,env=env,timeout=30)
    if result.returncode == 0 or diagnostic not in result.stderr:
        raise SystemExit(f'{case} failed: {result.stderr}')
for width in [1,8]:
    exe = out/f'packing-{width}'
    run(root/'tools/remix-build','--backend',args.backend,'--define',f'RemixLanes={width}',
        '--define','nc=5','-o',exe,here/'fixtures/packingpolicy.nim')
    run(launcher,'-n',str(args.ranks),exe)
run('python3',here/'check-execution.py','--backend',args.backend)
print(f'Nimony suite passed ({args.backend})',flush=True)
