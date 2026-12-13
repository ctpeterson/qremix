#!/usr/bin/env python3
# file: tests/grid/compare.py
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

"""Compare lattice operators and tensor algebra against the pinned Grid build."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import shlex
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[1]
# QrEmiX's compiler driver, which nimony.args names
os.environ['PATH'] = f'{root/"src/qremix/compiler"}{os.pathsep}{os.environ["PATH"]}'
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--reference', type=Path, default=root.parent/'grid-nimony-experiment')
p.add_argument('--backend', choices=['cpu','hip','cuda'], default='cpu')
p.add_argument('--case', choices=['solve','algebra','geometry','projected'], default='solve')
p.add_argument('--ranks', type=int, choices=[1,2,4], default=2)
p.add_argument('--out', type=Path, default=root/'build/grid-check')
args = p.parse_args()
out = args.out.resolve()
out.mkdir(parents=True,exist_ok=True)
ref = args.reference.resolve()
grid = ref/'build/grid-avx2-mpi'

def config(option):
    return shlex.split(subprocess.check_output([grid/'grid-config',option],text=True))

def run(cmd,log):
    with log.open('w') as f:
        result = subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
    if result.returncode:
        raise SystemExit(f'{shlex.join(map(str,cmd))} failed. See {log}\n{log.read_text()[-2000:]}')

def samples(log, count):
    result = {}
    for line in log.read_text().splitlines():
        if line.startswith('sample '):
            _,key,val = line.split()
            if int(key) in result: raise SystemExit('duplicate sample')
            result[int(key)] = float(val)
    if set(result) != set(range(count)): raise SystemExit(f'incomplete lattice samples in {log}')
    return result

env = dict(os.environ)
env.setdefault('OMP_NUM_THREADS','2')
env.setdefault('HWLOC_COMPONENTS','-pci')
case = args.case
reference = out/f'grid-{case}'
deps = ref/'build/deps/prefix/usr/include'
archives = [grid/'Grid/libGrid.a']
with (out/f'grid-{case}-build.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not reference.exists() or any(f.stat().st_mtime_ns > reference.stat().st_mtime_ns for f in [here/f'{case}.cpp',*archives]):
        run([*config('--cxx'),*config('--cxxflags'),'-I'+str(ref/'Grid'),'-I'+str(grid/'Grid'),
             '-I'+str(deps),'-I'+str(deps/'x86_64-linux-gnu'),here/f'{case}.cpp','-o',reference,
             *archives,*config('--ldflags'),*[s for s in config('--libs') if s != '-lGrid']],out/f'grid-{case}-build.log')
candidate = out/f'remix-{case}-{args.backend}'
run(['nimony','c',f'--nimcache:{out}/nimcache-{args.backend}',f'-d:remixBackend={args.backend}',f'-o:{candidate}',here/f'{case}.nim'],out/f'remix-{case}-build-{args.backend}.log')
launcher = [env.get('MPIEXEC','mpiexec'),'-n',str(args.ranks)]
oracle = out/f'grid-{case}-{args.backend}-{args.ranks}.log'
actual = out/f'remix-{case}-{args.backend}-{args.ranks}.log'
run([*launcher,reference,'--mpi',f'{args.ranks}.1.1.1','--threads',env['OMP_NUM_THREADS']],oracle)
env['REMIX_EXPECT_RANKS'] = str(args.ranks)
run([*launcher,candidate],actual)
count = {'solve': 1024, 'algebra': 14*16*8 + 8*(16+8), 'geometry': 7*16*16, 'projected': 24*16*8}[case]
g,q = samples(oracle,count),samples(actual,count)
if not all(math.isfinite(v) for v in (*g.values(),*q.values())):
    raise SystemExit(f'non-finite {case} result')
if case != 'solve':
    error = max(abs(q[i]-g[i]) for i in g)
    if error != 0:
        key = max(g, key=lambda i: abs(q[i]-g[i]))
        raise SystemExit(f'component {key} differs, Grid {g[key]}, QrEmiX {q[key]}')
    print(f'Grid vs QrEmiX {args.backend}, {args.ranks} rank(s), {count} exact {case} samples')
    raise SystemExit(0)
stencil_error = max(abs(q[i]-g[i]) for i in g if i%4 < 2)
solve_error = max(abs(q[i]-g[i]) for i in g if i%4 >= 2)
if stencil_error != 0 or solve_error > 1.0e-8:
    raise SystemExit(f'lattice comparison failed, stencil {stencil_error}, solution {solve_error}')
print(f'Grid vs QrEmiX {args.backend}, {args.ranks} rank(s), 1024 components, '
      f'max stencil error {stencil_error:g}, max solution difference {solve_error:g}')
