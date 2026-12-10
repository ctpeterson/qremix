#!/usr/bin/env python3
# file: benchmarks/axpy/compare.py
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

"""Compare seven median batch timings on identical rank/thread/geometry settings."""
import argparse
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import tempfile

here=Path(__file__).resolve().parent
repo=here.parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--reference',type=Path,default=repo.parent/'grid-nimony-experiment')
p.add_argument('--operation',choices=['axpy','matmul'],default='axpy')
p.add_argument('--threads',type=int,nargs='+',default=[1,4])
p.add_argument('--cpus',default='0-7',help='Linux CPU list for taskset')
p.add_argument('--build-dir',type=Path)
args=p.parse_args()
ref=args.reference.resolve()
build=ref/'build/grid-avx2-mpi'
def gcc_flags(option):
    return shlex.split(subprocess.check_output([build/'grid-config',option],text=True))
def compare(out):
    out.mkdir(parents=True,exist_ok=True)
    operation=args.operation
    sources=here.parent/operation
    grid=out/('grid-'+operation)
    remix=out/('remix-'+operation)
    gridcmd=[*gcc_flags('--cxx'),*gcc_flags('--cxxflags'),'-I'+str(ref/'Grid'),'-I'+str(build/'Grid'),
                    '-I'+str(ref/'build/deps/prefix/usr/include'),'-I'+str(ref/'build/deps/prefix/usr/include/x86_64-linux-gnu'),
                    sources/f'grid_{operation}.cpp','-o',grid,build/'Grid/libGrid.a',*gcc_flags('--ldflags'),
                    *[x for x in gcc_flags('--libs') if x!='-lGrid']]
    with (out/'grid-build.log').open('w') as log:
        completed=subprocess.run(gridcmd,stdout=log,stderr=log)
    if completed.returncode: raise RuntimeError((out/'grid-build.log').read_text()[-4000:])
    subprocess.run(['nimony','c',f'--nimcache:{out}/nimcache','--passC:-march=x86-64-v3',
                    f'-o:{remix}',sources/f'remix_{operation}.nim'],check=True)
    for n in args.threads:
        env={**os.environ,'OMP_NUM_THREADS':str(n),'OMP_PLACES':'cores','OMP_PROC_BIND':'close'}
        for L in ([16,48] if operation=='axpy' else [4,8]):
            for name,cmd in [('grid',[grid,'--grid','.'.join([str(L)]*4),'--mpi','1.1.1.1','--threads',str(n)]),('remix',[remix,str(L)])]:
                log=subprocess.check_output(['taskset','-c',args.cpus,*cmd],env=env,text=True)
                values=[float(line.split()[1]) for line in log.splitlines() if line.startswith('seconds ')]
                if len(values)!=7: raise RuntimeError(log)
                t=statistics.median(values)
                record=dict(library=name,side=L,threads=n,seconds=values,ns_per_site=t*1e9/L**4)
                if operation=='axpy':
                    record['GBps']=24*L**4/t/1e9
                else:
                    # Nine entries, each with 3 complex multiplies and 2 complex adds.
                    record['Gflops']=198*L**4/t/1e9
                print(json.dumps(record),flush=True)
if args.build_dir:
    compare(args.build_dir.resolve())
else:
    with tempfile.TemporaryDirectory() as tmp: compare(Path(tmp))
