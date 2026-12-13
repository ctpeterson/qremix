#!/usr/bin/env python3
# file: tests/comms/test_transport.py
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

"""Run the Nimony halo oracle on one physical node, including a mixed-route fixture."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

here = Path(__file__).resolve().parent
# QrEmiX's compiler driver, which nimony.args names
driver = here.parents[1]/'src/qremix/compiler/remixcc'
os.environ['PATH'] = f'{driver.parent}{os.pathsep}{os.environ["PATH"]}'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--backend', choices=('cpu','hip','cuda'), default='cpu')
parser.add_argument('--arch')
parser.add_argument('--require-ipc', action='store_true', help='require every on-node GPU peer to support IPC')
args = parser.parse_args()
launcher = os.getenv('MPIEXEC','mpiexec')
with tempfile.TemporaryDirectory(prefix='remix-transport-') as tmp:
    binary = Path(tmp)/'halo'
    fixture = Path(tmp)/'virtual_nodes.so'
    options = [f'--nimcache:{tmp}/nimcache',f'-d:remixBackend={args.backend}']
    if args.arch: options.append(f'-d:remixArch={args.arch}')
    subprocess.run(['nimony','c',*options,f'-o:{binary}',here/'tneighbours.nim'],check=True)
    subprocess.run([driver,'-shared','-fPIC',here/'virtual_nodes.c','-o',fixture],check=True)
    def check(ranks, transport, expected, preload=None):
        env=dict(os.environ,OMP_NUM_THREADS='2',OMPI_MCA_rmaps_base_oversubscribe='1',
                 REMIX_EXPECT_RANKS=str(ranks),
                 REMIX_LOCAL_TRANSPORT=transport,REMIX_CHECK_COLLECTIVES='1',REMIX_TEST_EXPECT_TRANSPORT=expected)
        if preload: env['LD_PRELOAD']=str(preload)
        subprocess.run([launcher,'-n',str(ranks),binary],env=env,check=True)
    check(1,'auto','')
    check(2,'shared','shared')
    check(2,'mpi','global')
    if args.require_ipc: check(2,'auto','peer')
    # This tests routing decisions on synthetic domains, not inter-node hardware.
    check(4,'shared','mixed',fixture)

    lifecycle=Path(tmp)/'lifetime'
    subprocess.run(['nimony','c',f'--nimcache:{tmp}/nimcache-cpu',f'-o:{lifecycle}',here/'tcommunicator.nim'],check=True)
    mpi=[launcher,'-n','2',str(lifecycle)]
    env=dict(os.environ,OMP_NUM_THREADS='2',REMIX_EXPECT_RANKS='2',
             REMIX_CHECK_COLLECTIVES='1',OMPI_MCA_rmaps_base_oversubscribe='1')
    subprocess.run(mpi,env=env,check=True)
    singleton=subprocess.run([launcher,'-n','1',lifecycle],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if singleton.returncode==0 or 'requested 2 MPI ranks, MPI_COMM_WORLD has 1' not in singleton.stdout:
        raise RuntimeError(f'missing launcher mismatch diagnostic: {singleton.stdout}')
    for arg,diagnostic in [('closed','after finalization'),('external-finalize','after external MPI finalization'),('mismatch','collective order or arguments differ')]:
        run=subprocess.run(mpi+[arg],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if run.returncode==0 or diagnostic not in run.stdout:
            raise RuntimeError(f'{arg} did not report its closed communicator: {run.stdout}')
