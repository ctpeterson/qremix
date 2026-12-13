#!/usr/bin/env python3
# file: src/qremix/compiler/remix.py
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

"""Build and run QrEmiX programs with the Nimony compiler."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

library=Path(__file__).resolve().parents[2]
package=library.parent
driver=library/'qremix/compiler/remixcc'
# The compilers that a build uses; each names one, which remixcc and remixlink
# replace with LLVM's when it is not set.
compilers=['CC','MPICC','HIPCC','CUDACXX','CXX']

examples='''examples:
  remix build app.nim                         build bin/app for the CPU
  remix build app.nim -b hip -a gfx90a       build it for an AMD GPU
  remix run app.nim -n 4 -- --mass 0.1        build, then run on four MPI ranks
  remix check app.nim                         report errors without building
'''

def parse():
    p=argparse.ArgumentParser(prog='remix',description=__doc__,epilog=examples,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
    common=argparse.ArgumentParser(add_help=False)
    common.add_argument('program',type=Path,help='the main .nim file')
    g=common.add_argument_group('target')
    g.add_argument('-b','--backend',choices=['cpu','hip','cuda'],default='cpu',
                   help='where Accelerator code runs (default: cpu)')
    g.add_argument('-a','--arch',metavar='NAME',help='GPU architecture, such as gfx90a or sm_80')
    g.add_argument('--cpu-arch',metavar='NAME',help='CPU architecture, such as native or x86-64-v3')
    g=common.add_argument_group('code')
    g.add_argument('-d','--define',metavar='NAME[=VALUE]',action='append',default=[],
                   help='define a compile-time symbol')
    g.add_argument('--lanes',type=int,metavar='N',help='sites in a SIMD word (default: 4)')
    g.add_argument('--nc',type=int,metavar='N',help='default tensor extent (default: 3)')
    g=common.add_argument_group('build')
    g.add_argument('-f','--force',action='store_true',help='rebuild everything')
    g.add_argument('-v','--verbose',action='store_true',help='show the Nimony command and all its output')
    g.add_argument('-X',dest='extra',metavar='OPTION',action='append',default=[],
                   help='pass an option to Nimony unchanged, as in -X=--passC:-g')
    output=argparse.ArgumentParser(add_help=False)
    output.add_argument('-o','--output',type=Path,metavar='FILE',help='the executable (default: bin/PROGRAM)')
    s=p.add_subparsers(dest='command',required=True,metavar='COMMAND')
    s.add_parser('build',parents=[common,output],help='build a program')
    r=s.add_parser('run',parents=[common,output],help='build a program and run it',
                   usage='remix run [options] program [-- argument ...]')
    g=r.add_argument_group('run')
    g.add_argument('-n','--ranks',type=int,metavar='N',help='MPI ranks (default: run directly)')
    g.add_argument('-t','--threads',type=int,metavar='N',help='threads on each rank')
    s.add_parser('check',parents=[common],help='report errors without building')

    # Everything after -- belongs to the program.
    words=sys.argv[1:]
    split=words.index('--') if '--' in words else len(words)
    args=p.parse_args(words[:split])
    args.arguments=words[split+1:]
    if args.command=='run' and args.ranks is not None and args.ranks<1: p.error('--ranks must be positive')
    if args.arguments and args.command!='run': p.error('only "remix run" passes arguments to the program')
    if args.arch and args.backend=='cpu': p.error('--arch selects a GPU; use --cpu-arch for the CPU')
    if not args.program.is_file(): p.error(f'no such file: {args.program}')
    return args

def say(message): print(message,file=sys.stderr,flush=True)

def find_nimony():
    """The Nimony in NIMONY_ROOT, or else the pinned one, built first if necessary."""
    chosen=os.getenv('NIMONY_ROOT')
    if chosen: root=Path(chosen)
    else:
        root=Path(os.getenv('XDG_CACHE_HOME') or Path.home()/'.cache')/'qremix/nimony'
        # These must match toolchainDir and toolchainId in qremix.nimble.
        commit=re.search(r'nimonyCommit = "(\w+)"',(package/'qremix.nimble').read_text())[1]
        wanted=commit+'\n'+''.join(f.read_text() for f in sorted((package/'patches').iterdir()))
        stamp=root/'qremix-toolchain'
        if not stamp.is_file() or stamp.read_text()!=wanted:
            say('Building the Nimony compiler. This happens once and takes a few minutes.')
            build=subprocess.run(['nimble','toolchain'],cwd=package,stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,text=True)
            if build.returncode: sys.exit(build.stdout+'remix: could not build the Nimony compiler')
    nimony=root/'bin/nimony'
    if not nimony.is_file(): sys.exit(f'remix: no Nimony in {root}')
    return nimony

def digest(*words): return hashlib.sha1('\0'.join(words).encode()).hexdigest()[:8]

def command(args,nimony):
    options=['-d:release',f'-d:remixBackend={args.backend}']
    if args.arch: options.append(f'-d:remixArch={args.arch}')
    if args.lanes: options.append(f'-d:RemixLanes={args.lanes}')
    if args.nc: options.append(f'-d:nc={args.nc}')
    if args.cpu_arch: options.append(f'--passC:-march={args.cpu_arch}')
    options+=[f'-d:{name}' for name in args.define]+args.extra

    # Each set of options and compilers has its own cache, so changing back
    # costs nothing.
    chosen=[f'{name}={os.getenv(name,"")}' for name in compilers]
    cache=Path('nimcache')/f'{args.backend}-{digest(str(nimony),*options,*chosen)}'
    cache.mkdir(parents=True,exist_ok=True)
    line=[nimony,'check' if args.command=='check' else 'c',f'--path:{library}',
          f'--nimcache:{cache}',f'--cc:{driver}',*options]
    if args.force: line.append('-f')
    # Nimony does not relink while the executable is newer than its inputs, so
    # an executable must not be shared with another program or set of options.
    args.linked=cache/f'{args.program.stem}-{digest(str(args.program.resolve()))}.exe'
    if args.command!='check': line.append(f'-o:{args.linked}')
    return [*map(str,line),str(args.program)]

def install(args):
    args.output=args.output or Path('bin')/args.program.stem
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Replacing the file, rather than writing to it, leaves a running copy alone.
    new=args.output.with_name(f'.{args.output.name}.new')
    shutil.copy2(args.linked,new)
    new.replace(args.output)

def tidy(text):
    """Leave out Nimony's record of its own steps and shorten the names of files."""
    here=str(Path.cwd())+os.sep
    def shorten(m):
        path=os.path.abspath(m[1])
        return path.removeprefix(here) if os.path.isfile(path) else m[1]
    kept=[re.sub(r'^([^\s()]+)(?=\(\d+, ?\d+\))',shorten,line) for line in text.splitlines()
          if not line.startswith(('nifmake: command failed','FAILURE: '))]
    return '\n'.join(kept).strip()

def compile_program(args):
    nimony=find_nimony()
    line=command(args,nimony)
    # Nimony compiles QrEmiX's plugins with the remixcc that nimony.args names.
    path=os.pathsep.join([str(nimony.parent),str(driver.parent),os.environ['PATH']])
    env={**os.environ,'PATH':path,'NIMONY_ROOT':str(nimony.parent.parent)}
    start=time.monotonic()
    if args.verbose:
        say(shlex.join(line))
        status=subprocess.run(line,env=env).returncode
    else:
        result=subprocess.run(line,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors='replace')
        status=result.returncode
        message=tidy(result.stdout) or (result.stdout if status else '')
        if message: say(message)
    if status: sys.exit(status if status>0 else 128-status)
    if args.command!='check': install(args)
    done='Checked' if args.command=='check' else f'Built {args.output}'
    say(f'{done} for {args.arch or args.backend} in {time.monotonic()-start:.1f} s')

def run_program(args):
    env=dict(os.environ)
    if args.threads: env['OMP_NUM_THREADS']=str(args.threads)
    line=[str(args.output.absolute()),*args.arguments]
    if args.ranks is not None:
        env['REMIX_EXPECT_RANKS']=str(args.ranks)
        if args.ranks>1:
            line=[*shlex.split(os.getenv('MPIEXEC','mpiexec')),'-n',str(args.ranks),*line]
    status=subprocess.run(line,env=env).returncode
    sys.exit(status if status>=0 else 128-status)

def main():
    args=parse()
    compile_program(args)
    if args.command=='run': run_program(args)

try: main()
except KeyboardInterrupt: sys.exit(130)
except FileNotFoundError as e: sys.exit(f'remix: {e.filename} was not found')
