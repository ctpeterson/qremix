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
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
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
    g.add_argument('--nc',type=int,metavar='N',help='number of colors (default: 3)')
    g=common.add_argument_group('build')
    g.add_argument('-f','--force',action='store_true',help='rebuild everything')
    g.add_argument('-v','--verbose',action='store_true',help='show the Nimony command and all its output')
    g.add_argument('-X',dest='extra',metavar='OPTION',action='append',default=[],
                   help='pass an option to Nimony unchanged, as in -X=--passC:-g')
    output=argparse.ArgumentParser(add_help=False)
    output.add_argument('-o','--output',type=Path,metavar='FILE',help='the executable (default: bin/PROGRAM)')
    s=p.add_subparsers(dest='command',required=True,metavar='COMMAND')
    t=s.add_parser('toolchain',help='prepare the supported Nimony compiler and print its directory')
    t.add_argument('--path',action='store_true',help='print the directory without installing')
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
    if args.command=='toolchain': return args
    if args.command=='run' and args.ranks is not None and args.ranks<1: p.error('--ranks must be positive')
    if args.arguments and args.command!='run': p.error('only "remix run" passes arguments to the program')
    if args.arch and args.backend=='cpu': p.error('--arch selects a GPU; use --cpu-arch for the CPU')
    if not args.program.is_file(): p.error(f'no such file: {args.program}')
    return args

def say(message): print(message,file=sys.stderr,flush=True)

def toolchain_spec():
    """The supported stock compiler and the C compiler used to build it."""
    commit = 'a58e7f6f051a3ecc2f29fc71d34630ffec717d20'
    cc = os.getenv('CC') or 'clang'
    key = hashlib.sha256((commit + '\0' + cc).encode())
    cache = Path(os.getenv('XDG_CACHE_HOME') or Path.home()/'.cache')
    root = cache.resolve()/'qremix'/'toolchains'/f'{commit[:12]}-{key.hexdigest()[:20]}'
    return root, commit, cc


def build_toolchain(root, commit, cc):
    """Build in a private checkout and publish only the completed directory."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with root.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root/'bin/nimony').is_file() and (root/'qremix-toolchain').is_file():
            return
        if root.exists():
            sys.exit(f'remix: incomplete toolchain at {root}, left unchanged')
        url = os.getenv('NIMONY_URL') or 'https://github.com/nim-lang/nimony.git'
        say(f'Building QrEmiX Nimony {commit[:12]}')
        with tempfile.TemporaryDirectory(dir=root.parent, prefix='.build-') as tmp:
            tree = Path(tmp)/'nimony'
            def run(*args, **options):
                subprocess.run(args, check=True, stdout=sys.stderr, **options)

            run('git', 'clone', '--quiet', '--no-checkout', '--no-hardlinks', '--', url, tree)
            run('git', 'checkout', '--quiet', '--detach', commit, cwd=tree)
            run('git', 'submodule', 'update', '--init', '--quiet', cwd=tree)
            version = subprocess.check_output([cc, '--version'], text=True)
            family = 'clang' if 'clang' in version else 'gcc'
            (tree/'nim.cfg').write_text(
                f'cc = {family}\n{family}.exe = "{cc}"\n{family}.linkerexe = "{cc}"\n')
            (tree/'nimony.args').write_text(f'--cc:{cc}\n')
            run('nim', 'c', '--parallelBuild:2', '--hints:off', '-r', 'src/hastur/hastur',
                '--parallelBuild:2', 'build', 'all', cwd=tree,
                env={**os.environ, 'XDG_CACHE_HOME': str(Path(tmp)/'cache')})
            if not os.access(tree/'bin/nimony', os.X_OK):
                sys.exit('remix: build did not produce bin/nimony')
            (tree/'qremix-toolchain').write_text(commit + '\n' + root.name + '\n')
            tree.rename(root)


def find_nimony(path_only=False):
    """Use an explicit installation as-is. Only manage QrEmiX's private cache."""
    chosen = os.getenv('NIMONY_ROOT')
    if chosen:
        root = Path(chosen).resolve()
    else:
        root, commit, cc = toolchain_spec()
        if not path_only:
            build_toolchain(root, commit, cc)
    nimony = root/'bin/nimony'
    if not path_only and not os.access(nimony, os.X_OK):
        sys.exit(f'remix: no executable bin/nimony in {root}')
    return nimony

def digest(*words): return hashlib.sha1('\0'.join(words).encode()).hexdigest()[:8]

def changed_inputs(cache, stamp):
    """An edit to an imported constant can escape Nimony's incremental build.

    Recheck the recorded source paths before reusing an executable. Each
    program has a separate stamp even when it shares its compiler cache.
    """
    if not stamp.is_file():
        return False
    since = stamp.stat().st_mtime_ns
    for manifest in cache.glob('*.build.nif'):
        for name in re.findall(r'\(input "([^"]+\.nim)"', manifest.read_text()):
            name = re.sub(r'\\([0-9A-Fa-f]{2})',
                          lambda m: chr(int(m[1], 16)), name)
            source = Path(name)
            if not source.is_file() or source.stat().st_mtime_ns > since:
                return True
    return False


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
    # Nimony does not relink while the executable is newer than its inputs, so
    # an executable must not be shared with another program or set of options.
    args.linked=cache/f'{args.program.stem}-{digest(str(args.program.resolve()))}.exe'
    stamp = 'check' if args.command == 'check' else 'build'
    args.stamp = args.linked.with_suffix('.' + stamp + '.stamp')
    if args.force or changed_inputs(cache, args.stamp): line.append('-f')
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
    started_ns = time.time_ns()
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
    args.stamp.touch()
    os.utime(args.stamp, ns=(started_ns, started_ns))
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
    if args.command=='toolchain':
        print(find_nimony(args.path).parent.parent)
        return
    compile_program(args)
    if args.command=='run': run_program(args)

try: main()
except subprocess.CalledProcessError as e: sys.exit(e.returncode)
except KeyboardInterrupt: sys.exit(130)
except FileNotFoundError as e: sys.exit(f'remix: {e.filename} was not found')
