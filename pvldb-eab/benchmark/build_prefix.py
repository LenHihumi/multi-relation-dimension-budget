"""Build the optional prefix timing library against Faiss 1.15.1, outside the source tree."""
import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

SRC = Path(__file__).resolve().with_name('prefix_search.cpp')


def windows(headers, library, output, setup, source, target):
    env = dict(os.environ)
    if setup:
        # Import only the Visual C++ build environment, never run user-supplied shell snippets.
        if setup.name.lower() != 'vcvars64.bat' or not setup.is_file() or '%' in str(setup):
            raise ValueError('expected the installed vcvars64.bat')
        listing = subprocess.check_output(
            'cmd.exe /d /u /c "call vcvars64.bat >nul && set"',
            cwd=setup.resolve().parent,encoding='utf-16-le')
        env = {k:v for k,_,v in (s.partition('=') for s in listing.splitlines()) if k}
    def tool(name):
        path = next(v for k,v in env.items() if k.upper()=='PATH')
        exe = shutil.which(name, path=path)
        if not exe:
            raise ValueError('MSVC x64 developer shell required for '+name)
        return exe
    if library.suffix.lower()=='.dll':
        # Wheel distributions may export C++ symbols but omit the import library.
        dump = subprocess.check_output([tool('dumpbin.exe'),'/nologo','/exports',library],env=env,
                                       cwd=output,errors='replace',text=True)
        names = re.findall(r'^\s*\d+\s+[A-Fa-f0-9]+\s+[A-Fa-f0-9]+\s+(\?\S+)',dump,re.M)
        names = sorted({s for s in names if 'faiss@@' in s and not s.startswith('??_')})
        if not any(s.startswith('?search@HNSW@faiss@@') for s in names):
            raise ValueError('matching Faiss C++ exports are required')
        (output/'search.def').write_text('LIBRARY '+library.name+'\nEXPORTS\n'+'\n'.join(names)+'\n','ascii')
        subprocess.run([tool('lib.exe'),'/nologo','/machine:x64','/def:search.def','/out:search.lib'],
                       env=env,cwd=output,check=True)
        library = output/'search.lib'
    subprocess.run([tool('cl.exe'),'/nologo','/utf-8','/std:c++20','/O2','/MD','/EHsc','/DNDEBUG','/LD',
                    '/I'+str(headers),source,'/link',library,'/OUT:'+target+'.dll'],env=env,cwd=output,check=True)
    return output/(target+'.dll')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headers',type=Path,required=True,help='directory containing faiss/Index.h')
    parser.add_argument('--library',type=Path,help='matching shared library or MSVC import library')
    parser.add_argument('--vcvars',type=Path,help='Windows x64 vcvars64.bat, optional in a developer shell')
    parser.add_argument('--out',type=Path,required=True)
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument('--topology',action='store_true',help='build the separate five-path diagnostic')
    target_group.add_argument('--mixed',action='store_true',help='build the mixed shoe diagnostic')
    args = parser.parse_args()
    import faiss
    if faiss.__version__!='1.15.1':
        raise ValueError('build against the matching 1.15.1 headers and library')
    library = args.library or Path(faiss.__file__).parent/'faiss.dll'
    headers,library,dest = args.headers.resolve(),library.resolve(),args.out.resolve()
    if not (headers/'faiss/Index.h').is_file() or not library.is_file():
        raise ValueError('supply the source directory and shared library of Faiss 1.15.1')
    dest.mkdir(exist_ok=True,parents=True)
    target = 'topology' if args.topology else 'mixed' if args.mixed else 'prefix'
    source = SRC if target=='prefix' else SRC.with_name(f'prefix_{target}.cpp')
    if os.name=='nt':
        binary = windows(headers,library,dest,args.vcvars,source,target)
    else:
        if platform.system()!='Linux':
            raise ValueError('build on Windows x64 or Linux with a matching Faiss C++ installation')
        binary = dest/(target+'.so')
        subprocess.run([shutil.which('g++') or 'g++','-std=c++20','-DNDEBUG','-fPIC','-O3','-shared',
                        '-I'+str(headers),source,library,'-Wl,-z,defs','-Wl,-rpath,'+str(library.parent),
                        '-o',binary],check=True,cwd=dest)
    print(binary)


if __name__=='__main__':
    main()
