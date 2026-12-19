"""Build only the room convolution from checked-in source. No downloads."""
from pathlib import Path
from hashlib import sha256
import os,subprocess,shutil,sys
HERE=Path(__file__).resolve().parent

def build(source='partition'):
    if source not in {'sampler','hall','partition'}:raise ValueError('Unknown native module')
    SRC=HERE/(source+'.cpp')
    digest=sha256(SRC.read_bytes()+b'48k-f32-avx2-v1').hexdigest()[:18]
    base=Path(os.environ.get("RECITAL_RUNTIME_CACHE", HERE.parents[1]/"output"/"cache"))
    directory=base/'native'/digest
    directory.mkdir(parents=True,exist_ok=True)
    output=directory/(source+('.dll' if os.name=='nt' else '.so'))
    if output.exists():return output
    tmp=output.with_name(source+'_'+str(os.getpid())+output.suffix)
    if os.name=='nt':
        # The only command in this local batch file uses the Visual C++ toolchain.
        files=[]
        for key in ('ProgramFiles(x86)','ProgramFiles'):
            if key in os.environ:files.extend((Path(os.environ[key])/'Microsoft Visual Studio').glob('*/*/VC/Auxiliary/Build/vcvars64.bat'))
        if not files and not shutil.which('cl.exe'):raise RuntimeError('Direct monitoring needs Visual Studio Build Tools with desktop C++.')
        cmd=directory/('build_'+str(os.getpid())+'.cmd')
        prologue='@echo off\n'
        if files:prologue+='call "'+str(sorted(files)[-1])+'" >nul\nif errorlevel 1 exit /b 1\n'
        opts='/nologo /std:c++17 /O2 /fp:precise /arch:AVX2 /EHsc /openmp /LD /MD'
        cmd.write_text(prologue+f'cl {opts} "{SRC}" /Fe:"{tmp.name}" /Fo:"{tmp.stem}.obj"\n',encoding='mbcs')
        subprocess.run([os.environ['COMSPEC'],'/d','/c',cmd.name],cwd=directory,check=True)
    else:subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-mavx2','-mfma','-fopenmp','-fPIC','-shared',str(SRC),'-o',str(tmp)],cwd=directory,check=True)
    if not output.exists():tmp.replace(output)
    return output
if __name__=='__main__':print(build(sys.argv[1] if len(sys.argv)>1 else 'partition'))
