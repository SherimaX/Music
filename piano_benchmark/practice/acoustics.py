"""Full CPU monitoring with the project's original hall, pedal-excited
bridge, five microphones, stereo EQ and dynamics. No GPU context is opened.
A local oneMKL runtime with its FFTW-compatible interface is used on Windows.
"""
from __future__ import annotations
import sys,ctypes as C,ctypes.util,os
from pathlib import Path
from time import perf_counter
from monitor import require
import numpy as np
from scipy import signal,fft


def make_ir():
    return np.load(Path(__file__).with_name("hall.npz"), allow_pickle=False)

from monitor import Direct,RATE,filters
from build import build

def aligned(shape,dtype='f'):
    count=int(np.prod(shape))
    buf=np.empty(count+16,dtype=dtype)
    off=(-buf.ctypes.data%64)//buf.itemsize
    return buf[off:off+count].reshape(shape)
def impulses():
    z=np.zeros(6912);z[0]=1.
    ir=signal.sosfilt(filters(),z).astype('f')
    with make_ir() as hall:
        raw=[*hall['strings'].T,ir]
        for name in ['near','far']:
            a=signal.fftconvolve(hall[name],ir[None,None,:],axes=-1)
            raw.extend(a.reshape(4,-1))
    return raw

def partitions(n):
    hop=n//2
    raw=impulses()
    count=np.array([(len(raw[i])+hop-1)//hop for i in (0,2,3,7)],dtype=np.int32)
    require(1<=min(count)<=max(count)<=32 and max(count)==count[-1],'Unsupported partitions.')
    rows=[]
    for i,x in enumerate(raw):
        size=count[0 if i<2 else 1 if i==2 else 2 if i<7 else 3]
        z=np.zeros((size,n//2+8),'c8')
        block=np.pad(np.asarray(x,'f'),(0,size*hop-len(x))).reshape(size,hop)
        z[:,:n//2+1]=fft.rfft(block,n)/n
        rows.append(z)
    return np.vstack(rows),count

def spectra(n):
    raw=impulses()
    a=np.zeros((len(raw),n//2+8),'c8')
    for i,x in enumerate(raw):
        require(len(x)<=131073,'IR exceeded the overlap.')
        a[i,:1+n//2]=fft.rfft(x,n)/n
    return a
def runtime():
    candidates=[Path(sys.prefix)/'Library'/'bin'/n for n in ['mkl_rt.2.dll','mkl_rt.dll']]
    path=next((str(x) for x in candidates if x.is_file()),None)
    if not path:
        path = os.environ.get("PEARL_FFTW") or ctypes.util.find_library("fftw3f")
    if not path:raise RuntimeError('Full monitoring needs the oneMKL runtime or libfftw3f.')
    return C.CDLL(path)
class Hall(Direct):
    mode='CPU five microphones + full bridge and room IRs'
    def __init__(self,workers=12,n=32768,packet=24):
        start=perf_counter()
        super().__init__(workers)
        self.nfft=n
        require(isinstance(n,int) and 8192<=n<=1048576 and n%16==0,'Unsupported FFT size.')
        P,I,F=C.c_void_p,C.c_int,C.c_float
        args=(P,P,I,I,P,P,P,P,I,I,P,P,P,F,F,P,P)
        if n<196608:
            require(isinstance(packet,int) and 1<=packet<=2048,'Invalid packet length.')
            self.ir,self.parts=partitions(n)
            self.extra=(self.parts.ctypes.data,packet)
            self.kernel=C.CDLL(str(build('partition'))).studio48
            self.kernel.argtypes=args+(P,I)
            self.area=(4+2*int(self.parts[-1]))*(n+16)*workers
        else:
            self.ir=spectra(n)
            self.extra=()
            self.kernel=C.CDLL(str(build('hall'))).hall48
            self.kernel.argtypes=args
            self.area=6*(n+16)*workers
        self.kernel.restype=I
        self.rt=rt=runtime()
        self.deleter=rt.fftwf_destroy_plan
        self.deleter.argtypes=P,
        self.deleter.restype=None
        self.calls=(P*2)()
        self.handles=(P*(2*workers))()
        # Scratch and spectra are aligned for the selected FFT implementation.
        x=aligned(n);y=aligned(n+16)
        for j,kind in enumerate(['r2c','c2r']):
            f=getattr(rt,'fftwf_plan_dft_'+kind+'_1d')
            f.restype=P;f.argtypes=I,P,P,C.c_uint
            self.calls[j]=C.cast(getattr(rt,'fftwf_execute_dft_'+kind),P)
            for i in range(workers):
                u,v=(x,y) if not j else (y,x)
                h=f(n,u.ctypes.data,v.ctypes.data,64)
                require(h,'Could not plan the room response.')
                self.handles[2*i+j]=h
        self.seconds=perf_counter()-start
    def close(self):
        hs=getattr(self,'handles',())
        for i,h in enumerate(hs):
            if h:self.deleter(h);hs[i]=None
    def __del__(self):self.close()
    def buffer(self,n,frames):
        grow=frames>self.capacity
        super().buffer(n,frames)
        if grow:
            self.early=np.empty_like(self.pcm);self.late=np.empty_like(self.pcm)
            self.work=aligned(self.area+2*self.capacity)
            self.work[:self.area].fill(0)
    def room(self,a,dry,near=-15.85,far=-12.1):
        t=np.zeros(4);self.energy=np.empty(5)
        pd=np.ascontiguousarray(a.pedal,dtype=np.float32)
        require(dry.dtype==np.float32 and dry.flags.c_contiguous and dry.shape==(len(dry),2) and len(dry)<=self.capacity and self.handles[0] and np.isfinite(pd).all() and pd.min()>=0.,'Invalid hall input.')
        v=self.kernel(self.calls,self.handles,self.nfft,self.workers,self.ir.ctypes.data,self.work.ctypes.data,dry.ctypes.data,
                      pd.ctypes.data,len(pd),len(dry),self.pcm.ctypes.data,self.early.ctypes.data,self.late.ctypes.data,near,far,t.ctypes.data,self.energy.ctypes.data,*self.extra)
        require(v==0 and np.isfinite(self.energy).all(),'Room computation failed.')
        self.timing.update(bridge=t[0],pedal=t[1],room_eq=t[2],combine=t[3])
        return self.pcm[:len(dry)]
