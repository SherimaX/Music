"""Forward-only projection of completed port histories with bounded buffers.
The 1 kHz plate exchange belongs to the solver. There is no path back to it
from these recording microphones. Reduce the courses in the original order.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from scipy import fft,signal
import numba
import pearl_field as pf
import shared_piano as phys
import slip,ringout
from coupled import interleave,queue
from rolling import Rolling

def ordered(pool,fn,items,limit):
    it=iter(items)
    q=deque()
    for _ in range(limit):
        try:q.append(pool.submit(fn,next(it)))
        except StopIteration:break
    while q:
        value=q.popleft().result()
        try:q.append(pool.submit(fn,next(it)))
        except StopIteration:pass
        yield value

@numba.njit(cache=True,nogil=True)
def snapshot(src,out,width,roll,longitudinal):
    # Read each sample once, round once. Only the next solver block can
    # write to src. The receiver has finished reading the previous out.
    for row in range(4):
        scale=roll if row==2 else longitudinal if row==3 else 1.
        for i in range(width):
            out[row,i]=src[row,48+i]*scale
            src[row,48+i]=0.


@numba.njit(cache=True,nogil=True)
def mix(wide,far,first,second,p,f,g,a,b):
    # Preserve the old float32 multiply then add, including course order.
    for i in range(p.shape[1]):
        far[i]+=g*p[0,i]
        for ch in range(2):
            wide[i,ch]+=g*p[ch+1,i]
            first[i,ch]+=a*f[i,ch]
            if b!=0.:
                second[i,ch]+=b*f[i,ch]


class Receiver(pf.Pair):
    def prepare(self,k,at,y,sliding=False):
        width=len(y) if sliding else y.shape[1]
        if width<1:return None
        if at+width>self.samples:raise ValueError('Pressure beyond take')
        tail=self.tail[k]
        if not y.any() and not tail.any() and not self.z[k].any():return None
        if sliding:
            h=fft.rfft(y.astype('f'),self.nfft)
            spec=self.ir[k][3]*h
        else:
            h=fft.rfft(y.astype('f',copy=False),self.nfft,axis=-1)
            spec=np.einsum('is,ics->cs',h,self.ir[k],optimize=False)
        p=fft.irfft(spec,self.nfft,axis=-1)
        p[:,:self.overlap]+=tail
        tail[:]=p[:,width:width+self.overlap]
        x=p[1:3,:width].T
        transfer=ringout.filter_pair if sliding else signal.sosfilt
        f,self.z[k]=transfer(self.sos[k],x,axis=0,zi=self.z[k])
        return k,at,p[:,:width],f
    def add(self,item):
        if item is None:return
        k,at,p,f=item
        self.jobs+=1
        sl=slice(at,at+p.shape[1])
        g=float(self.gain[k-21])
        ch=self.channel[k-21]
        if self.direct is None:
            weights=pf.weights(k)
            i,a=weights[0]
            j,b=weights[1] if len(weights)>1 else (i,0.)
            mix(self.wide[sl],self.far[ch,sl],self.field[i,sl],self.field[j,sl],
                p,f,np.float32(g),np.float32(a*g*pf.share(k)),np.float32(b*g*pf.share(k)))
            return
        self.wide[sl]+=g*p[1:3].T
        self.far[ch,sl]+=g*p[0]
        if self.direct is not None:
            self.direct[sl]+=p[1:3].T
            self.hall[ch,sl]+=p[0]
        for b,u in pf.weights(k):
            self.field[b,sl]+=float(u*g*pf.share(k))*f
    def capture(self,take,start,end):
        # On return the port arrays are owned by the solver again. Multiply
        # in double precision before rounding to the receiver's 32-bit input.
        result=[]
        for q in take.courses:
            width=48*(end-start)
            buf=self.buffers[q.key-21]
            snapshot(q.ports,buf,width,take.voice.roll,take.voice.longitudinal)
            result.append((q.key,start*48,buf[:,:width]))
        return result
    def consume(self,pool,batch,workers):
        start=perf_counter()
        for a in ordered(pool,lambda v:self.prepare(*v),batch,workers*2):
            self.add(a)
        return perf_counter()-start
    def tails(self,take,pool,workers):
        if not take.voice.shear_drive:return
        step=take.chunk*48
        def one(q):
            # This state belongs only to this course. Process its cells in
            # order, carrying filter state and FFT overlap even in silence.
            self.reset(q.key)
            wave=np.zeros(self.samples)
            for at,f in zip(q.arrivals,q.forces):
                a=max(0,int(at)-480)
                b=min(self.samples,int(at)+624)
                wave[a:b]+=f[a-at+480:b-at+480]
            tangential=slip.longitudinal(q.key,q.g,wave,q.stats,take.voice)
            if tangential is None:return []
            tangential*=-take.voice.shear_drive
            return [self.prepare(q.key,a,tangential[a:a+step],True)for a in range(0,self.samples,step)]
        for result in ordered(pool,one,(q for q in take.courses if q.g),workers):
            for item in result:self.add(item)

class Prepared:
    """One immutable installation, one FFT size, sequential offline auditions."""
    def __init__(self, model):
        self.model=model
        self._plate=self._fft=None
        self._size=0

    def operator(self,engine,voice,cfg,keys):
        if (engine is not self.model.piano.engine or voice is not self.model.piano.setup.voice
                or cfg != self.model.plate or keys != tuple(range(21,109))):
            raise ValueError('Use a new preparation for a different instrument')
        if self._plate is None:
            self._plate=phys.plate.prepare(engine.board,voice,cfg,keys)
        mask,op,stats=self._plate
        return mask,op,stats.copy()

    def spectra(self,engine,nfft):
        if engine is not self.model.piano.engine:raise ValueError('Different engine')
        if nfft==self._size:return self._fft
        self._fft=None

    def keep(self,nfft,ir,sos):
        self._size=nfft
        self._fft=ir.copy(),sos.copy()

def start(model,action,threads=4,mics=3,*,prepared,progress=None,chunk=2048):
    start_time=perf_counter()
    action.check(model)
    if threads<1 or mics<1:
        raise ValueError('Use positive thread counts')
    # Launch the pool only after instrument and JIT setup. An existing
    # serial initializer may configure the environment during imports.
    keys=action.events
    notes=[(float(r[14]),int(r[0]),float(r[16]),float(r[15]))for r in keys]
    n=int(np.ceil(action.descriptor().seconds*1000))
    instrument=model.piano
    core=phys.setup(instrument.engine,instrument.setup.voice,notes,action.pedal[:n].astype(float),
        (action.t[:n],action.x[:n]),model.plate,chunk=chunk,soft=None if action.soft is None else action.soft[:n],
        prepared=prepared,native=action.meta.get('physical_contacts')==1)
    mic=Receiver(core,model.energy,detail=False,prepared=prepared)
    mic.buffers=np.empty((88,4,48*core.chunk),'f')
    delayed=Rolling(mic,core) if core.chunk>=85 else None
    if threads>=6 and core.spec.get('bands',0)>=threads:
        import bands
        advance=bands.weave
        args=bands.layout(core,threads)
    else:
        advance=interleave
        args=(queue(core,threads),)
    z=core.solve
    external=action.meta.get('wire_impulses',())
    if external:
        import wire_port
        schedule=deque(wire_port.schedule(core,external))
    setup=perf_counter()-start_time
    solving=record=wait=snap=0.
    original=numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        with ThreadPoolExecutor(mics)as pool,ThreadPoolExecutor(1)as reduction:
            pending=None
            for a in range(0,core.ms,core.chunk):
                b=min(a+core.chunk,core.ms)
                t=perf_counter()
                cursor=a
                while external and schedule and schedule[0][0]<b:
                    when,changes=schedule.popleft()
                    if cursor<when:advance(cursor,when,*args,*z)
                    wire_port.apply(core,changes)
                    cursor=when
                advance(cursor,b,*args,*z)
                core.clock=b
                solving+=perf_counter()-t
                mid=perf_counter()
                if pending is not None:record+=pending.result()
                wait+=perf_counter()-mid
                mid=perf_counter()
                batch=mic.capture(core,a,b)
                if delayed:
                    pending=reduction.submit(delayed.receive,mic,pool,mics,ordered,batch,a,b)
                else:pending=reduction.submit(mic.consume,pool,batch,mics)
                if progress is not None:progress(b,solving,record,core.ms)
                snap+=perf_counter()-mid
            mid=perf_counter()
            record+=pending.result()
            wait+=perf_counter()-mid
            for course in core.courses:phys.impulse(course)
            tail=perf_counter()
            if delayed:delayed.finish(mic,pool,mics,ordered)
            else:mic.tails(core,pool,mics)
            finish=perf_counter()
            mic.finish(core,instrument.setup.room)
    finally:numba.set_num_threads(original)
    del mic.buffers
    end=perf_counter()
    return core,mic,dict(total=end-start_time,setup=setup,physics=solving,recording=record,
        blocking=wait,copy=snap,friction=finish-tail,room=end-finish,jobs=mic.jobs,plate=core.spec,
        tangential=delayed.time if delayed else finish-tail,exact_replays=delayed.hits if delayed else 0,
        channels=mics,threads=threads,seconds=core.ms/1000,solver=advance.py_func.__name__)
