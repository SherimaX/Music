"""Couple nearly coincident partials across keys, in both directions.

One coherent transverse coordinate per unison and partial. The independent
solver keeps both polarisations, individual strings and the actual collisions.
Here we advance only the *difference* from those trajectories (with and
without off-diagonal bridge coupling). One step every 4 ms. Scattered waves
can excite the other courses again. There is no feedback to the hammer.

The real part of the rate matrix is a scaled Gram matrix of the plate's mode
shapes. Its exponential cannot create energy in an isolated group. Reactive
terms are symmetric. This is a narrow-band, small-amplitude approximation.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import os
import numpy as np
from numba import njit
from scipy import fft,linalg

import dampers
import piano
import wires

SR = wires.SR


@dataclass(frozen=True)
class Coupling:
    amount: float = .75
    modes: int = 18
    ceiling: float = 3500.
    resolution: float = 1.
    # Even number of ms. The midpoint is an actual string state.
    interval: int = 4
    # Delay the slowly varying envelope as well as the carrier phase.
    causal: bool = False


def clusters(freq,cfg):
    ids = np.argsort(freq)
    i = 0
    while i<len(ids):
        j = i+1
        lo = freq[ids[i]]
        width = cfg.resolution*min(24.,3.2+.009*lo)
        while j<len(ids) and freq[ids[j]]-lo<width:
            j += 1
        if j>i+1:
            yield ids[i:j]
        i = j


def response(ir,key,f):
    # ir shape = keys x paths x samples. Evaluate at the actual poles,
    # not the nearest harmonic of A440.
    z = fft.rfft(ir,65536)
    w = f*65536/SR
    n = w.astype(int)
    u = (w-n)[:,None]
    return z[key,:,n]*(1.-u)+z[key,:,n+1]*u


def transfer(board,k,f,rate,cfg,front=None):
    centre = np.mean(f)
    a = board.shape[k]
    if front is not None:
        a = a+board.front_shape[k]*front[:,None]
    w = 2j*np.pi*centre
    Y = w/(w*w+2*w*board.alpha+(2*np.pi*board.f)**2)/board.mass
    port = (a*Y)@a.T
    # Use the same driving-point rates as the independent solve. Retain the
    # cross-correlations of the real modes when adding line and pin loading.
    q = np.sqrt(rate.real/np.maximum(1.e-20,np.diag(port).real))
    spread = q[:,None]*q
    cross = spread*port.real+1j*board.timber.dispersion*spread*port.imag
    np.fill_diagonal(cross,0.)
    if (np.abs(f[:,None]-f)>90.).any():
        raise ValueError("Frequency group too wide")
    matrix = np.diag(rate)+cfg.amount*cross
    dt = cfg.interval*.001
    C = linalg.expm(-matrix*dt)
    if np.linalg.norm(C,ord=2)>1.+1.e-10:
        raise ArithmeticError("Non-passive bridge scattering")
    return C


@lru_cache(2)
def bank(board,pickup,voice,cfg):
    if (not 0<=cfg.amount<=1 or cfg.interval not in (2,4,6,8)
            or cfg.ceiling>=SR*.45 or not 0<cfg.modes<=96):
        raise ValueError("Invalid coupling")
    # The independently ringing courses only need the wire geometry,
    # termination ratio and pad absorption. Defer the two-axis, retained
    # bridge calculation until a course is actually struck.
    bare = replace(voice,feedback=())
    keys,rows,_ = wires.regulated(voice)
    two = hasattr(board,'front_shape')
    entries = []
    for k,ww in keys.items():
        w0 = ww[0]
        L,p,mu,f,T,B = rows[w0['member']]
        n = np.arange(1,cfg.modes+1)
        hz,port,_ = wires.partials(k,voice,n)
        keep = hz<cfg.ceiling
        n,hz = n[keep],hz[keep]
        if not len(n):
            continue
        coef = len(ww)*port[keep]*wires.coupling_gain(f,hz,voice)
        loss = wires.internal_loss(k,hz,2*np.pi*hz,mu,w0,n,B,voice)
        block = None
        ratio = np.zeros(len(n))
        if two:
            block,_ = wires.modes(k,bare)
            ratio = block[-1][:len(n)]
            diag = coef*board.mobility(k,hz,ratio)
        else:
            diag = coef*board.mobility(k,hz)
        wool = np.zeros(len(n))
        if k<=dampers.LAST:
            if block is None:
                block,_ = wires.modes(k,bare)
            wool = block[10].sum(axis=1).mean(axis=0)[:len(n)]*1000.
        for j in range(len(n)):
            entries.append((k-21,j,hz[j],np.sqrt(coef[j]),loss[j],wool[j],
                            diag[j].real,diag[j].imag,ratio[j]))
    k,n,f,gain,loss,stop,x,y,ratio = np.asarray(entries).T
    k,n = k.astype(int),n.astype(int)
    diag = x+1j*y
    group = list(clusters(f,cfg))
    active = np.sort(np.concatenate(group))
    if not len(active):
        raise ValueError("No partials within coupling distance")
    sparse = []
    for idx in group:
        H = transfer(board,k[idx],f[idx],diag[idx],cfg,ratio[idx] if two else None)
        jj = np.searchsorted(active,idx)
        sparse.extend((a,b,z) for a,row in zip(jj,H) for b,z in zip(jj,row))
    sparse.sort()
    i,j,z = zip(*sparse)
    p = np.r_[0,np.cumsum(np.bincount(i))]
    q = np.array(j,dtype=np.int64)
    values = np.asarray(z)
    k,n,f,gain,loss,stop,diag = (a[active] for a in (k,n,f,gain,loss,stop,diag))
    dt = cfg.interval*.001
    spin = np.exp(2j*np.pi*f*dt)
    half = np.exp((2j*np.pi*f-loss)*(.5*dt))
    self_step = np.exp(-dt*diag)
    press = response(board.ir[:,None,:],k,f)
    if pickup is not None:
        press = np.hstack([press,response(pickup.ir,k,f)])
    if two:
        front = response(board.front_ir[:,None,:],k,f)
        if pickup is not None:
            front = np.hstack([front,response(pickup.front_ir,k,f)])
        press += ratio[active,None]*front
    bus = np.argmin(abs(piano.ANCHORS[:,None]-(k+21)),axis=0)
    return k,n,f,gain,stop,p,q,values,spin,half,self_step,press,bus


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")),fastmath=True)
def scatter(state,signal,damp,inv,own,rate,ptr,ids,C,half,spin,self_step,pos,dt):
    # Strang split. Internal rotation and felt appear on both sides of
    # the collective step. Subtract the uncoupled solution exactly once.
    n,m = signal.shape
    transient = np.empty(n,np.complex128)
    atten = np.empty(n,np.complex128)
    up = np.empty(n,np.complex128)
    head = np.empty((n,m),np.complex64)
    change = np.empty_like(head)
    for t in range(m):
        for a in range(n):
            h = half[a]
            g = damp[own[a],t+pos]
            if g>0.:
                h *= np.exp(-.5*dt*g*rate[a])
            atten[a] = h
            z = signal[a,t]*inv[a]
            up[a] = z
            transient[a] = state[a]*h+z
        for a in range(n):
            z = 0.j
            for b in range(ptr[a],ptr[a+1]):
                z += C[b]*transient[ids[b]]
            z = atten[a]*(z-up[a]*self_step[a])
            if abs(z.real)+abs(z.imag)<1.e-22:
                z = 0.j
            head[a,t] = state[a]
            change[a,t] = z*np.conj(spin[a])-state[a]
            state[a] = z
    return head,change


class Network:
    def __init__(self,engine,voice,config,pedal,controls,notes):
        self.config = config
        self.dt = config.interval
        self.samples = len(pedal)*48
        self.hop = 48*self.dt
        self.blocks = (self.samples+self.hop-1)//self.hop
        self.engine = engine
        (self.k,self.n,self.f,self.gain,self.rate,self.ptr,self.ids,self.C,self.spin,
         self.half,self.self_step,self.press,self.bus) = bank(engine.board,engine.pickup,
                                                             voice,config)
        self.damp = np.zeros((88,self.blocks),np.float32)
        self.incoming = {}
        by_key = dict(piano.groups(notes,False))
        # The played keys supply their actual head trajectory in input().
        for k in range(21,dampers.LAST+1):
            if k in by_key:
                continue
            if controls is None:
                path = np.zeros(len(pedal))
            else:
                path = dampers.key_lane([],len(pedal),(controls[0],controls[1][:,k-21]))
            self.load(k,dampers.motion(k,path,pedal,voice.contact))

    def load(self,k,motion):
        if k<=dampers.LAST:
            rest = dampers.heads()[k].rest
            grip = np.sqrt(np.clip(1.-motion[:,0]/rest,0.,1.25**2))
            d = self.dt
            self.damp[k-21] = np.pad(grip,(0,-len(grip)%d),mode='edge').reshape(-1,d).mean(1)

    def input(self,k,motion):
        self.load(k,motion)
        sel = np.flatnonzero(self.k==k-21)
        n = self.n[sel]
        y = np.zeros((0 if len(n)==0 else n.max()+1,self.blocks),np.complex64)
        self.incoming[k] = (sel,n,y)
        return y,self.dt

    def render(self):
        n = len(self.k)
        shape = (self.blocks*self.hop,)
        out = np.zeros((4,*shape),np.float32)
        mic = np.zeros((*shape,2),np.float32) if self.press.shape[1]>1 else None
        # The output basis is real and local to each independent bus.
        # Compute only the modes that carry a significant returned wave.
        phase = 2j*np.pi*self.f[:,None]*np.arange(self.hop)/SR
        basis = np.exp(phase).astype('complex64')
        project = np.stack([basis.real,-basis.imag],axis=1).reshape(-1,self.hop)
        slope = project*np.arange(self.hop,dtype='f')/self.hop
        state = np.zeros(n,np.complex128)
        coef = (self.press*self.gain[:,None]).astype('complex64')
        # A new scattering step cannot be observed before its midpoint.
        # Response() already evaluates the *phase* of the transfer. Delay
        # the envelope too, rotating back by the corresponding carrier
        # angle to avoid counting the same phase shift twice.
        delay = self.hop//2 if self.config.causal else 0
        arrival = 0
        if delay:
            if mic is not None:
                pickup = self.engine.pickup
                if hasattr(pickup,'flight'):
                    arrival = int(pickup.flight)
                else:
                    # For older presets use the leading tap of the direct
                    # source as an estimate of the earliest wavefront.
                    path = abs(self.engine.hall.direct).max(axis=(0,1))
                    arrival = int(np.argmax(path>.005*path.max()))
            delays = np.full(coef.shape[1],delay)
            delays[1:] += arrival
            coef *= np.exp((2j*np.pi/SR)*self.f[:,None]*delays).astype('complex64')
        for a in range(0,self.blocks,256):
            b = min(a+256,self.blocks)
            incoming = np.zeros((n,b-a),np.complex64)
            for sel,num,wave in self.incoming.values():
                incoming[sel] = wave[num,a:b]
            head,delta = scatter(state,incoming,self.damp,1./self.gain,self.k,self.rate,
                    self.ptr,self.ids,self.C,self.half,self.spin,self.self_step,a,.001*self.dt)
            use = np.maximum(np.max(abs(head),axis=1),np.max(abs(delta),axis=1))>1.e-12
            def add(idx,mult,out):
                if not len(idx):
                    return
                g = coef[idx,mult,None]
                p = (head[idx]*g).T.copy().view('f')
                q = (delta[idx]*g).T.copy().view('f')
                sel = np.column_stack([2*idx,2*idx+1]).ravel()
                pressure = p@project[sel]+q@slope[sel]
                out[a*self.hop:b*self.hop] = pressure.ravel()
            for bus in range(4):
                add(np.flatnonzero(use&(self.bus==bus)),0,out[bus])
            if mic is not None:
                for j in range(2):
                    add(np.flatnonzero(use),j+1,mic[:,j])
        if delay:
            def move(buffer,n):
                if n>=len(buffer):
                    buffer.fill(0.)
                else:
                    # Backward iteration bounds scratch storage even for
                    # long concert takes.
                    for stop in range(len(buffer),n,-65536):
                        start = max(n,stop-65536)
                        buffer[start:stop] = buffer[start-n:stop-n].copy()
                    buffer[:n] = 0.
            for y in out:
                move(y,delay)
            if mic is not None:
                move(mic,delay+arrival)
        return out[:,:self.samples],None if mic is None else mic[:self.samples]
