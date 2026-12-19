"""Undriven strings listening through the shared bridge.
One scattering pass. Each receiver sees an approximation to the off-diagonal
mobility of the board at its own resonances, less its own excitation.

A 5 ms hop gives 200 envelope updates/s. The complex rotations retain the
actual partial frequencies. The output follows the end of each analysis
window so a later strike cannot excite a string early.
"""
import os
from functools import lru_cache
import numpy as np
from numba import njit
from scipy import fft

import dampers
import piano
import wires

SR = piano.SR
HOP = 240
NFFT = HOP*4
FEED = np.array([26,36,44,52,60,68,77,86,96,105])


WINDOW = (.5-.5*np.cos(2*np.pi*np.arange(2*HOP)/(2*HOP))).astype('f')
ROTATE = np.array([1,1j,-1,-1j],np.complex64)[np.arange(NFFT//2+1)%4]*(2./SR)


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")),fastmath=True)
def project(spec,bins,frac,transfer,dst):
    for row in range(len(bins)):
        k = bins[row]
        lo,hi = np.float32(1.)-frac[row,0],frac[row,0]
        c = transfer[row]
        for t in range(spec.shape[1]):
            dst[row,t] += (spec[k,t]*lo+spec[k+1,t]*hi)*c


def bin_response(wave,bin_index,fraction,i,j,dst=None,transfer=None):
    """Project a real force onto positively rotating resonances."""
    cells = wave[i*HOP:(j+1)*HOP]
    frames = np.lib.stride_tricks.sliding_window_view(cells,2*HOP)[::HOP]
    if dst is None:
        dst = np.zeros((len(bin_index),j-i),np.complex64)
        transfer = np.ones(len(bin_index),np.complex64)
    if not cells.any():
        return dst
    # Do not move the unused 5.8 to 24 kHz bins around. Keep the time
    # dimension contiguous and reuse the destination across all feeders.
    n = bin_index.max()+2
    spec = fft.rfft(frames*WINDOW,NFFT,axis=1)[:,:n]
    spec *= ROTATE[:n]
    project(np.ascontiguousarray(spec.T),bin_index,fraction,transfer,dst)
    return dst


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")),fastmath=True)
def advance(z,drive,step,spin,pressure,owner,opened,at):
    # z is a receiver's coherent force, in the same convention as wires.py.
    out = np.empty((z.size*2,drive.shape[1]),np.float32)
    slope = np.empty_like(out)
    for n in range(len(z)):
        u = z[n]
        k = owner[n]
        for i in range(drive.shape[1]):
            q = opened[k,i+at]
            old = u*spin[n]
            u = step[n]*(u+drive[n,i]*q)*q
            if abs(u.real)+abs(u.imag)<1.e-24:
                u = 0j
            x = old*pressure[n]
            dx = (u-old)*pressure[n]
            out[n*2,i] = x.real
            out[n*2+1,i] = x.imag
            slope[n*2,i] = dx.real
            slope[n*2+1,i] = dx.imag
        z[n] = u
    return out,slope


@lru_cache(2)
def receiver_bank(board,voice):
    keys,rows,_ = wires.regulated(voice)
    freq,coef,loss,owners = [],[],[],[]
    for k,members in keys.items():
        L,p,mu,f,T,B = rows[members[0]['member']]
        n = np.arange(1,19)
        g,port,_ = wires.partials(k,voice,n)
        n = n[g<5700.]
        g = g[:len(n)]
        owners.extend([k-21]*len(n))
        freq.extend(g)
        coef.extend(len(members)*port[:len(n)]*wires.coupling_gain(f,g,voice))
        loss.extend(wires.internal_loss(k,g,2*np.pi*g,mu,members[0],n,B,voice))
    k,f,gamma,air = np.array(owners),np.array(freq),np.array(coef),np.array(loss)
    # Characteristic impedance of the maple bridge in series with the panel.
    zb = board.line_load(f)
    transfer = np.empty((len(FEED),len(k)),np.complex64)
    local = np.empty(len(k),np.complex128)
    sites = board.shape[FEED-21]
    for j in range(0,len(k),96):
        r = slice(j,j+96)
        w = 2j*np.pi*f[r,None]
        y = w/(w*w+2*board.alpha*w+(2*np.pi*board.f)**2)/board.mass
        u = board.shape[k[r]]
        point = (u*u*y).sum(axis=1)
        remote = (sites*sites)@y.T
        cross = sites@(u*y).T
        # Loading factors for both ports preserve reciprocity.
        scale = np.sqrt(1+zb[r]*point)*np.sqrt(1+zb[r]*remote)
        transfer[:,r] = -cross*gamma[r]/scale
        local[r] = gamma[r]*point/(1+zb[r]*point)
    adjust = 1+(board.timber.low_conductance-1)/(1+(f/530.)**4)
    local = adjust*(local.real+1j*board.timber.dispersion*local.imag)
    transfer *= adjust
    if (local.real<0).any():
        raise ArithmeticError("Receiver gained energy from a passive termination")
    # Complex velocity -> pressure conversion at the actual frequency.
    spec = fft.rfft(board.ir,65536)
    bins = f*65536/SR
    n = bins.astype(int)
    pressure = spec[k,n]*(n+1-bins)+spec[k,n+1]*(bins-n)
    step = np.exp((2j*np.pi*f-air-local)*HOP/SR)
    lag = np.exp(2j*np.pi*f*HOP/SR)
    t = np.arange(HOP)/SR
    phase = np.outer(2*np.pi*f,t)
    basis = np.stack([np.cos(phase),-np.sin(phase)],axis=1).reshape(-1,HOP).astype('f')
    return k,f,transfer,step,lag,pressure,basis


class Strings:
    def __init__(self,board,voice,pedal,controls,notes):
        self.owner,self.freq,self.transfer,self.step,self.lag,self.pressure,self.basis = receiver_bank(board,voice)
        b = self.freq*NFFT/SR
        self.bin = b.astype(int)
        self.fraction = (b-self.bin).astype('f')[:,None]
        self.ms = len(pedal)
        self.steps = (self.ms+4)//5
        self.forces = np.zeros((len(FEED),(self.steps+2)*HOP),np.float32)
        self.own = {}
        self.open = np.ones((88,self.steps),np.float32)
        by_key = dict(piano.groups(notes,False))
        self.ramp = self.basis*(np.arange(HOP,dtype='f')/HOP)
        for k in range(21,dampers.LAST+1):
            lane = (controls[0],controls[1][:,k-21]) if controls is not None else None
            events = by_key.get(k,[])
            if lane is None and not events:
                depth = np.zeros(self.ms)
            else:
                depth = dampers.key_lane(events,self.ms,lane)
            path = dampers.motion(k,depth,pedal,voice.contact)[:,0]
            # Intermittent contact limits the much smaller sympathetic motion.
            head = dampers.heads()[k]
            x = np.clip(path/(head.rest*1.1),0.,1.)
            rate = np.interp(k,[21,40,60,80,91],[18.,40.,105.,235.,385.])
            close = np.exp(-rate*(1.-x)*.001*voice.wool)
            self.open[k-21] = np.pad(close,(0,-self.ms%5),mode='edge').reshape(-1,5).prod(1)
        self.bus = np.abs(piano.ANCHORS[:,None]-(self.owner+21)).argmin(axis=0)

    def add(self,key,wave):
        group = np.argmin(abs(FEED-key))
        self.forces[group,:len(wave)] += wave
        idx = np.flatnonzero(self.owner==key-21)
        buf = np.zeros(self.forces.shape[1],np.float32)
        buf[:len(wave)] = wave
        s = np.empty((len(idx),self.steps),np.complex64)
        bins,frac = self.bin[idx],self.fraction[idx]
        for i in range(0,self.steps,256):
            j = min(i+256,self.steps)
            s[:,i:j] = bin_response(buf,bins,frac,i,j)
        self.own[key] = (idx,group,s)

    def render(self):
        state = np.zeros(len(self.owner),np.complex128)
        out = np.zeros((4,(self.steps+2)*HOP),np.float32)
        for i in range(0,self.steps,512):
            j = min(i+512,self.steps)
            drive = np.zeros((len(self.owner),j-i),np.complex64)
            for g,wave in enumerate(self.forces):
                bin_response(wave,self.bin,self.fraction,i,j,drive,self.transfer[g])
            for idx,g,s in self.own.values():
                drive[idx] -= s[:,i:j]*self.transfer[g,idx,None]
            amp,change = advance(state,drive,self.step,self.lag,self.pressure,self.owner,self.open,i)
            for b in range(4):
                sel = np.flatnonzero(self.bus==b)
                r = slice(sel.min()*2,sel.max()*2+2)
                assert np.all(self.bus[sel.min():sel.max()+1]==b)
                audio = amp[r].T@self.basis[r]+change[r].T@self.ramp[r]
                out[b,(i+2)*HOP:(j+2)*HOP] = audio.reshape(-1)
        return out[:,:self.ms*48].copy()
