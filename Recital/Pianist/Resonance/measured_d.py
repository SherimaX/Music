"""Portable, measured piano. The parameter file contains no recorded pressure.

The causal loads are short wool/steel contact *impulses*, in N s per step.
On a release, damper vibration or pedal the impulse is normalized to one.
Control interpolation, the note length and the common Recital hall remain
those of the original instrument. Nothing in this module depends on a score.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import soxr
if __package__:
    from .rapid_modes import FS, render
else:
    from rapid_modes import FS, render

FORMAT = "Recital/MeasuredD/1"
COUNT = 88 * 20 + 4


def parent(i):
    if i >= 1760 or i % 20 == 0:
        return i
    # Samples of C, D-sharp, F-sharp and A span the three neighbouring keys.
    return 60 * round((i // 20) / 3) + i % 20


def ratio(i):
    cents = 100.0 if i % 20 > 15 else 100.09
    return 2.0 ** (cents * ((i - parent(i)) // 20) / 1200.0)


def validate_layout(slot):
    if slot.dtype != np.int32 or slot.shape != (COUNT,4) or not slot.flags.c_contiguous:
        raise ValueError("Invalid table for the stereo mixer")
    rows = np.arange(COUNT)
    expected = (rows>=1760) | (rows%20==0) | ((rows%20>=3)&(rows%20<=15)) | (
        (rows//20 < 68) & (rows%20>=16) & (rows%20<=18))
    if np.any(slot < 0) or not np.array_equal(slot[:,1]>0,expected):
        raise ValueError("Check complete hammer, release, resonance and pedal coverage")
    live = slot[expected].astype(np.int64)
    if (live[0,0]!=0 or not np.array_equal(live[1:,0],np.cumsum(live[:-1,1]))
        or np.max(live[:,1])>FS*45 or np.min(live[:,1])<1920
        or np.any(live[:,2]>=live[:,1]) or np.sum(live[:,1])>=2**30):
        raise ValueError("Invalid key offsets, lengths or pre-roll")
    return int(live[:,1].sum())


def pack(output,meta,alignment,calibrations,details):
    """Pack the independent measurements, already fitted from isolated notes."""
    slot=np.ascontiguousarray(meta['layout'],np.int32)
    n=validate_layout(slot)
    if meta['rate']!=FS or int(meta['bytes'])!=n*8:
        raise ValueError("Mismatch in source sample rate or layout")
    instruction=np.zeros((COUNT,5),np.int32)
    modes=[]
    impulses=[]
    pm=pf=0
    for i in np.flatnonzero(slot[:,1]):
        if i!=parent(i):continue
        m,f,crop=calibrations(int(i))
        modes.append(m)
        impulses.append(f)
        instruction[i]=pm,len(m),pf,len(f),crop
        pm+=len(m)
        pf+=len(f)
    desc=dict(format=FORMAT,rate=FS,source=meta["source"],
              modification="Reduced stereo damped modes identified on isolated responses. "
                           "Hammer force is from the simulated felt/string contact. "
                           "The recording, score and played event track are not stored.",
              calibration=details,root_count=len(modes),slots=int(np.sum(slot[:,1]>0)))
    payload=dict(manifest=json.dumps(desc,ensure_ascii=False),slot=slot,
                 instruction=instruction,phase=alignment[0],correlation=alignment[1],
                 poles=np.vstack(modes),impulses=np.concatenate(impulses))
    # Validate before and after publishing. Refuse to replace another take.
    Model(payload)
    with Path(output).open('xb')as dest:
        np.savez_compressed(dest,**payload)
    return Model.read(output)


class Model:
    def __init__(self, data):
        self.meta=json.loads(np.asarray(data['manifest']).item())
        if self.meta['format']!=FORMAT or self.meta['rate']!=FS:
            raise ValueError("Unrecognized piano")
        self.slot=np.require(data['slot'],requirements=['C'])
        self.frames=validate_layout(self.slot)
        self.phase=data['phase']
        self.correlation=data['correlation']
        self.poles=data['poles']
        self.impulses=data['impulses']
        self.table=data['instruction']
        if (self.table.shape!=(COUNT,5) or self.table.dtype!=np.int32
            or np.any(self.table<0) or self.phase.shape!=(109,16)
            or self.correlation.shape!=(109,16) or self.phase.dtype!=np.int32
            or np.max(abs(self.phase.astype(float)))>=9600
            or not np.isfinite(self.correlation).all()
            or np.max(abs(self.correlation))>1.00001):
            raise ValueError("Invalid dynamics or offsets")
        if (self.poles.ndim!=2 or self.poles.shape[1]!=6
            or self.impulses.ndim!=1 or not np.isfinite(self.poles).all()
            or np.any(self.poles[:,:2]<=0.) or np.any(self.poles[:,0]>=FS/2.)
            or np.any(self.poles[:,1]>6500.)
            or not np.isfinite(self.impulses).all() or np.any(self.impulses<0.)):
            raise ValueError("Invalid oscillator or load")
        sm=sf=0
        self.roots=[]
        for i in np.flatnonzero(self.slot[:,1]):
            if parent(i)!=i:continue
            p,n,q,k,d=map(int,self.table[i])
            if p!=sm or q!=sf or not 1<=n<=16384 or not 1<=k<=576 or d>=k:
                raise ValueError("Incomplete operating point")
            if not 0.<self.impulses[q:q+k].sum()<=2.:
                raise ValueError("Empty or invalid impact")
            self.roots.append(int(i))
            sm+=n
            sf+=k
        if sm!=len(self.poles) or sf!=len(self.impulses):
            raise ValueError("Inconsistent mode or force dimensions")
        self.path=None
        for a in (self.slot,self.phase,self.correlation,self.table,self.poles,self.impulses):
            a.flags.writeable=False

    @classmethod
    def read(cls, file):
        with np.load(file,allow_pickle=False) as data:
            out=cls(data)
        out.path=Path(file)
        return out

    def parameters(self,i):
        if not 0<=i<COUNT or not self.slot[i,1]:
            raise ValueError("Not a playable register")
        p,n,q,k,d=map(int,self.table[parent(i)])
        return self.poles[p:p+n],self.impulses[q:q+k],d

    def generate(self,i):
        modes,f,crop=self.parameters(i)
        n=int(self.slot[i,1])
        y=render(modes,n,f,crop)
        # Suppress the crop boundaries of the existing instrument.
        y[:36]*=np.sin(np.linspace(0,np.pi/2,36))[:,None]**2
        y[-1920:]*=np.cos(np.linspace(0,np.pi/2,1920))[:,None]**2
        if not np.isfinite(y).all() or np.max(abs(y))>5.:
            raise ValueError(f"Unstable response at {i}")
        return y.astype(np.float32)

    def at_pitch(self,i,base):
        if parent(i)==i:
            return base
        x=soxr.resample(base,FS*ratio(i),FS,quality="HQ")
        n=int(self.slot[i,1])
        if abs(n-len(x))>2:
            raise ValueError("Pitch duration does not match the calibration")
        if n>len(x):
            return np.pad(x,((0,n-len(x)),(0,0)))
        return x[:n]

    def key(self,k,layer):
        """One isolated operating point, unmastered, at the existing bank level."""
        if not 21<=k<=108 or not 3<=layer<=15:
            raise ValueError("Key must be MIDI 21..108 and layer an integer from 3 to 15")
        i=(k-21)*20+layer
        return self.at_pitch(i,self.generate(parent(i)))

    def bake(self,path=None,progress=None):
        """Render each elementary response once. Optional temporary cache on D."""
        start=perf_counter()
        if path is None:
            pcm=np.zeros((self.frames,2),np.float32)
        else:
            path=Path(path)
            with path.open("xb")as target:
                target.truncate(self.frames*8)
            pcm=np.memmap(path,mode='r+',dtype='<f4',shape=(self.frames,2))
        for j,i in enumerate(self.roots):
            base=self.generate(i)
            for k in (i-20,i,i+20):
                if k<0 or k>=COUNT or not self.slot[k,1] or parent(k)!=i:continue
                x=self.at_pitch(k,base)
                s,n=map(int,self.slot[k,:2])
                pcm[s:s+n]=x
            if progress is not None and j%100==0:progress(j,len(self.roots))
        if path is not None:
            pcm.flush()
            sig=hashlib.sha256(pcm).hexdigest()
            with path.with_suffix(path.suffix+'.json').open('x',encoding='utf8')as g:
                json.dump(dict(sha256=sig,model=self.fingerprint(),frames=self.frames),g)
        return self.bank(pcm,perf_counter()-start)

    def fingerprint(self):
        h=hashlib.sha256()
        h.update(FORMAT.encode())
        for v in (self.table,self.poles,self.impulses,self.phase,self.correlation,self.slot):
            h.update(np.ascontiguousarray(v))
        return h.hexdigest()

    def cached(self,path,verify=True):
        path=Path(path)
        manifest=json.loads(path.with_suffix(path.suffix+'.json').read_text('utf-8'))
        if (manifest['model']!=self.fingerprint() or manifest['frames']!=self.frames
                or path.stat().st_size!=self.frames*8):
            raise ValueError("Mismatched cached oscillations")
        pcm=np.memmap(path,mode='r',dtype='<f4',shape=(self.frames,2))
        if verify and hashlib.sha256(pcm).hexdigest()!=manifest['sha256']:
            raise ValueError("Bad cache digest")
        return self.bank(pcm,0.)

    def bank(self,pcm,seconds):
        if pcm.shape!=(self.frames,2) or pcm.dtype!=np.float32 or not pcm.flags.c_contiguous:
            raise ValueError("Invalid generated stereo responses")
        pcm.flags.writeable=False
        return SimpleNamespace(pcm=pcm,slot=self.slot,alignment=(self.phase,self.correlation),
            path=self.path,source=self.meta['source'],files=self.meta['slots'],compute=seconds)
