"""Project the same moving set of 243 strings to the installed microphones.

All four bridge coordinates use the existing material-specific responses.
The gentle register weighting and directional bandwidth are microphone
calibrations. No generated note cache or recorded performances are read.
"""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from scipy import fft,signal

import shared_piano as physical
import common_plate
import piano, slip, ringout
from pearl_response import sensitivity,focus,share
from continuous_play import lanes
FS=48000
NODES=np.array([21.,28.,38.,44.,54.,69.,84.,96.,108.])


def weights(k):
    """Linear interpolation between neighbouring microphone stations."""
    b=np.searchsorted(NODES,k,side='right')
    if b==len(NODES):return [(b-1,1.)]
    u=(k-NODES[b-1])/(NODES[b]-NODES[b-1])
    return [(b-1,1.-u),(b,u)] if u else [(b-1,1.)]


class Pair:
    def __init__(self,take,energy,detail=True,*,prepared=None):
        if energy.shape!=(88,13)or not np.isfinite(energy).all() or np.min(energy)<=0.:
            raise ValueError('Expected the 88 register radiation calibration')
        self.voice=take.voice
        self.samples=take.ms*48
        engine=take.engine
        self.gain=sensitivity(energy)
        self.field=np.zeros((len(NODES),self.samples,2),'f')
        self.wide=np.zeros((self.samples,2),'f')
        self.far=np.zeros((4,self.samples),'f')
        self.direct=np.zeros_like(self.wide) if detail else None
        self.hall=np.zeros_like(self.far) if detail else None
        self.channel=[int(np.argmin(abs(k-piano.ANCHORS)))for k in range(21,109)]
        self.ir={}
        self.tail={}
        self.z={}
        self.sos={}
        self.jobs=0
        names=['ir','front_ir','side_ir','pull_ir']
        self.ports=names
        self.overlap=max(max(getattr(o,name).shape[-1] for o in (engine.board,engine.pickup))for name in names)-1
        self.nfft=fft.next_fast_len(take.chunk*48+self.overlap,real=True)
        if prepared is not None:
            spectra=prepared.spectra(engine,self.nfft)
            if spectra is not None:
                self.ir,self.sos=map(dict,spectra)
                for q in take.courses:self.reset(q.key)
                return
        for q in take.courses:
            k=q.key
            i=k-21
            sos=signal.butter(4,focus(k),fs=FS,output='sos').astype('f')
            self.sos[k]=sos
            response=[]
            for obj in [engine.board,engine.pickup]:
                rows=np.stack([getattr(obj,n)[i]for n in names]).astype('f')
                if rows.ndim==2:rows=rows[:,None,:]
                response.append(fft.rfft(rows,self.nfft,axis=-1))
            self.ir[k]=np.concatenate(response,axis=1)
            self.reset(k)
        if prepared is not None:
            prepared.keep(self.nfft,self.ir,self.sos)

    def reset(self,k):
        self.tail[k]=np.zeros((3,self.overlap),'f')
        self.z[k]=np.zeros((len(self.sos[k]),2,2),'f')

    def push(self,k,at,y,sliding=False):
        width=len(y)if sliding else y.shape[1]
        if width<1:return
        if at+width>self.samples:raise ValueError('Pressure beyond take')
        tail=self.tail[k]
        if sliding:
            if not y.any() and not tail.any() and not self.z[k].any():return
            h=fft.rfft(y.astype('f'),self.nfft)
            spec=self.ir[k][3]*h
        else:
            if not y.any() and not tail.any() and not self.z[k].any():return
            h=fft.rfft(y.astype('f'),self.nfft,axis=-1)
            spec=np.einsum('is,ics->cs',h,self.ir[k],optimize=False)
        self.jobs+=1
        p=fft.irfft(spec,self.nfft,axis=-1)
        p[:,:self.overlap]+=tail
        tail[:]=p[:,width:width+self.overlap]
        x=p[1:3,:width].T
        transfer=ringout.filter_pair if sliding else signal.sosfilt
        f,self.z[k]=transfer(self.sos[k],x,axis=0,zi=self.z[k])
        sl=slice(at,at+width)
        i=k-21
        g=float(self.gain[i])
        ch=self.channel[i]
        self.wide[sl]+=g*x
        self.far[ch,sl]+=g*p[0,:width]
        if self.direct is not None:
            self.direct[sl]+=x
            self.hall[ch,sl]+=p[0,:width]
        for b,u in weights(k):
            self.field[b,sl]+=float(u*g*share(k))*f

    def push_courses(self,take,start,end):
        for q in take.courses:
            src=q.ports[:,48:48+48*(end-start)]
            if take.voice.roll!=1.:src[2]*=take.voice.roll
            if take.voice.longitudinal!=1.:src[3]*=take.voice.longitudinal
            self.push(q.key,start*48,src)

    def friction(self,take):
        # One tangential correction from each measured collision. Accumulate
        # after the last full contact, so a chunk edge cannot split a blow.
        if not take.voice.shear_drive:return
        for q in take.courses:
            if not q.g:continue
            self.reset(q.key)
            wave=np.zeros(self.samples)
            for at,f in zip(q.arrivals,q.forces):
                a=max(0,int(at)-480)
                b=min(self.samples,int(at)+624)
                wave[a:b]+=f[a-at+480:b-at+480]
            friction=slip.longitudinal(q.key,q.g,wave,q.stats,take.voice)
            if friction is not None:
                friction*=-take.voice.shear_drive
                step=take.chunk*48
                for a in range(0,len(wave),step):
                    self.push(q.key,a,friction[a:a+step],True)

    def finish(self,take,room):
        self.room=take.engine.hall.sit(self.far,room)
        if self.hall is not None:self.reference=take.engine.hall.sit(self.hall,room)+self.direct
        if not all(np.isfinite(t).all()for t in (self.field,self.wide,self.room)):
            raise ArithmeticError('Unbounded field')


def start(instrument,voice,energy,notes,depth,control,*,config=common_plate.Settings(),
          keys=tuple(range(21,109)),chunk=2048,soft=None,observer=None,detail=False):
    t=perf_counter()
    core=physical.setup(instrument.engine,voice,notes,depth,control,config,soft=soft,chunk=chunk,keys=keys)
    mic=Pair(core,energy,detail=detail)
    init=perf_counter()-t
    solver=record=0.
    then=perf_counter()
    for a,b in physical.blocks(core):
        middle=perf_counter()
        solver+=middle-then
        mic.push_courses(core,a,b)
        record+=perf_counter()-middle
        if observer is not None:observer(b,solver,record,core)
        then=perf_counter()
    for q in core.courses:physical.impulse(q)
    done=perf_counter()
    mic.friction(core)
    mic.finish(core,instrument.setup.room)
    finished=perf_counter()
    timing=dict(setup=init,solver=solver,compute=record,finish=finished-done,total=finished-t,
                jobs=mic.jobs,seconds=len(depth)/1000.,plate=core.spec)
    return core,mic,timing


def perform(instrument,voice,energy,action,levers,observer=None,config=common_plate.Settings(),
            detail=False,chunk=2048):
    events,pedal,t,d,meta=lanes(action,levers)
    notes=[(float(r[14]),int(r[0]),float(r[16]),float(r[15]))for r in events]
    ms=int(np.ceil(1000*meta['length']))
    if len(pedal)<ms or len(t)<ms:raise ValueError('Pedal or lever history missing')
    return start(instrument,voice,energy,notes,pedal[:ms],(t[:ms],d[:ms]),config=config,
                 detail=detail,observer=observer,chunk=chunk)


def measured(take,e):
    """Audit actual per-wire delivery in the original performance order."""
    hit=np.zeros((len(e),1104))
    loads=np.zeros((len(e),3))
    stats=np.zeros((len(e),6))
    height=np.zeros((take.ms,88),'f')
    grip=np.zeros_like(height)
    for q in take.courses:
        i=np.flatnonzero(e[:,0]==q.key)
        if len(i):
            np.testing.assert_allclose(e[i][:,[14,16,15]],np.asarray(q.g),atol=1.e-9)
            hit[i]=physical.impulse(q)
            loads[i,:q.count]=q.loads
            stats[i]=q.stats
        height[:,q.key-21]=q.head[:,0]
        grip[:,q.key-21]=q.trace[:,1]
    if np.any(hit.sum(1)<=0.) or not np.isfinite(height).all():
        raise ArithmeticError('Silent hammer or divergent head')
    return dict(impulse=hit,by_wire=loads,stats=stats,height=height,grip=grip)
