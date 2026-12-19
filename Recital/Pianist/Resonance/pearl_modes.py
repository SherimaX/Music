"""Calibrated radiation from one *current* physical performance.

The D colour comes from complex pressure poles identified on isolated keys.
They supply radiation and decay, not ready-made notes. The bridge ports,
load on every wire, timing of collision and seating of each head come from
the ongoing string solution. Only auxiliary action resonances with fixed
loads can reuse the same realisation within a performance.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import fft
import soxr
from numba import njit

import measured_d
import dampers
from rapid_modes import render as sound
FS=48000


def current_load(hit,quiet,amount=1.,reg=.055):
    """Change of impulse spectrum at the current speed relative to rest.

    Align at the first physical contact. Propagate that delay separately.
    Keep the total impulse ratio at zeros of the reference spectrum using a
    regularized complex transfer. No inversion of the recorded performance.
    """
    j=int(np.argmax(hit>1.e-12))
    actual=hit[j:]
    neutral=quiet
    if not (actual.sum()>0 and neutral.sum()>0 and .001<=reg<.5):
        raise ValueError('Empty impact or invalid regularisation')
    H=fft.rfft(actual/actual.sum(),4096)
    Q=fft.rfft(neutral/neutral.sum(),4096)
    ratio=actual.sum()/neutral.sum()
    ratio=ratio*(1.+(H-Q)*np.conj(Q)/(abs(Q)**2+reg**2))
    return 1.+amount*(ratio-1.),j-480

def weak_share(key,hz):
    """Estimate partial order at sounding pitch, then average over wires and pads."""
    fundamental=440.*2.**((key-69)/12.)
    order=np.maximum(1.,np.rint(hz/fundamental))
    area=dampers.heads()[key].footprint(order).mean(axis=(0,1))
    return np.clip((.65-area)/.45,0.,1.)


def driven(model,i,change,frames,*,continue_held=False,weak_key=None):
    """Apply the collision to the poles. Integrate and propagate after release."""
    ratio=measured_d.ratio(i)
    modes,drive,start=model.parameters(i)
    w=np.minimum(modes[:,0]*(ratio*4096/FS),2047.9999)
    j=w.astype(int)
    tr=change[j]+(w-j)*(change[j+1]-change[j])
    # Re[(a-ib)(u+iv) * (r+is)] = u(ar+bs)+v(br-as).
    m=modes.copy()
    re,im=tr.real[:,None],tr.imag[:,None]
    a,b=modes[:,2:4],modes[:,4:]
    m[:,2:4]=a*re+b*im
    m[:,4:]=b*re-a*im
    if weak_key is not None:
        m[:,2:]*=weak_share(weak_key,m[:,0]*ratio)[:,None]
    natural=int(model.slot[measured_d.parent(i),1])
    n=max(2048,int(np.ceil(frames*ratio))+256)
    if not continue_held:n=min(natural,n)
    x=sound(m,n,drive,start)
    x[:36]*=np.sin(np.linspace(0,np.pi/2,36))[:,None]**2
    if continue_held=='bounded':
        # The measured component can rephase outside its identification
        # window. Approximate a frequency uncertainty of 0.70 bins late in
        # the fit. This changes only the oscillator estimate. Wire load,
        # common plate, individual damper history and room are untouched.
        start_fit=round(.82*natural)
        if n>start_fit:
            age=np.arange(n-start_fit,dtype=float)/natural
            x[start_fit:]*=np.exp(-.5*(2*np.pi*.70*age)**2)[:,None]
    elif not continue_held and n==natural:
        x[-1920:]*=np.cos(np.linspace(0,np.pi/2,1920))[:,None]**2
    x=x.astype(np.float32)
    if ratio!=1.:
        x=soxr.resample(x,FS*ratio,FS,quality='HQ')
    return x[:frames]

def grips(folder,keys):
    result={}
    for k in set(map(int,keys)):
        with np.load(Path(folder)/f'Course-{k}.npz')as data:
            head=data['head'][:,0]
            if k>dampers.LAST:
                result[k]=np.zeros_like(head)
            else:
                radius=dampers.heads()[k].rest
                depth=np.sqrt(np.clip(1.-head/radius,0.,1.25**2))
                result[k]=np.maximum(depth,np.clip(data['contact'],0.,1.25))
    return result

@njit(cache=True)
def accumulate(y,x,at,factor,env):
    n=min(len(x),len(y)-at)
    for i in range(max(0,-at),n):
        g=factor
        if len(env):
            j=i//48
            g*=env[j]+(i-j*48)*(env[j+1]-env[j])/48.
        y[at+i,0]+=g*x[i,0]
        y[at+i,1]+=g*x[i,1]

def decay(k,row,grip,samples,seat=1.,repetition=0.):
    """Only the actual seat motion contributes to damper loss."""
    t=int(row[2])//48
    ms=(samples+47)//48+1
    span=np.arange(ms)*.001
    if k<=dampers.LAST:
        a=min(.105,row[15]) if k<89 else np.interp(k,[88,91],[.152,.19])
        v=np.pad(grip[t:t+ms],(0,max(0,t+ms-len(grip))),mode='edge')
        loss=np.cumsum(v)*(.001*seat/a)
        loss-=loss[0]
    else:
        loss=np.zeros(ms)
    if repetition:
        repeat=(row[4]-row[2])/FS
        loss+=repetition*np.maximum(0.,span-repeat)/np.interp(k,[40,68,94],[.074,.083,.141])
    env=.943*np.exp(-loss)+.057*np.exp(-.458*loss)
    if k>=89:
        env*=np.exp(-.47*np.maximum(0.,span-.36))
    j=np.flatnonzero(loss>.66)
    release=j[0] if len(j) else -1
    return env,release

def projections(fn, count, workers):
    """At most one response per worker in flight. Reduce in score order."""
    if workers==1:
        yield from map(fn,range(count))
        return
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue=deque()
        for i in range(count):
            queue.append(pool.submit(fn,i))
            if len(queue)==workers:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def radiate(model,q,changes,hits,resting,loads,frames,contact=1.,seat=1.,repetition=0.,progress=None,*,continue_held=False,footprint=False,workers=1):
    """Render an evolving pole response at every collision in score order."""
    dry=np.zeros((frames,2),'f')
    action=np.zeros_like(dry)
    seed=np.empty(0)
    cache={}
    def auxiliary(t,idx,g):
        if idx not in cache:
            cache[idx]=model.at_pitch(idx,model.generate(measured_d.parent(idx)))
        accumulate(action,cache[idx],int(t),float(g),seed)
    info=[]
    def project(no):
        row=q[no]
        parts=[]
        key,level,at,up=map(int,row[:4])
        link,shift=current_load(hits[no],resting[no],contact)
        stem=(key-21)*20
        base=stem+level
        n=int(max(model.slot[base,1],model.slot[stem+min(level+1,15),1]))
        split=footprint and key<=dampers.LAST
        slow=.40*seat if split else seat
        env,r=decay(key,row,loads[key],n,slow,repetition)
        # A calibration window can end before the player lifts the key.
        # Keep the same driven modes and phase. Extend the integration only
        # through real support and its ensuing damper loss. Old recordings
        # retain their fixed windows. Open treble has no controllable damper.
        held=continue_held if key<=dampers.LAST else False
        while held and env[-1]>=.00012 and n<frames-at:
            n=min(frames-at,2*n)
            env,r=decay(key,row,loads[key],n,slow,repetition)
        j=np.flatnonzero(env<.00012)
        if len(j):
            n=min(n,48*int(j[0]))
        if split:
            # Keep the action noise clock. Only pad loss, never takeover
            # by the next hammer, differs between the two modal weights.
            _,r=decay(key,row,loads[key],n,seat,repetition)
            fast,_=decay(key,row,loads[key],n,1.30*seat,repetition)
            delta=env[:len(fast)]-fast
            env=fast
        gain=10**((row[14]+22.+row[6]+row[16])/20.)
        peak=0.
        for m in range(2):
            if row[10+m]<=0.:continue
            i=stem+min(15,level+m)
            size=n if held else min(n,int(model.slot[i,1]))
            y=driven(model,i,link,size,continue_held=held)
            peak=max(peak,float(np.max(np.abs(y))))
            parts.append((y,at+shift+int(row[12+m]),gain*row[10+m],env))
            if split and delta.any():
                weak=driven(model,i,link,size,continue_held=held,weak_key=key)
                parts.append((weak,at+shift+int(row[12+m]),gain*row[10+m],delta))
        return parts,(peak,float(np.max(abs(link))),shift,n),r

    for no,(parts,diagnostics,r) in enumerate(projections(project,len(q),workers)):
        row=q[no]
        key,_,at,up=map(int,row[:4])
        stem=(key-21)*20
        for part in parts:
            accumulate(dry,*part)
        info.append(diagnostics)
        if key<=106:
            rel=up+round(FS*(-.017+.021*(1.-row[7])))
            vel=np.clip((row[5]-85.)*.061+6.1*(row[7]-.62),-7.,3.5)
            auxiliary(rel,stem,10**((vel-4.4+row[8])/20.))
        if r>0 and key<89 and r*48<row[4]-at:
            i=stem+16+int(row[5]>=61)+int(row[5]>=89)
            g=10**(((row[14]+22.)*.86-8.-min(14.,r*.0036))/20.)
            auxiliary(at+r*48-2736,i,g)
        if progress is not None and (no+1)%300==0:progress(no+1)
    for at,choice,level in changes:
        i=1760+int(choice)
        auxiliary(int(at)-int(model.slot[i,2])+480,i,level)
    info=np.asarray(info)
    if not (np.isfinite(dry).all() and np.isfinite(action).all() and np.isfinite(info).all()):
        raise ValueError('Nonfinite pressure')
    return dry,action,info
