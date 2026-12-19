"""Selective damper retention for the Recital concert grand.

Read actual key levers at each leading edge of the centre pedal. Keep the
key return and repeated-note extinction in the sampler. Only the damper
of a captured key changes. All shoes, clocks and impulses remain separate.
"""
from types import SimpleNamespace
import numpy as np

def catches(clock,depth,keys):
    clock=np.asarray(clock);depth=np.asarray(depth);keys=np.asarray(keys)
    if depth.shape!=clock.shape or keys.shape!=(len(clock),88) or not np.all(np.diff(clock)>0):
        raise ValueError('One 88-key frame per pedal sample')
    if depth[0]>.5 or depth[-1]>.5 or not np.isfinite(keys).all() or not np.isfinite(depth).all():
        raise ValueError('Complete, finite pedal gestures required')
    start_stop=(np.flatnonzero(np.diff((depth>.5).astype(int)))+1).reshape(-1,2)
    return [dict(start=float(clock[i]),stop=float(clock[j]),frame=int(i),off_frame=int(j),
        keys=(np.flatnonzero(keys[i]>.45)+21).tolist()) for i,j in start_stop]

def selections(events,captures,mechanism):
    """Associate sounding keys, including repetitions under an existing latch."""
    k=events[:,mechanism.KEY];t=events[:,mechanism.AT];off=events[:,mechanism.OFF]
    # A long, held key can span more than one latch. The first latch can
    # only affect its sound if its key actually returns before unlatching.
    index=np.zeros(len(k),int)
    for i,cap in enumerate(captures,1):
        ok=(off>=cap['start'])&(off<cap['stop'])&(t<cap['stop'])&np.isin(k,cap['keys'])
        if np.any(index[ok]):raise ValueError('Overlapping catches')
        index[ok]=i
    return index

def apply(hall,captures,mechanism):
    """Install a local selective damper in a 48 kHz monitor. Preserve the
    common bridge, right pedal mechanism and room. Return an audit trail.
    """
    ordinary=hall.mix
    audit=[]
    def hear(a,events,effort):
        sel=selections(events,captures,mechanism)
        if not sel.any():return ordinary(a,events,effort)
        get=hall.notes
        q,moves=get(a,events,effort)
        assert len(q)==len(events) and np.array_equal(q[:,0],events[:,mechanism.KEY])
        try:
            alone=(sel==0)
            if alone.any():
                control=np.ascontiguousarray(q[alone])
                hall.notes=lambda *args:(control,moves)
                sound=ordinary(a,events[alone],effort).copy()
                moves=np.empty((0,3))
            else:
                sound=np.zeros((round(a.seconds*48000),2),'f')
            for i in sorted(set(sel)-{0}):
                cap=captures[i-1]
                take=sel==i
                control=np.ascontiguousarray(q[take])
                if len(moves):lo,hi=0,round(1000*a.seconds)
                else:
                    lo=max(0,int(control[:,2].min()//48)-550)
                    hi=min(round(1000*a.seconds),int(max(control[:,3].max()/48.,cap['stop']*1000))+hall.stride+1700)
                t=np.arange(lo,hi)*.001
                lane=np.interp(t,[cap['start']-.008,cap['start'],cap['stop']-.007,cap['stop']+.046],[0.,1.,1.,0.])
                local=SimpleNamespace(seconds=(hi-lo)*.001,pedal=np.maximum(a.pedal[lo:hi],lane),moves=np.empty((0,3)))
                control[:,2:5]-=lo*48
                hall.notes=lambda *args:(control,moves)
                sound[lo*48:hi*48]+=ordinary(local,events[take],effort)
                moves=np.empty((0,3))
                for k,at,off in events[take][:,[mechanism.KEY,mechanism.AT,mechanism.OFF]]:
                    audit.append(dict(catch=int(i),key=int(k),attack=float(at),finger_release=float(off),
                                      clear=float(cap['stop'])))
            return sound
        finally:
            hall.notes=get
    hall.mix=hear
    return audit
