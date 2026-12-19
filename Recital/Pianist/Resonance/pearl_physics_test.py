"""Regression tests for one hammer at a time and for the complete mechanism."""
import argparse
from pathlib import Path
import json
import numpy as np


def ports(take):
    import shared_piano as sh
    q=take.courses
    out=np.zeros((len(q),4,48*take.ms))
    for a,b in sh.blocks(take):
        for i,c in enumerate(q):
            out[i,:,a*48:b*48]=c.ports[:,48:48+48*(b-a)]
    for c in q:
        sh.impulse(c)
    return out


def isolated(piano, voice, k):
    import wires
    import shared_piano as sh
    ms=660
    pedal=np.interp(np.arange(ms),[0,140,262,295,438,580],[0.,1.,1.,0.,.87,0.])
    events=[(.05,1.95,.145),(.226,1.34,.268),(.49,2.36,.55)]
    assembly=sh.setup(piano.engine,voice,[(a,k,v,b) for a,v,b in events],
        pedal,None,cfg=None,keys=(k,),chunk=49,moving_start=False)
    y=ports(assembly)[0]
    c=assembly.courses[0]
    drive={}
    def keep(tag):
        def collect(k,x):
            drive[tag]=x.copy()
        return collect
    w,f,stats,trace,head=wires.play(k,events,pedal,voice,mobility=piano.engine.board.mobility,
        reaction=keep('nut'),rocking=keep('roll'),traction=keep('pull'))
    x=np.zeros_like(f)
    for i,at in enumerate(c.arrivals):
        x[at-480:at+624]+=c.forces[i]
    # The receiver applies roll and axial sensitivity, then integrates the
    # complete tangential strike across boundaries after the last block.
    import slip
    y[2]*=voice.roll
    y[3]*=voice.longitudinal
    friction=slip.longitudinal(k,events,x,c.stats,voice)
    if friction is not None:
        y[3]-=voice.shear_drive*friction
    errors=[]
    for a,b in [(w,y[0]),(x,f),(c.head,head),(drive['nut'],y[1]),
                (drive['roll'],y[2]),(drive['pull'],y[3])]:
        np.testing.assert_allclose(a,b,rtol=1.e-7,atol=1.e-9)
        errors.append(float(np.max(abs(a-b))))
    return max(errors)


def history(piano, voice, cfg, *, primer=True, chunk=918):
    import shared_piano as sh
    t=np.arange(918)*.001
    x=np.zeros((len(t),88),'f')
    x[:,27]=np.interp(t,[.257,.301,.48,.509],[0,1,1,0])
    x[:,39]=np.interp(t,[.115,.245,.602,.642,.692,.837,.872],[0,1,1,.47,1,1,0])
    notes=[(.301,48,2.7,.48)] if primer else []
    notes.append((.692,60,1.1,.832))
    take=sh.setup(piano.engine,voice,notes,np.zeros(len(t)),(t,x),cfg=cfg,chunk=chunk)
    emit=[]
    for a,b in sh.blocks(take):
        emit.append(take.courses[39].ports[0,48:48+48*(b-a)].copy())
    member=take.courses[39]
    before=np.concatenate(emit)[round(.514*48000):round(.613*48000)]
    return np.array([sh.impulse(member).sum(),np.std(before)]),member.forces.copy(),take.spec


def action(piano,voice):
    import shared_piano as sh
    import piano as frame
    times=np.arange(920)*.001
    key=60
    e=[(.150,key,2.,.291)]
    log=[]
    for lift,shift in [(0.,0.),(1.,0.),(0.,1.)]:
        take=sh.setup(piano.engine,voice,e,np.full(len(times),lift),None,keys=(key,),
                      soft=np.full(len(times),shift),cfg=None,chunk=151)
        a=ports(take)[0,0]
        q=take.courses[0]
        log.append(dict(pedal=lift,shift_mm=float(q.pos[0]*frame.SHIFT_MM),
           wire_impulse=q.loads[0].tolist(),peak=float(q.forces.max()),
           tail=float(np.std(a[round(.573*48000):round(.859*48000)]))))
    if not log[1]['tail']>log[0]['tail']>0.:
        raise ValueError('Check the damper')
    if not log[2]['peak']<log[0]['peak'] or log[2]['wire_impulse']==log[0]['wire_impulse']:
        raise ValueError('Check the shift')
    return log


def run(piano,voice,plate):
    errors={k:isolated(piano,voice,k)for k in (26,33,51,60,91,102)}
    linked,f,spec=history(piano,voice,plate)
    resting,_,_=history(piano,voice,plate,primer=False)
    short,split,_=history(piano,voice,plate,chunk=43)
    off,a,_=history(piano,voice,None)
    alone,b,_=history(piano,voice,None,primer=False)
    np.testing.assert_array_equal(off,alone)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(f,split)
    np.testing.assert_array_equal(linked,short)
    assert linked[1]>0. and resting[1]<1.e-15 and abs(linked[0]/resting[0]-1.)>1.e-5
    assert spec['operator_norm']<=1.+1.e-10 and spec['participating']==88
    return dict(isolated=errors,prior=linked.tolist(),resting=resting.tolist(),
             disabled=off.tolist(),plate=spec,pedals=action(piano,voice))


if __name__=='__main__':
    from pearl_concert import Concert, runtime
    parser=argparse.ArgumentParser()
    parser.add_argument('instrument',type=Path)
    parser.add_argument('cache',type=Path)
    args=parser.parse_args()
    runtime(args.cache)
    model=Concert.read(args.instrument)
    print(json.dumps(run(model.piano,model.piano.setup.voice,model.plate),indent=2))
