"""Voicing on a copy of the identified grand. No music or audio input.

Each graded crown acts on the Warm-14 strings at the original velocity.
Only the main scale is revoiced. Do not stretch the room, pedal, releases
or diffuse background. Existing built instruments remain playable.
"""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np

from measured_d import Model, FS

STATIONS=(21,33,45,60,72,84,96,108)


def regulate(voice, load, power, pinch):
    """Relative load at 0.35 mm indentation and additive exponent change."""
    if (len(voice.crown_force)!=88 or len(voice.crown_power)!=88
        or len(load)!=len(STATIONS) or len(power)!=len(STATIONS) or
        np.min(load)<=0 or not np.isfinite([*load,*power,pinch]).all()
        or not 0.<pinch<=1.):
        raise ValueError('Expected a complete hammer grading')
    x=np.arange(21,109)
    # A very soft Eb7 is close to a notch in the old impact spectrum.
    # Bring this group closer to the original compressive law at all speeds.
    w=1.+(pinch-1.)*np.exp(-.5*((x-99.)/1.6)**2)
    initial=np.asarray(voice.crown_force)
    new=initial*np.exp(np.interp(x,STATIONS,np.log(load)))
    old=np.asarray(voice.crown_power)
    p=old+np.interp(x,STATIONS,power)
    return replace(voice,crown_force=tuple(initial**(1.-w)*new**w),
                   crown_power=tuple(old*(1.-w)+p*w))


def recalculate(instrument, grade):
    """Evaluate the nonlinear hammer and string model, in seconds and SI."""
    from touch_grid import impact
    voice=regulate(instrument.setup.voice,**grade)
    out={}
    for key in range(21,109,3):
        for j in range(3,16):
            force,by_string,_=impact(instrument,key,j,voice=voice)
            out[(key-21)*20+j]=force/FS
            np.testing.assert_allclose(force.sum()/FS,sum(by_string),rtol=2.e-7)
    return out


def soundboard(i,a,f,t,g,core=0.,ring=0.,base=0.):
    """Trial effective modal losses. These are hypotheses, not measured Qs.

    Protect fast components, modes below pitch, and very slow modes.
    Move most of the additional sustained energy into the first partials.
    The longer string modes overlap the fitted bridge and hall response.
    """
    if not np.isfinite([core,ring,base]).all() or max(abs(core),abs(ring),abs(base))>1.8:
        raise ValueError("Excessive modal perturbation")
    if core or ring or base:
        a=a.copy()
        key=21+i//20
        pitch=440.*2.**((key-69)/12.)
        freq,loss=a[:,0],a[:,1].copy()
        num=freq/pitch
        reg=np.interp(key,[21,33,43,51,60],[1.,1.,.76,.15,0.])
        near=.5*(1+np.tanh(14.*(num-.86)))
        length=(loss/(loss+.42))/(1+(loss/30.)**2)
        middle=np.exp(-.5*(np.log2(num/(1.27+1.15*reg))/(.93+.28*reg))**2)
        shine=(1.-.57*middle)*np.exp(-.5*(np.log2(freq/2900.)/1.23)**2)
        a[:,1]=loss*(1.-length*near*(.113*middle*core+.086*shine*ring+.07*reg*middle*base))
    return a,g,t


def voice_model(s,forces,name,controls=None,recipe=None,path=None):
    """Build a standalone model. Retain onset offsets relative to first contact."""
    controls={} if controls is None else controls
    if set(forces)!={i for i in s.roots if i<1760 and 3<=i%20<=15}:
        raise ValueError('Use the full grid of hammer forces')
    meta=dict(s.meta)
    meta['calibration']=dict(s.meta['calibration'],profile=name,parent=s.fingerprint(),
        grading=recipe,damping=controls,notes='Recomputed hammer loads at fixed travel and velocity. Effective modal decay on the main scale only.')
    m=s.table.copy()
    modes=[]
    impulses=[]
    p=0
    for i in s.roots:
        a,f,t=s.parameters(i)
        if i in forces:
            a,f,t=soundboard(i,a,f,t,forces[i],**controls)
        m[i,2:5]=p,len(f),t
        p+=len(f)
        modes.append(a)
        impulses.append(f)
    data=dict(manifest=json.dumps(meta,ensure_ascii=False),slot=s.slot,
              instruction=m,phase=s.phase,correlation=s.correlation,
              poles=np.vstack(modes),impulses=np.concatenate(impulses))
    piano=Model(data)
    if path:
        path=Path(path)
        with path.open('xb') as f:
            np.savez_compressed(f,**data)
        piano=Model.read(path)
    return piano
