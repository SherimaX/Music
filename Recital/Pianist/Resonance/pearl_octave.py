"""Pearl with the same hammer four times, damper differences only.

No separate gain for any repetition. A check with the plate disconnected
uses exactly the same contacts. The action samples one and the same key,
so the quiet response of an upper string can only come from the bridge.
"""
import numpy as np
from types import SimpleNamespace
from pathlib import Path
import json

import pearl_field, pearl_room
import soundfile as sf

def trial(grand,voice,energy,stage,e,commands,silent,settings=pearl_room.Voice(),
          *,duration=3.,config=pearl_field.common_plate.Settings(),keep=False):
    k=int(e[0,0])
    assert len(e)==1 and k==48 and not silent==k
    t=np.arange(round(duration*1000.))*.001
    x=np.zeros((len(t),88),'f')
    on,off=e[0,14:16]
    x[:,k-21]=np.interp(t,[on-.036,on-.006,on+.002,off-.005,off+.027],[0.,.85,1.,1.,0.])
    if silent:
        # Slowly depress the extra key. Only the lifting lever is moved.
        x[:,silent-21]=np.interp(t,[.015,.209,2.16,2.31],[0.,1.,1.,0.])
    path=SimpleNamespace(seconds=duration,pedal=np.zeros(len(t)),moves=np.empty((0,3)))
    notes=[(on,k,float(e[0,16]),off)]
    take,field,report=pearl_field.start(grand,voice,energy,notes,path.pedal,
        (t,x),config=config,chunk=2048)
    physical=pearl_field.measured(take,e)
    idle=pearl_room.reference(grand,voice,e)
    foreground,action,info=stage.colour(path,e,commands,physical,idle,settings)
    pair=stage.finish(path,foreground,action,field,settings)
    if keep:return pair,field,physical
    return pair,dict(silent=silent,seconds=report['total'],impulse=float(physical['impulse'].sum()),
        at=on,off=off,velocity=float(e[0,16]),onset=int(info[0,2]),on_strings=physical['by_wire'][0].tolist())

def octave(grand,voice,energy,model,music,performance,out,settings=pearl_room.Voice(),*,config=pearl_field.common_plate.Settings()):
    with np.load(performance,allow_pickle=False) as source:
        events=source['events']
        commands=source['commands']
    candidates=events[events[:,0]==48]
    idx=int(np.argmax(candidates[:,16]))
    event=candidates[idx:idx+1].copy()
    event[0,14:16]=(.326,.495)
    event[0,23]=99.
    result=[]
    log=[]
    with pearl_room.Room(model,music) as stage:
        for upper in (0,60,66,67):
            x,record=trial(grand,voice,energy,stage,event,commands,upper,settings,config=config)
            if upper:
                err=x-result[0]
                region=slice(39000,95400)
                spec=np.abs(np.fft.rfft(np.hanning(56400)*err[region].mean(1),n=192000))
                record.update(peak_hz=float(np.argmax(spec)*.25),delta_tail_db=float(20.*np.log10(np.std(err[region])+1.e-16)),
                    initial_error=float(np.max(np.abs(err[:15645]))))
            log.append(record)
            result.append(x)
            print(record,flush=True)
    with sf.SoundFile(out,'x',48000,2,subtype='FLOAT')as file:
        for row in result:file.write(row)
    with Path(out).with_suffix('.json').open('x',encoding='utf8')as f:
        json.dump(log,f,indent=2)
    return log
