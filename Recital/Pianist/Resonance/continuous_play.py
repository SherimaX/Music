"""Replay only mechanical events, continuous keys and foot on the coupled grand."""
from pathlib import Path
from time import perf_counter
from dataclasses import replace
import numpy as np
import soundfile as sf
import json


def lanes(action,levers):
    with np.load(action,allow_pickle=False)as a:
        pedal=a['pedal'].astype(float)
        e=a['events']
        data=json.loads(str(a['manifest']))
    with np.load(levers,allow_pickle=False)as b:
        t=b['t']
        x=b['x']
    if not np.allclose(np.diff(t),.001) or x.shape!=(len(t),88) or np.max(x)>1. or np.min(x)<0.:
        raise ValueError('Check key travel at one millisecond')
    return e,pedal,t,x,data


def perform(instrument,voice,action,levers,path,start=0.,stop=None,workers=1):
    e,p,t,d,meta=lanes(action,levers)
    at=round(start*1000)
    seconds=meta['length']-start if stop is None else stop-start
    ms=int(np.ceil(seconds*1000))
    g=e[(e[:,14]>=start)&(e[:,14]<start+seconds)]
    notes=[(float(r[14]-start),int(r[0]),float(r[16]),float(r[15]-start)) for r in g]
    press=p[at:at+ms]
    control=(t[at:at+ms]-start,d[at:at+ms])
    if len(press)!=ms or len(control[0])!=ms:
        raise ValueError('Short lever history')
    stats=[]
    def inspect(k,position,per_string):
        stats.append([int(k),len(per_string),len(position),float(np.sum(per_string))])
    began=perf_counter()
    result=instrument.play(notes,seconds,press,control,voice=voice,workers=workers,audit=inspect)
    wav=result.audio
    if (not np.isfinite(wav).all() or np.std(wav)<=0 or len(notes)!=len(result.strikes)
        or sum(b for a,b,c,d in stats)!=len(notes)):
        raise ValueError('Verify physical playback')
    lead=round(meta['pre']*48000)if start==0. else 0
    with sf.SoundFile(path,'x',48000,2,subtype='FLOAT')as out:
        if lead:out.write(np.zeros((lead,2),'f'))
        out.write(wav)
    rep=dict(seconds=seconds,attacks=len(notes),keys=len(stats),peak=float(abs(wav).max()),
        rms=float(np.std(wav)),time=perf_counter()-began,impulses=stats)
    with Path(path).with_suffix('.json').open('x',encoding='utf8')as out:json.dump(rep,out)
    return rep
