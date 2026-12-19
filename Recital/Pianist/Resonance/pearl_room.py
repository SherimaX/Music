"""Seat the radiating grand in Recital. One clock and one physical key state."""
from dataclasses import dataclass
from types import SimpleNamespace
from time import perf_counter
import numpy as np

import dampers, touch_grid
import measured_hall
import pearl_modes as poles
import pearl_field


@dataclass(frozen=True)
class Voice:
    # Register sensitivity of the microphone correction. Gains in dB are
    # applied to the identified D body resonances only. The common field
    # always follows the swinging strings, including notes never struck.
    register: tuple=(.52,1.2,1.04,.62,-.18,-.34,-.09,.08,.21,.36,.27,.2)
    stations: tuple=(1.15,1.19,1.15,.75,.48,.46,.46,.46,.46)
    seat: float=1.5
    overlap: float=.68
    local: float=.016
    far: float=.036
    near_db: float=-15.85
    far_db: float=-12.1

    def check(self):
        if (len(self.stations)!=len(pearl_field.NODES) or len(self.register)!=12 or
            not np.isfinite([*self.register,*self.stations,self.seat,self.overlap,self.local,
                            self.far,self.near_db,self.far_db]).all()or
            not 0.<self.seat<5. or not 0.<=self.overlap<=1.5 or
            min(self.stations)<0. or max(self.stations)>3. or max(abs(v)for v in self.register)>6.):
            raise ValueError('Invalid graded sensitivity or release')


def reference(instrument,voice,e):
    """Counterfactual force only, at exactly the speed actually delivered."""
    q=np.zeros((len(e),576))
    for i in np.argsort(e[:,0],kind='stable'):
        k,v=e[i,[0,16]]
        load=touch_grid.impact(instrument,int(k),9,velocity=float(v),voice=voice)[0]
        q[i,:len(load)]=load/48000.
    return q


def preparation(events,measured):
    h=measured['height']
    g=measured['grip']
    result={}
    for k in sorted(set(map(int,events[:,0]))):
        if k>dampers.LAST:
            result[k]=np.zeros(len(h))
        else:
            rest=dampers.heads()[k].rest
            a=np.sqrt(np.clip(1.-h[:,k-21].astype(float)/rest,0.,1.25**2))
            result[k]=np.maximum(a,np.clip(g[:,k-21].astype(float),0.,1.25))
    return result


class Room:
    def __init__(self,model,music):
        self.model=model
        self.music=music
        # The action supplies timing, velocity and the finger clock. This
        # descriptor has no PCM array. The old note mixer is never called.
        head=SimpleNamespace(slot=model.slot,alignment=(model.phase,model.correlation))
        h=measured_hall.player(head,music,workers=1)
        if not hasattr(h,'parts'):raise ValueError('Use the partitioned Recital stage')
        self.hall=h
        # The solver already has a shared physical board. Remove the two
        # old sympathetic kernels. Do not disable direct or room reflections.
        h.ir=h.ir.copy()
        h.ir[:2*h.parts[0]]=0.
        h.timing={}

    def __enter__(self):return self

    def __exit__(self,*args):self.hall.close()

    def position(self,d,e,commands):
        h=self.hall
        h.buffer(max(1,len(e)),round(d.seconds*48000.))
        if not len(e):
            # No keys struck. The old monitor assumes at least one note.
            # Allow the pedal mechanism alone at its nominal level.
            moves=[(round(t*48000),2*int(down),10**(-.775 if down else -.5)*weight**1.8)
                   for t,down,weight in d.moves]
            return np.empty((0,17)),moves
        q,changes=h.notes(d,e,commands)
        return q,changes

    def colour(self,d,e,commands,measured,neutral,settings=Voice(),progress=None,*,continue_held=False,footprint=False,workers=1):
        settings.check()
        q,moves=self.position(d,e,commands)
        # Close a previously struck calibrated branch as another blow takes
        # over. The actual wires and plate do not reset at a repeated note.
        q[:,16]+=np.interp(q[:,0],[21,27,33,38,43,49,57,68,79,89,98,108],settings.register)
        return poles.radiate(self.model,q,moves,measured['impulse'],neutral,
            preparation(e,measured),round(d.seconds*48000.),seat=settings.seat,
            repetition=settings.overlap,progress=progress,continue_held=continue_held,footprint=footprint,workers=workers)

    def finish(self,d,foreground,action,field,settings=Voice()):
        settings.check()
        n=len(foreground)
        dry=foreground+action
        for weight,contribution in zip(settings.stations,field.field,strict=True):
            dry+=float(weight)*contribution[:n]
        y=self.hall.room(d,np.ascontiguousarray(dry,'f'),settings.near_db,settings.far_db).copy()
        # Local and far reach the microphones through the native instrument
        # responses. These arrivals have already travelled across the room.
        y+=settings.local*field.wide[:n]
        y+=settings.far*field.room[:n]
        if not np.isfinite(y).all():raise ArithmeticError('Invalid pressure')
        return y
