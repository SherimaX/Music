"""Key entry, escapement, release and pedal curves for performed scores."""
from dataclasses import dataclass, field
from types import SimpleNamespace as NS

import numpy as np
from scipy.interpolate import PchipInterpolator
import sostenuto

@dataclass
class Tone:
    bar:int
    beat:float
    hand:int
    key:int
    on:float
    end:float
    velocity:float
    shade:float=0.0
    gate:float=.55
    touch:float=.76
    role:str='song'
    ids:list=field(default_factory=list)
    finger:int=0
    group:int=0

def _inverse(key,vel,touch,iterations):
    # Invert a single weighted key with drag and an estimated hammer flight.
    # Work is varied through the stroke to control the attack. A stroke ends
    # at let-off. The hammer then travels freely to the string.
    p=np.clip((86-key)/65.,0.,1.)
    mass=.199+.096*p
    weight=.463+.075*p
    drag=.065+.04*p
    hammer=2.**((vel-51.8)/29.85)
    h=np.sqrt(hammer**2+2*9.81*.00195)
    target=h/4.93
    entry=target*touch
    dip=.00835
    drive=mass*(target**2-entry**2)/(2*dip)+drag*(target+entry)/2
    # A very soft repeated chord may need another pass to meet the same
    # tolerance. Leave earlier performances at their original setting.
    if not 3<=iterations<=8:raise ValueError('Use three to eight passes.')
    for _ in range(iterations):
        v=entry.copy();dur=np.zeros(len(key));work=dur.copy();peak=dur.copy()
        for j in range(40):
            z=(j+.5)/40
            f=weight+.109*z+drive*(1+.39*np.sin((z-.5)*np.pi))
            accel=(f-weight-.109*z-drag*v)/mass
            nxt=np.sqrt(np.maximum(1e-6,v*v+2*accel*(dip/40)))
            dur+=2*(dip/40)/(nxt+v)
            work+=f*dip/40
            peak=np.maximum(peak,f)
            v=nxt
        drive+=mass*(target**2-v**2)/(2*dip)
    incoming=np.sqrt((v*4.93)**2-2*9.81*.00195)
    dur+=.0039/(v*4.93+incoming)
    return dur,incoming,entry,work,peak

def strikes(take,me,*,iterations=3,presses=None):
    key,at,off,vel,touch,shade,rate=np.array([(u.key,u.on,u.end,u.velocity,u.touch,u.shade,u.gate) for u in take]).T
    if not presses:
        dur,incoming,entry,work,peak=_inverse(key,vel,touch,iterations)
    else:
        # A pressure-driven note already has a solved key history. Only invert
        # the ordinary notes. Repeated-note state belongs to the combined list.
        plain=np.ones(len(take),dtype=bool)
        plain[list(presses)]=False
        dur,incoming,entry,work,peak=np.zeros((5,len(take)))
        if plain.any():
            dur[plain],incoming[plain],entry[plain],work[plain],peak[plain]=_inverse(
                key[plain],vel[plain],touch[plain],iterations)
        for j,s in presses.items():
            dur[j],incoming[j],work[j],peak[j]=s.duration_s,s.impact_m_s,s.work_j,s.peak_n
    impact=at-dur
    ctrl=51.8+29.85*np.log2(incoming)
    layer=(ctrl-1)/8.2+.42+1.48*(touch-.335)-.63+shade
    after=np.full_like(key,20000.)
    prev={}
    for i,k in enumerate(key):
        if k in prev:
            j=prev[k]
            after[j]=at[i]
            off[j]=min(off[j],impact[i]-.008)
            if presses and i in presses and off[j]+.074-.033*rate[j]>impact[i]+1e-12:
                raise ValueError(f'Key {int(k)} has not returned to rest before press {i}')
            layer[i]+=.16*np.exp(-(at[i]-at[j])/.21)*np.tanh(2*(incoming[i]-incoming[j]))
        prev[k]=i
    e=np.zeros((len(take),32));eff=np.zeros((len(take),15))
    for col,val in [(me.KEY,key),(me.ON,impact),(me.AT,at),(me.OFF,off),(me.NEXT,after),
                    (me.CMD,np.arange(len(take))),(me.VEL,ctrl),(me.SPEED,incoming),(me.ENTRY,entry),
                    (me.WORK,work),(me.PEAK,peak),(me.LAYER,np.clip(layer,3,15)),(me.RELEASE,rate)]:
        e[:,col]=val
    eff[:,me.COLOUR]=np.minimum(0.,(vel-24)*.52)
    assert (at>0).all() and np.isfinite(e).all()
    if not (off>at+.009).all():
        for j in np.flatnonzero(off<=at+.009)[:5]:print('reset',take[j],off[j]-at[j])
        raise ValueError('key reset')
    return e,eff

class Pedals:
    def __init__(self, context=None):
        self.right = []
        self.hold = []
        self.soft = []

    def stroke(self,a,b,peak=.87,join=0.,rise=.081,fall=.098):
        if b<=a:raise ValueError((a,b))
        self.right.append((a,b,peak,join,rise,fall))

    def colour(self,a,b,peak=.66,change=.27):
        self.soft.append((a,b,peak,change))

    def catch(self,a,b,keys):
        self.hold.append((a,b,sorted(keys)))

    def lanes(self,t,events,me,start):
        clock=t+start
        right=np.zeros_like(t)
        soft=np.zeros_like(t)
        mid=np.zeros_like(t)
        moves=[]
        def assign(lane,x,y,noise):
            if x[-1]<clock[0] or x[0]>clock[-1]:return
            lo,hi=np.searchsorted(clock,[x[0],x[-1]])
            assert np.all(np.diff(x)>0), (x,y)
            chunk=lane[lo:hi]
            np.maximum(chunk,PchipInterpolator(x,y)(clock[lo:hi]),out=chunk)
            for i,sign in [(1,1),(len(x)-1,0)]:
                u=x[i]-start
                if 0<u<t[-1]:
                    moves.append([u,sign,noise*abs(y[i]-y[i-1])])
        for j,(a,b,d,h,r,f) in enumerate(self.right):
            after=self.right[j+1] if j+1<len(self.right) else None
            cont=after and abs(after[0]-b)<.00001
            keep=after[3] if cont else 0
            assert not h or j>0 and abs(self.right[j-1][1]-a)<.00001,(j,a)
            if after and b>after[0]+.00005: raise ValueError(('pedal overlap',j,b,after[0]))
            r=min(r,(b-a)*.36)
            f=min(f,(b-a)*.4)
            x=([a-.047] if not h else [])+[a,a+r,b-f,b]+([] if cont else [b+.05])
            y=([0] if not h else [])+[h,d,d-.024,keep]+([] if cont else [0])
            lo,hi=np.searchsorted(clock,[x[0],x[-1]])
            if hi>lo:
                right[lo:hi]=PchipInterpolator(x,y)(clock[lo:hi])
                for u,dn,gain in [(a+r,1,d-h),(b,0,d-keep)]:
                    if 0<u-start<t[-1]:moves.append([u-start,dn,.088*gain])
        for a,b,d,r in self.soft:
            assign(soft,[a-r,a,b,b+r],[0,d,d-.04,0],.053)
        expected=[]
        for a,b,keys in self.hold:
            if a<start or b>clock[-1]:continue
            assign(mid,[a-.063,a-.002,a+.068,b-.072,b,b+.068],[0,.495,.954,.921,.5,0],.068)
            expected.append(keys)
        for lane in (right,soft,mid):
            assert np.isfinite(lane).all() and lane.min()>-1e-9 and lane.max()<=1.+1e-9
            np.clip(lane,0.,1.,out=lane)
        if np.any((mid>.001)&(soft>.001)):raise ValueError('left foot conflict')
        if mid.max():
            last=np.flatnonzero(mid>.001)
            left=np.flatnonzero(soft>.001)
            if len(left):
                gaps=np.abs(np.subtract.outer([j for j in last[1:] if mid[j-1]<=.001]+
                         [j for j in last if j<len(mid)-1 and mid[j+1]<=.001],left))
                assert gaps.min()>=350, ('move the left foot',gaps.min())
        # The lever travel follows calculated downstroke and key return.
        # Evaluate samples only at latch edges, avoiding a 600k x 88 matrix.
        middle_edges=np.flatnonzero(np.diff((mid>.5).astype(int)))+1
        ii=np.unique(np.r_[0,middle_edges-1,middle_edges,len(t)-1])
        levers=np.zeros((len(ii),88))
        for j,i in enumerate(ii):
            at,on,off=events[:,me.AT],events[:,me.ON],events[:,me.OFF]
            depth=np.minimum((t[i]-on)/(at-on),1-(t[i]-off)/.043)
            np.maximum.at(levers[j],events[:,me.KEY].astype(int)-21,np.clip(depth,0,1))
        caps=sostenuto.catches(t[ii],mid[ii],levers)
        for u in caps:
            for col in ['frame','off_frame']:u[col]=int(ii[u[col]])
        if [a['keys'] for a in caps]!=expected:
            raise ValueError(('recheck latch',expected,caps))
        return NS(seconds=len(t)/1000.,pedal=right,soft=soft,mid=mid,
                  moves=np.array(sorted(moves)).reshape(-1,3),caps=caps)
