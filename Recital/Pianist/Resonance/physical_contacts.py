"""Physical player port. Seconds, mm, newtons, m/s. No note targets."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from math import degrees, log2, sqrt, hypot

import numpy as np

if __package__:
    from . import key_press as kp
    from .wire_port import WireImpulse
else:
    import key_press as kp
    from wire_port import WireImpulse


@dataclass(frozen=True)
class Point:
    time: float
    xy: tuple[float, float]
    force: tuple[float, float, float]
    finger_axis: tuple[float, float, float] | None = None

    @classmethod
    def polar(cls, time, xy, newtons, direction_deg=0., angle_deg=0., finger_axis=None):
        p = kp.Press(newtons, xy, direction_deg, angle_deg)
        return cls(time, p.position_mm, p.force(), finger_axis)

    def __post_init__(self):
        kp.scalar(self.time, 'time')
        for name, n in [('xy',2), ('force',3), ('finger_axis',3)]:
            seq = getattr(self, name)
            if name == 'finger_axis' and seq is None:
                continue
            if len(seq) != n:
                raise ValueError(name)
            object.__setattr__(self, name, tuple(kp.scalar(v, name) for v in seq))
        if self.finger_axis is not None and not hypot(*self.finger_axis):
            raise ValueError('Zero finger axis')

    def on(self, key):
        """Resolve one controller sample for Action.advance."""
        geometry = kp.Contact.make(key, kp.Press(0., self.xy, 0., 0.))
        return kp.Contact(geometry.x, geometry.arm, geometry.height,
                          geometry.rad_mm, self.force)


@dataclass(frozen=True)
class Contact:
    key: int
    points: tuple[Point, ...]
    source: str = ''

    def __post_init__(self):
        points = tuple(self.points)
        object.__setattr__(self, 'points', points)
        times = tuple(p.time for p in points)
        if len(points)<2 or times[0]<0 or any(a>=b for a,b in zip(times,times[1:])):
            raise ValueError('Give increasing contact times')
        object.__setattr__(self, '_times', times)
        for p in points:
            kp.Contact.make(self.key, kp.Press(0., p.xy, 0., 0.))
        # A line between valid endpoints can cross the cutout beside a sharp.
        for a,b in zip(points,points[1:]):
            if min(a.xy[1],b.xy[1]) < kp.TAIL < max(a.xy[1],b.xy[1]):
                w = (kp.TAIL-a.xy[1])/(b.xy[1]-a.xy[1])
                x = a.xy[0]+w*(b.xy[0]-a.xy[0])
                kp.Contact.make(self.key, kp.Press(0., (x,kp.TAIL), 0., 0.))

    def at(self, t):
        i = bisect_right(self._times, t)
        if i == 0 or i == len(self.points):
            return None
        a, b = self.points[i-1:i+1]
        w = (t-a.time)/(b.time-a.time)
        def mix(u,v):
            return tuple(x+w*(y-x) for x,y in zip(u,v))
        x,y = mix(a.xy,b.xy)
        j = int(self.key%12 in kp.BLACK)
        return kp.Contact(x, kp.bed.PIVOTS[j]-y, j*kp.bed.H-kp.bed.PZ,
                          kp.bed.PITCH[j]/kp.DIP, mix(a.force,b.force))


@dataclass
class Blow:
    key: int
    start: float
    escape: float
    launch: float
    at: float | None
    speed: float
    work: float
    peak: float
    release: float | None = None
    reset: float | None = None
    rest: float | None = None


class Action:
    """One evolving key. Step with simultaneous instantaneous pressure centres."""
    def __init__(self, key):
        kp.surface(key)
        self.key = key
        self.mass, self.bias, self.drag = kp.action(key)
        self.rad = kp.bed.PITCH[int(key%12 in kp.BLACK)]/kp.DIP
        self.q = self.v = self.work = self.peak = self.time = 0.
        self.start = None
        self.armed = True
        self.blocked_until = 0.
        self.blows = []
        self.loads = ()

    def state(self):
        """Controller feedback now. Free height is relative to let-off."""
        flight = None
        phase = 'engaged' if self.armed else 'disengaged'
        if self.blows and not self.armed:
            b = self.blows[-1]
            elapsed = self.time-b.escape
            if self.time < (b.at or self.blocked_until):
                phase = 'flight'
                flight = (1000*elapsed*(b.launch-.5*kp.GRAVITY*elapsed),
                          b.launch-kp.GRAVITY*elapsed)
        return dict(time=self.time, depth_mm=self.q, rotation_deg=degrees(self.q*self.rad),
                    speed_m_s=self.v, phase=phase, flight_mm_m_s=flight, loads=self.loads)

    def advance(self, end, contacts):
        """Advance by at most 0.25 ms. Contacts are sampled at the midpoint."""
        dt = end-self.time
        if not 0 < dt <= .000250001:
            raise ValueError('Use a positive step up to 0.25 ms')
        mid = max(0.,min(kp.DIP,self.q+500*dt*self.v))
        self.loads = tuple(c.load(mid) for c in contacts)
        drive = sum(a.equivalent_n for a in self.loads)
        mass = self.mass if self.armed else .065
        net = drive-self.bias-.109*mid/kp.LET_OFF-self.drag*self.v
        acc = net/(mass+.5*self.drag*dt)
        v = self.v + dt*acc
        q = self.q + 500.*dt*(self.v+v)
        if self.armed and self.start is None and v>0:
            self.start = self.time
            self.work = self.peak = 0.
        if self.armed and self.start is not None:
            self.peak = max(self.peak, drive)
            self.work += .001*drive*(min(kp.LET_OFF,q)-self.q)
            if q >= kp.LET_OFF:
                dx = .001*(kp.LET_OFF-self.q)
                speed = sqrt(max(0.,self.v**2+2*acc*dx))
                escape = self.time+2*dx/(self.v+speed)
                launch = kp.RATIO*speed
                energy = launch**2 - 2*kp.GRAVITY*kp.FLIGHT
                hit = sqrt(max(0.,energy))
                at = escape+2*kp.FLIGHT/(launch+hit) if energy>0 else None
                self.blows.append(Blow(self.key, self.start, escape, launch, at, hit,
                                       self.work, self.peak))
                self.armed = False
                self.blocked_until = at+.012 if at else escape+2*launch/kp.GRAVITY
        if not self.armed:
            b = self.blows[-1]
            if v < 0 and b.release is None:
                b.release = end
            if q <= kp.LET_OFF-2.25 and end >= self.blocked_until:
                b.reset = end
                self.armed = True
                # Inelastic pickup of reflected hammer inertia.
                v *= mass/self.mass
                self.start = None
        if q <= 0:
            if self.blows and self.blows[-1].rest is None:
                self.blows[-1].rest = end
            self.start = None
            q = v = 0.
        elif q >= kp.DIP:
            q,v = kp.DIP,0.
        self.time, self.q, self.v = end, q, v


@dataclass
class Performance:
    t: np.ndarray
    travel: np.ndarray
    feedback: dict
    blows: list[Blow]
    lanes: dict
    catches: list
    controls: dict
    impulses: tuple[WireImpulse, ...]

    def take(self, studio):
        take = studio.take(len(self.t)/1000., self.controls, native=True)
        take.meta['wire_impulses'] = [asdict(p) for p in self.impulses]
        return take


def _events(blows, seconds, M):
    hits = [b for b in blows if b.at is not None]
    e = np.zeros((len(hits),32))
    f = np.zeros((len(hits),15))
    prior = {}
    for i,b in enumerate(hits):
        if b.at >= seconds-.013 or b.release is None:
            raise ValueError('Leave room for flight and release')
        # The fitted receiver needs a calibration coordinate. The wire solver
        # consumes the unquantized impact in m/s, even below the softest fit.
        vel = 51.8+29.85*log2(b.speed)
        if vel>127:
            raise ValueError('Beyond calibrated hammer range')
        layer = (vel-1)/8.2+.42-1.48*.335-.63
        if b.key in prior:
            j = prior[b.key]
            e[j,M.NEXT] = b.at
            layer += .16*np.exp(-(b.at-e[j,M.AT])/.21)*np.tanh(2*(b.speed-e[j,M.SPEED]))
        prior[b.key] = i
        off = max(b.at+1/48000,b.release)
        e[i,[M.KEY,M.ON,M.ESC,M.AT,M.SPEED,M.OFF,M.LIFT,M.UP,M.NEXT,M.CMD]] = (
            b.key,b.start,b.escape,b.at,b.speed,off,off,b.rest or b.reset or seconds,20000.,i)
        e[i,[M.PEAK,M.WORK,M.VEL,M.LAYER,M.RELEASE,M.DEPTH,M.DEEP]] = (
            b.peak,b.work,vel,np.clip(layer,3,15),.55,kp.LET_OFF,kp.DIP)
        f[i,[M.START,M.GOAL,M.FREE,M.INTENT,M.COLOUR]] = (
            b.start,b.at,off,vel,min(0.,(vel-24)*.52))
    return e,f


def solve(seconds, contacts, *, damper=(), soft=(), sostenuto=(), impulses=(), subdivisions=4):
    """Offline controller. Each pedal is a series of (seconds, fraction) knots."""
    if __package__:
        from . import score_take
    else:
        import score_take
    C = score_take.mechanics().C
    import dampers
    n = round(kp.scalar(seconds,'seconds')*1000)
    if not 1<n<2400000 or type(subdivisions)!=int or subdivisions<4:
        raise ValueError('Check duration and substeps')
    t = np.arange(n)*.001
    travel = np.zeros((n,88),'f')
    keys = {}
    for c in contacts:
        if c.points[-1].time>t[-1]:
            raise ValueError('Contact outside performance')
        keys.setdefault(c.key,[]).append(c)
    blows,feedback = [],{}
    for key, tracks in keys.items():
        a = Action(key)
        # Split at each knot too, so even short pulses contribute their impulse.
        edges = sorted({p.time for c in tracks for p in c.points})
        fields = ('depth_mm','rotation_deg','speed_m_s','normal_n','torque_nmm',
                  'guide_y_nmm','guide_z_nmm','limited','armed')
        values = np.zeros((n,len(fields)))
        values[:, -1] = 1
        first = int(1000*edges[0])
        a.time = t[first]
        active = []
        pending = sorted(tracks,key=lambda c:c.points[0].time,reverse=True)
        for j in range(first+1,n):
            if not pending and not active and a.q==0 and a.armed:
                break
            limited = False
            cuts = edges[bisect_right(edges,t[j-1]):bisect_right(edges,t[j])]
            stops = sorted(set(cuts+[(j-1+i/subdivisions)*.001 for i in range(1,subdivisions+1)]))
            for end in stops:
                mid = .5*(end+a.time)
                while pending and pending[-1].points[0].time<=mid:
                    active.append(pending.pop())
                active = [c for c in active if c.points[-1].time>mid]
                a.advance(end, [v for c in active if (v:=c.at(mid)) is not None])
                limited |= any(v.limited for v in a.loads)
            travel[j,key-21] = a.q/kp.DIP
            values[j] = (a.q,degrees(a.q*a.rad),a.v,
                         *(sum(getattr(v,k) for v in a.loads) for k in fields[3:7]),
                         limited,a.armed)
        if a.q or not a.armed:
            raise ValueError(f'Leave time for key {key} to return')
        feedback[key] = dict(zip(fields,values.T))
        blows.extend(a.blows)
    blows.sort(key=lambda b:b.escape if b.at is None else b.at)
    e,f = _events(blows,n/1000,C.M)
    lanes,moves = {},[]
    for name, knots in [('damper',damper),('soft',soft),('sostenuto',sostenuto)]:
        lane = lanes[name] = np.zeros(n)
        if not len(knots):
            continue
        u,v = np.asarray(knots,float).T
        if (not np.isfinite([u,v]).all() or u[0]<0 or u[-1]>t[-1] or v[0] or v[-1]
                or np.any(np.diff(u)<=0) or v.min()<0 or v.max()>1):
            raise ValueError('Check pedal times, limits and endpoints')
        lane[:] = np.interp(t,u,v)
        start = v[0]
        for i,dv in enumerate(np.diff(v)):
            if dv and (i+2==len(v) or dv*(v[i+2]-v[i+1])<=0):
                moves.append([u[i+1],int(dv>0),.075*abs(v[i+1]-start)])
                start = v[i+1]
    mid = lanes['sostenuto']
    edges = np.flatnonzero(np.diff((mid>.5).astype(int)))+1
    support = travel.copy()
    catches = []
    for lo,hi in edges.reshape(-1,2):
        cols = np.flatnonzero(travel[lo,:dampers.LAST-20]>=.73)
        catches.append(dict(frame=int(lo),off_frame=int(hi),keys=(cols+21).tolist()))
        ramp = np.clip((hi+12-np.arange(lo,min(n,hi+13)))/12.,0.,1.)
        for col in cols:
            lane = support[lo:lo+len(ramp),col]
            np.maximum(lane,(travel[lo,col]-.05)*ramp,out=lane)
    pad = int(np.ceil((n/1000)*1000))-n
    controls = dict(events=e,commands=f,bars=np.array([0.]),t=np.arange(n+pad)*.001,
                    moves=np.asarray(sorted(moves),float).reshape(-1,3),
                    x=np.pad(support,((0,pad),(0,0))),
                    pedal=np.pad(lanes['damper'],(0,pad)),soft=np.pad(lanes['soft'],(0,pad)))
    impulses = tuple(impulses)
    if any(not isinstance(p,WireImpulse) or p.ms>=n for p in impulses):
        raise ValueError('Use WireImpulse within the performance')
    return Performance(t,travel,feedback,blows,lanes,catches,controls,impulses)
