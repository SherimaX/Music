"""Reduced structural sounds of a key, shank, keybed and returning damper.
Frequencies of the leading families follow Askenfelt's touch observations.
No audio buffers or recorded noises. Short unit responses are cached in RAM.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import dampers
from wires import SR


@dataclass(frozen=True)
class Touch:
    key: float = 1.
    bed: float = 1.
    shank: float = 1.
    return_key: float = 1.
    seat: float = 1.
    # Green punching contact time in seconds. Zero reproduces the early study.
    punching: float = 0.
    # Optional resolved hammer-reaction path. Set shank to zero when in use.
    rail: float = 0.


@dataclass(frozen=True)
class Contact:
    """One finger engagement and the subsequent action event, in SI."""
    finger_time: float
    entry_speed: float
    key_time: float
    key_speed: float


@lru_cache(88)
def family(key):
    # Sampled modal projection of the frame. Only broad bands are known.
    # Other frequencies approximate nearby modes. Direction and sign of
    # excitation vary smoothly along the width of the keyboard.
    t = np.arange(round(.18*SR))/SR
    frame = np.array([38.,81.,95.,104.,133.,169.,202.,250.,276.,301.,330.,
                      390.,458.,511.,597.,675.,746.,814.,1017.,1215.,1364.,1793.,2160.])
    rng = np.random.default_rng(3916)
    xy = np.sin(np.pi*(key-17)/96*rng.integers(1,12,len(frame)))
    f = np.array([290.,445.,914.,1250.,1710.,2470.,3080.])
    gen = np.random.default_rng(2100+key)
    f *= gen.uniform(.957,1.043,len(f))*(1+(key-60)*.0011)
    def impulse(freq,rate,amp,buildup):
        u = 2*np.pi*freq[:,None]*t
        ring = np.sin(u)*np.exp(-rate[:,None]*t)
        out = amp@ring
        # Finite rise time of a felt or cloth contact.
        out *= 1-np.exp(-t/buildup)
        out *= np.minimum(1.,(t[-1]-t)/.01)
        return out/np.sqrt(np.mean(out[:960]**2)+1.e-20)
    bottom = impulse(frame,38.+.074*frame,
                     xy*(frame/230.)**.47/(1.+(frame/440.)**2),.00078)
    finger = impulse(f,62.+.12*f,np.array([1.,-.62,.16,-.08,.04,-.02,.01]),.0006)
    hammer = impulse(f,93.+.085*f,np.array([.23,-.32,1.,.52,-.36,.19,-.10]),.00028)
    return bottom,finger,hammer


def add(out,start,signal,gain):
    lo = max(0,start)
    hi = min(len(out),start+len(signal))
    if hi>lo:
        out[lo:hi] += gain*signal[lo-start:hi-start]


def action(key,events,stats,motion,controls,amounts,contacts=None):
    bottom,finger,hammer = family(key)
    if amounts.punching:
        from keybed import responses,Bed
        onset,stop,release = responses(Bed(contact=amounts.punching))[:,key-21]
    y = np.zeros(len(motion)*48,dtype='f')
    for (t,v,off),s in zip(events,stats):
        i = round(t*SR)
        # Without continuous motion, use a travel estimate for a 46 mm blow.
        touch = t-.046/max(v,.4)
        bed = t+.005/max(v,.6)
        lift = off+.014
        incoming = v/5.
        departure = .19+.073*np.sqrt(v)
        attack = incoming
        if controls is not None:
            clock,d = controls
            a,b = np.searchsorted(clock,[max(0.,t-.17),t+.035])
            if b-a>2:
                x = d[a:b]
                rising = np.flatnonzero((x[1:]>.09)&(x[:-1]<=.09))
                if len(rising):
                    touch = clock[a+rising[-1]]
                deep = np.flatnonzero((x[1:]>.91)&(x[:-1]<=.91))
                if len(deep):
                    n = a+deep[-1]
                    speed = (d[n+1]-d[n])/(clock[n+1]-clock[n])
                    bed = clock[n]+(.91-d[n])/speed
                    incoming = np.clip(.010*speed,.05,.95)
            if amounts.punching:
                if b-a>2 and len(rising):
                    j = a+rising[-1]
                    attack = np.clip(.010*(d[j+1]-d[j])/(clock[j+1]-clock[j]),.015,.85)
                # A repeated key can reverse before hitting the rest cloth.
                # Use the observed upward crossing, or omit its return sound.
                a,b = np.searchsorted(clock,[max(0.,off-.055),off+.091])
                yk = d[a:b]
                falls = np.flatnonzero((yk[1:]<=.06)&(yk[:-1]>.06))
                if len(falls):
                    j = a+falls[np.argmin(abs(clock[a+falls]-off))]
                    speed = (d[j]-d[j+1])/(clock[j+1]-clock[j])
                    lift = clock[j]+(d[j]-.06)/speed
                    departure = np.clip(.010*speed,0.,.65)
                else:
                    departure = 0.
        if contacts is not None:
            # A 120 Hz skin trajectory may precede the actual key by
            # several frames. Use the integrated action when available.
            a = contacts[key,t]
            touch,attack = a.finger_time,a.entry_speed
            bed,incoming = a.key_time,a.key_speed
            if touch>bed or min(attack,incoming)<0.:
                raise ValueError("Invalid key timing or contact speed")
        if amounts.punching:
            # Balance-pin impulses from the three phases of the stroke.
            # Small key- and shank-bending terms retain their own paths.
            add(y,round(SR*touch),onset,attack*amounts.key)
            add(y,round(SR*touch),finger,.0028*v*amounts.key)
            add(y,i,hammer,.0074*s[3]/.012*amounts.shank)
            add(y,round(SR*bed),stop,incoming*amounts.bed)
            add(y,round(SR*lift),release,departure*amounts.return_key)
            continue
        # Force impulse (N s) and velocity (m/s) to pressure at a common
        # reference distance. The transmission constants are estimates.
        blow = s[3]/.012
        add(y,round(SR*touch),finger,.0042*v*amounts.key)
        add(y,round(SR*touch),bottom,.0023*v*amounts.key)
        add(y,i,hammer,.0068*blow*amounts.shank)
        add(y,i,bottom,.0085*blow*amounts.shank)
        add(y,round(SR*bed),bottom,.013*(.57*v+2.15*incoming)*amounts.bed)
        add(y,round(SR*bed)+21,finger,.0036*v*amounts.bed)
        add(y,round(SR*lift),bottom,-.0031*np.sqrt(v)*amounts.return_key)
        add(y,round(SR*lift),hammer,-.0012*np.sqrt(v)*amounts.return_key)
    if key<=dampers.LAST and amounts.seat:
        head = dampers.heads()[key]
        # Avoid duplicating collective tray noise for 71 nearly simultaneous
        # heads. Include just each played key's own first seating after lift.
        land = np.flatnonzero((motion[:-1,0]>head.rest)&(motion[1:,0]<=head.rest))
        for j,(_,_,off) in enumerate(events):
            idx = np.searchsorted(land,round(off*1000))
            if idx<len(land):
                n = land[idx]
                if n*.001>min(off+.095,events[j+1][0] if j+1<len(events) else np.inf):
                    continue
                momentum = -head.mass*min(0.,motion[n,1])
                add(y,(n+1)*48,bottom,-.84*momentum*amounts.seat)
    return y
