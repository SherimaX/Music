"""Grand damper return. SI units, 1 kHz controls and a 4 kHz mechanical step.
The head and the reflected inertia of the underlever form one coordinate.
Contact is unilateral. Acoustic losses use the loaded felt and its footprint
in a separate modal solve. This is a reduced model of wool, not a FE contact solve.
"""
import csv
import os
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import struct

import numpy as np
from numba import njit

REC = Path(__file__).resolve().parents[2]
GRAVITY = 9.80665
TRAVEL = .0065
LAST = 91
# Estimated effective bulk densities, kg/m^3. Finish included with wood.
RHO = dict(Polished_Damper=650., White_Wool=220., Damper_Liner=300.,
           Aged_Brass=8500., German_Silver=8600., Boxwood=930.,
           Regulating_Brass=8500., Bushing_Cloth=330., Cushion_Red=340.,
           Action_Hornbeam=780., Balance_Lead=11340.)


@dataclass(frozen=True)
class Head:
    weight: float  # N referred to the vertical travel of the head
    mass: float    # kg of effective inertia at the same point
    clear: np.ndarray      # wire x pad, metres
    centre: np.ndarray     # wire x pad, fraction of the speaking length
    width: np.ndarray      # two footprints as fractions of the length

    def footprint(self, partials):
        """Average sin^2 across each pad, including the finite-width node case."""
        n = np.asarray(partials)
        g = np.cos(2*np.pi*self.centre[..., None]*n)
        return .5*(1-g*np.sinc(self.width[:, None]*n))

    @property
    def rest(self):
        return float(np.mean(self.clear))


@lru_cache(None)
def _moments(design):
    # Integrate the signed tetrahedra of a closed LOD0 solid. Its vertex order
    # in file coordinates is y,x,z. First/second moments about local origin.
    from acoustic_solids import read_component
    raw = read_component(design + '.lod')
    magic,n,m = struct.unpack_from('<3I',raw)
    if magic!=0xd274:
        raise ValueError(design)
    v = np.frombuffer(raw,'<f4',3*n,12).reshape(-1,3).astype(float)*.01
    faces = np.frombuffer(raw,'<i4',m,12+12*n).reshape(-1,3)
    xyz = v[faces]
    a,b,c = xyz.transpose(1,0,2)
    vol = (a*np.cross(b,c)).sum(axis=1)/6
    t = (xyz.sum(axis=1))
    first = np.sum(t*vol[:,None],axis=0)/(4*vol.sum())
    second = np.sum((t*t+(xyz*xyz).sum(axis=1))*vol[:,None],axis=0)/(20*vol.sum())
    return abs(vol.sum()),first[[0,2]],second[[0,2]]


@lru_cache(1)
def heads():
    parts = {k:{} for k in range(21,LAST+1)}
    with (REC/'Validation/Assembly/Parts.csv').open(encoding='utf-8-sig') as file:
        for r in csv.DictReader(file):
            if not r['section'].startswith('Dampers/') or not r['midi']:
                continue
            if (r['owner'].startswith(('Damper_','Underlever_','DamperTop_'))
                    or r['part'].startswith(('Underlever_','Damper_'))):
                parts[int(r['midi'])][r['part']] = r
    wool = json.loads((REC/'Validation/Assembly/Wool.json').read_text('utf8'))
    clear = {(p['member'],p['position']):p['release_mm']*.001 for p in wool['measurements']}
    wires = json.loads((REC/'Art/Instrument/Stringing_I/Members.json').read_text('utf8'))
    def pivot(p):
        return np.array([float(p['pivot_y_mm']),float(p['pivot_z_mm'])])*.001
    out = {}
    for k,assembly in parts.items():
        axis = pivot(assembly[f'Underlever_{k:03d}'])
        arm = axis[0]-pivot(assembly[f'DamperTopPin_{k:03d}'])[0]
        force = mass = 0.
        for p in assembly.values():
            volume,centroid,moment2 = _moments(p['design'])
            kg = volume*RHO[p['materials']]
            if p['part'].startswith('Underlever_') or p['owner'].startswith('Underlever_'):
                d = pivot(p)-axis
                force -= GRAVITY*kg*(d[0]+centroid[0])/arm
                mass += kg*np.sum(d*d+2*d*centroid+moment2)/arm**2
            else:
                mass += kg
                force += kg*GRAVITY
        footprint = np.array([float(assembly[f'Damper_{k}_{i:03d}']['depth_mm']) for i in (3,4)])
        xs,ds = [],[]
        for wire in wires:
            if wire['midi']!=k:
                continue
            a = np.asarray(wire['front_bearing'])
            length = np.linalg.norm(wire['front_and_rear_bridge'][0]-a)
            xs.append([np.linalg.norm(p['point']-a)/length for p in wire['wool']])
            ds.append([clear[wire['member'],p['pad']] for p in wire['wool']])
        out[k] = Head(force,mass,np.asarray(ds),np.asarray(xs),footprint/length)
    assert len(out)==71 and sum(h.clear.size for h in out.values())==384
    return out


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")))
def _fall(support,mass,load,rest,zeta):
    # Linearised stiffness at static compression. Damping falls towards zero
    # on separation. A retreating tray cannot pull a falling head down.
    power = 1.4
    c = 2*zeta*(power*mass*load/rest)**.5
    dt = .00025
    y = np.zeros((len(support),3))
    floor = h = support[0]
    v = 0.
    for i in range(len(y)):
        step = (support[i]-floor)*.25
        for j in range(4):
            floor += step
            d = max(0.,1.-h/rest)
            reaction = 0.
            if d>0.:
                reaction = max(0.,load*d**power-c*v*min(1.,d**.5))
            v += dt*((reaction-load)/mass-2.5*v)
            h += dt*v
            if h<=floor and floor>0.:
                h = floor
                v = max(v,step/dt)
            if h>=.0065:
                h = .0065
                v = min(v,0.)
        y[i,0],y[i,1],y[i,2] = h,v,reaction
    return y


def motion(key, depth, pedal, contact=1/3, zeta=.81):
    """Supported by whichever is higher. Nominal breakaway at contact.
    1/3 is a regulation trial inspired by Spirio's *solenoid* contact point.
    It is not a measurement of the player's pedal or a change to the rig.
    """
    head = heads()[key]
    if not 0<contact<1 or zeta<=0:
        raise ValueError('Invalid regulation')
    gap = head.rest
    tray = gap+(TRAVEL-gap)*(np.asarray(pedal,dtype=float)-contact)/(1.-contact)
    lift = TRAVEL*(np.asarray(depth,dtype=float)-.36)/.64
    floor = np.clip(np.maximum(lift,tray),0.,TRAVEL)
    if len(floor)==0 or not np.isfinite(floor).all():
        raise ValueError('Damper control must be a finite time series')
    return _fall(floor,head.mass,head.weight,gap,zeta)


def key_lane(events, ms, controls=None):
    """Use actual key travel when supplied. Tests with no key lane get an
    explicit short key stroke. A recorded impact requires a lifted damper.
    """
    if controls is None:
        d = np.zeros(ms)
    else:
        t,x = controls
        d = np.interp(np.arange(ms)*.001,t,x)
    for at,_,off in events:
        i,j = max(0,round(at*1000)),min(ms,round(off*1000))
        if controls is None:
            a,b = max(0,i-35),min(ms,j+15)
            d[a:i] = np.maximum(d[a:i],np.linspace(0,1,i-a,endpoint=False))
            d[i:j] = 1.
            d[j:b] = np.maximum(d[j:b],np.linspace(1,0,b-j,endpoint=False))
        else:
            # Protect the brief escapement window if sub-frame interpolation
            # of two hands fails to reach the key threshold on a quick repeat.
            a,b = max(0,i-3),min(ms,i+4)
            d[a:b] = np.maximum(d[a:b],.85)
    return d
