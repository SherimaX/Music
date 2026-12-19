"""D study, SI. Published scale totals plus a fit to the wrapped model of INRIA RT 425.
This is an acoustic surrogate, not a set of measured Hamburg factory dimensions.
"""
import numpy as np
import csv
import struct

TARGET_N = 45373 * 4.44822161526
STEEL_E = 202e9
STEEL_RHO = 7850.
COPPER_RHO = 8960.


def design(m, factor):
    key = m['midi']
    d = m['steel_mm']*.001
    f = 440*2**((key-69)/12)
    mu = STEEL_RHO*np.pi*d*d/4
    if m['wrap_mm']:
        L = np.interp(key,[21,24,30,33,36,40],[2.01,2.007,1.879,1.762,1.602,1.378])
        # Sparse bass tension anchors. Lowest keys extrapolated.
        T = np.interp(key,[21,24,26,30,33,36,40],[1590,1722,1798,1515,1190,915,741])
        bend = np.pi**3*STEEL_E*d**4/(64*L**2)
        copper_area = ((T+bend)/(2*L*f)**2-mu)/COPPER_RHO
        if copper_area<=0:
            raise ValueError('Impossible winding area')
        mu += COPPER_RHO*copper_area
    else:
        L = factor*.657*2**((60-key)/12.8)
        bend = np.pi**3*STEEL_E*d**4/(64*L**2)
        T = (2*L*f)**2*mu-bend
    return L,.12,mu,f,T,bend/T


def fit(keys):
    lo,hi = .97,1.05
    for _ in range(31):
        s = (lo+hi)*.5
        if sum(design(m,s)[4] for ms in keys.values() for m in ms)<TARGET_N:
            lo = s
        else:
            hi = s
    rows = [design(m,s) for ms in keys.values() for m in ms]
    assert len(rows)==243 and abs(sum(z[4] for z in rows)-TARGET_N)<.01
    return rows


def hammer(key):
    i = key-20
    return (.0112-.000062348*i,10**(.053097*i+7.6425),
            .00024295*i*i-.007703*i+2.337)


def board(rec):
    """Modal mass loading of four hardwood bridges, plus a 9 to 6 mm diaphragm.
    Taper law between known endpoints and maple density are estimates.
    """
    with np.load(rec/'Geometry/HallAir.npz') as a:
        xy = a['patch_m'][:,:2]
        area = a['patch_area_m2']
    normalized = 2*(xy-xy.min(0))/np.ptp(xy,axis=0)-1
    h = .009-.003*np.max(normalized**2,axis=1)
    # Integrate signed volume over the installed closed solids, in metres.
    mass = {}
    with (rec/'Validation/Assembly/Parts.csv').open(encoding='utf-8-sig') as f:
        for part in csv.DictReader(f):
            if part['section'] not in ('Belly/Bridge laminations','Belly/Bridges'):
                continue
            raw = (rec/'Work/Validation/Components'/(part['design']+'.lod')).read_bytes()
            magic,n,m = struct.unpack_from('<3I',raw)
            assert magic==0xd274
            vertices = np.frombuffer(raw,'<f4',3*n,12).reshape(-1,3).astype(float)*.01
            corners = np.frombuffer(raw,'<i4',m,12+12*n).reshape(-1,3)
            a,b,c = vertices[corners].transpose(1,0,2)
            kg = 670*abs((a*np.cross(b,c)).sum())/6
            unit = part['assembly']
            mass[unit] = mass.get(unit,0.)+float(kg)
    assert len(mass)==4
    return h,area,mass
