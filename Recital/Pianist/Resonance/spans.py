"""Use each installed speaking length and its own hammer intersection.

Dimensions are read from the bearings, strings and hammer meshes already
installed in Recital. The reference for work-normalisation of an entire
unison is the first string's generalised mass. This is a coordinate change,
not an assumption that the other strings have the same vibrating mass.
"""
from dataclasses import replace
from functools import lru_cache
import numpy as np
import standard
import stretch
import terminations
import winding


def points(w):
    a = .001*np.asarray(w['front_bearing'])
    d = .001*np.asarray(w['front_and_rear_bridge'][0])-a
    c = .001*np.asarray(w['hammer']['point'])-a
    p = (c@d)/(d@d)
    if not .015<p<.3 or np.linalg.norm(c-p*d)>w['outside_mm']*.001:
        raise ValueError(('Invalid forward intersection',w['member']))
    return np.linalg.norm(d),float(p)


def tune(keys,settings,wrap,trim,ratios=(),offsets=()):
    if not wrap:
        raise ValueError('Use actual helical windings with the installed spans')
    wires = [w for group in keys.values() for w in group]
    if [w['member'] for w in wires]!=list(range(len(wires))):
        raise ValueError('Expected a stable wire order')
    key = np.array([w['midi']-21 for w in wires])
    count = np.bincount(key)
    L,p = np.array([points(w) for w in wires]).T
    # A separate acoustic mensuration may be measured at one member of
    # each course. Preserve the ratios between individual mounted wires.
    # The hammer, pad centres and pad widths follow that change of scale
    # in fractional coordinates. A further hammer offset is in metres.
    # The support and microphone coordinates of the solid rig do not move.
    if ratios:
        a = np.asarray(ratios, dtype=float)
        if a.shape!=(88,) or not np.isfinite(a).all() or np.min(a)<=0.:
            raise ValueError('Need one positive speaking-length ratio for each key')
        if any(a[k-21]!=1. and g[0]['wrap_mm'] is not None for k,g in keys.items()):
            raise ValueError('The wound scale requires its own measured winding dimensions')
        L *= a[key]
    if offsets:
        b = np.asarray(offsets,dtype=float)
        if b.shape!=(88,) or not np.isfinite(b).all():
            raise ValueError('Need one finite striking displacement per key')
        p += b[key]/L
        if np.min(p)<=.015 or np.max(p)>=.3:
            raise ValueError('Acoustic strike outside the speaking length')
    f = 440.*2.**((key-48)/12.)
    left,right = terminations.fractions(keys,settings)
    left = left[key]
    mu = np.empty(len(key))
    EI = np.empty(len(key))
    corr = np.ones((8,len(key)))
    for i,w in enumerate(wires):
        if w['wrap_mm'] is not None:
            row = winding.blank(w,(L[i],p[i],0.,f[i],0.,0.),wrap)
            mu[i] = row[2]
            EI[i] = row[4]*row[5]*(L[i]/np.pi)**2
            corr[:,i] = winding.correction(w,row,settings,wrap)
        else:
            d = .001*w['steel_mm']
            mu[i] = standard.STEEL_RHO*np.pi*d**2/4.
            EI[i] = standard.STEEL_E*np.pi*d**4/64.
    def adjust(cents):
        goal = f*2.**(cents[key]/1200.)
        return goal,terminations.tension(L,mu,goal/corr[0],EI,left,right)
    def partials(cents):
        target,T = adjust(cents)
        x = terminations.roots(np.arange(1,9)[:,None],L,T,EI,left,right)[0]
        hz = corr*x*np.sqrt((T+EI*x*x)/mu)/(2.*np.pi)
        np.testing.assert_allclose(hz[0],target,atol=1.e-6,rtol=1.e-9)
        return np.add.reduceat(hz.T,np.cumsum(count)-count,axis=0)/count[:,None]
    cents = stretch.octave_checks(partials)
    if trim:
        if np.shape(trim)!=(88,) or not np.isfinite(trim).all():
            raise ValueError('Expected one tension adjustment per key')
        cents += np.asarray(trim)
    target,T = adjust(cents)
    B = (np.pi/L)**2*EI/T
    return keys,list(zip(L,p,mu,target,T,B)),cents


def course(wires,scale):
    return tuple(tuple(scale[w['member']]) for w in wires)


@lru_cache(512)
def uniform(rows,capo,settings,order,unison):
    """One exact end-condition solution per unwound wire."""
    z = terminations.solve(dict(front_kind='capo' if capo else 'agraffe'),
                           np.asarray(rows).T[:,:,None],settings,
                           np.arange(1.,order+1.),unison)
    s = np.sqrt(rows[0][0]*rows[0][2]/(np.asarray(rows)[:,0]*np.asarray(rows)[:,2]))
    return replace(z,norm=z.norm*s[:,None],impedance=z.impedance*s[:,None],
                   front=z.front*s[:,None])


def wound(wires,rows,v):
    fields = []
    for m,row in zip(wires,rows):
        z = winding.get(m,row,v.restraint,v.winding)
        s = np.sqrt(rows[0][0]*rows[0][2]/(row[0]*row[2]))
        fields.append(replace(z,transform=z.transform*s,impedance=z.impedance*s,
                              front=z.front*s) if s!=1. else z)
    return fields
