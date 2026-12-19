"""Force transmitted from a freely rotating hammer to the keybed.

An Euler-Bernoulli model of the continuous brass and maple rail and six
rigid action hangers. Hanger forces enter the planks at the twelve installed
frame screws. Only the frame sees the shank reaction in this approximation.
The comparatively small motion of the pin is not returned to the shank.
"""
from functools import lru_cache
from dataclasses import dataclass

import numpy as np
from scipy import linalg,fft,signal
import assembly
import keybed
import shank

SR = keybed.SR


@dataclass(frozen=True)
class Frame:
    brass: float = 98.e9
    maple: float = 11.5e9
    rail_loss: float = .032
    spacing: float = .024
    # Radial inertia of the other actions carried by this rail is not
    # known. Include the fixed part of their mass.
    carried: float = .30
    limit: float = 2220.


def force(key,voice,s,detail=False):
    E,loss,limit = voice.shank
    modes = shank.flexure(key,voice.pressed_density,voice.wood_density,E)
    n = np.searchsorted(modes.frequency,limit)
    w = 2.*np.pi*modes.frequency[:n,None]
    # 1 - (vertical derivative of momentum / incident load). The
    # freely rotating mode also absorbs momentum, even at zero frequency.
    body = modes.momentum[0]
    flex = modes.momentum[1:n+1]@(s*s/(s*s+w*loss*s+w*w))
    return (body,flex) if detail else 1.-body-flex


def dimensions(plan):
    parts = assembly.parts()
    def vertex(n):
        return assembly.pivot(parts[n])
    def weight(n):
        return assembly._moments(parts[n]['design'])[0]
    screws = np.array([[vertex(f'FrameScrew_{j}_{i}') for i in range(2)]for j in range(6)])
    foot = screws[:,:,:2]
    m = np.array([weight(f'Hanger_{j}')*8500.+sum(weight(f'FrameScrew_{j}_{i}')*8500.
                  for i in range(2))for j in range(6)])
    G = np.array([vertex(f'ShankFlangeScrew_{k:03d}')[:2] for k in range(21,109)])
    if not np.all(np.diff(G[:,0])>0.):
        raise ValueError('Inconsistent rail coordinate')
    # The screws locate the rail along each section. A hanger rests on
    # both frame feet and follows their interpolated vertical motion.
    c = np.interp(foot[:,:,0].mean(1),G[:,0],G[:,1])
    b = (c-foot[:,0,1])/(foot[:,1,1]-foot[:,0,1])
    x = foot[:,0,0]*(1.-b)+b*foot[:,1,0]
    coupling = np.column_stack([1.-b,b])
    if np.any(coupling<0.):
        raise ValueError('Rail outside frame supports')
    inertia = []
    for material,E,rho in [('Tube',plan.brass,8500.),('Insert',plan.maple,695.)]:
        p = parts['HammerRail'+material]
        vol,centre,second = assembly._moments(p['design'])
        inertia.append((E,vol,rho,centre[1],second[1]))
    E,V,rho,z,j = np.asarray(inertia).T
    centre = (E*V)@z/np.sum(E*V)
    geometry = assembly.solid(parts['HammerRailTube'])[0][:,0]
    left,right = geometry.min(),geometry.max()
    length = right-left
    bend = np.sum(E*V*(j-2*centre*z+centre**2))/length
    fixed = sum(weight(f'ShankFlange_{k:03d}')*780.+weight(f'ShankFlangeScrew_{k:03d}')*8500.
                +plan.carried*assembly.inertia(k)[0]for k in range(21,109))
    mass = (np.sum(V*rho)+fixed)/length
    if not (left<=min(x.min(),G[:,0].min()) and right>=max(x.max(),G[:,0].max())
            and bend>0. and mass>0.):
        raise ValueError(('Check rail geometry',left,x.min(),G[:,0].min(),right,x.max(),G[:,0].max(),bend,mass))
    return (left,right),foot,coupling,m,x,G[:,0],bend,mass


def beams(nodes,bend,mass,sites):
    n = len(nodes)*2
    M = np.zeros((n,n))
    K = np.zeros((n,n))
    F = np.zeros((len(sites),n))
    for i,l in enumerate(np.diff(nodes)):
        ix = slice(2*i,2*i+4)
        M[ix,ix] += mass*l/420.*np.array([[156,22*l,54,-13*l],[22*l,4*l*l,13*l,-3*l*l],
                              [54,13*l,156,-22*l],[-13*l,-3*l*l,-22*l,4*l*l]])
        K[ix,ix] += bend/l**3*np.array([[12,6*l,-12,6*l],[6*l,4*l*l,-6*l,2*l*l],
                              [-12,-6*l,12,-6*l],[6*l,2*l*l,-6*l,4*l*l]])
    for row,s in zip(F,sites):
        i = min(len(nodes)-2,max(0,np.searchsorted(nodes,s)-1))
        l = nodes[i+1]-nodes[i]
        r = (s-nodes[i])/l
        row[2*i:2*i+4] = ((1.-r)**2*(1.+2.*r),l*r*(1.-r)**2,
                           r*r*(3.-2.*r),l*r*r*(r-1.))
    return M,K,F


def assembly_modes(plan=Frame(),bed=keybed.Bed()):
    (left,right),foot,c,m,x,sites,bend,mass = dimensions(plan)
    # Bed eigenvectors carry unit modal mass.
    omega,_,shape,xy,area,points = keybed.solve(bed,points_extra=foot.reshape(-1,2))
    s = (points.reshape(6,2,-1)*c[:,:,None]).sum(1)
    base = np.r_[left,x,right]
    z = np.concatenate([np.linspace(a,b,max(2,int(np.ceil((b-a)/plan.spacing))+1))[:-1]
                        for a,b in zip(base,base[1:])]+[base[-1:]])
    B,K,F = beams(z,bend,mass,sites)
    pins = 2*np.searchsorted(z,x)
    n = len(omega)
    free = np.setdiff1d(np.arange(len(B)),pins)
    H = np.zeros((len(B),n+len(free)))
    H[free,n+np.arange(len(free))] = 1.
    H[pins,:n] = s
    M = H.T@B@H
    M[:n,:n] += np.eye(n)+(s.T*m)@s
    T = H.T@K@H
    T[:n,:n] += np.diag(omega**2)
    w,U = linalg.eigh(T,M,subset_by_value=(1.,(2.*np.pi*plan.limit)**2))
    # Strain-energy weighted material loss.
    rel = np.sum((omega[:,None]*U[:n])**2,axis=0)/w
    a = bed.support*rel+.5*np.sqrt(w)*(bed.loss*rel+plan.rail_loss*(1.-rel))
    if np.any(a<=0.) or np.any(rel>1.0001):
        raise ArithmeticError('Non-passive rail')
    return np.sqrt(w),a,F@H@U,shape@U[:n],xy,area,rel


@lru_cache(4)
def receivers(plan=Frame()):
    """Unit vertical rail impulses to pressure at a one-metre reference."""
    omega,alpha,source,shape,xy,area,rel = assembly_modes(plan)
    q = keybed.radiators(omega,shape,xy,area)
    mag = np.sqrt(np.mean(abs(q)**2,axis=0))
    phase = np.angle(q[len(q)//2])
    n = 32768
    t = np.arange(n//2)/SR
    wd = np.sqrt(omega**2-alpha**2)
    coef = -2.*alpha+1j*(omega**2-2.*alpha**2)/wd
    dt = np.real((mag*np.exp(1j*phase)*coef)[:,None]*np.exp((-alpha+1j*wd)[:,None]*t))
    dt *= .5+.5*np.cos(np.pi*np.clip((t-.31)/.03,0.,1.))
    dt[:,0] -= dt.sum(1)
    return fft.rfft((1.2/(2.*np.pi))*(source@dt),n)


@lru_cache(6)
def response(density,wood,model,plan=Frame()):
    from types import SimpleNamespace
    v = SimpleNamespace(pressed_density=density,wood_density=wood,shank=model)
    H = receivers(plan)
    n = 2*(H.shape[-1]-1)
    f = fft.rfftfreq(n,1./SR)
    s = 2j*np.pi*f
    Q = np.stack([force(k,v,s)for k in range(21,109)])
    # Avoid a sharp edge at Nyquist. Shank modes above the cutoff and
    # frame modes above the Ritz range are not resolved.
    w = .5+.5*np.cos(np.pi*np.clip((f-12300.)/8500.,0.,1.))
    out = fft.irfft(H*Q*w)
    out[:,-2400:] *= np.linspace(1.,0.,2400)
    # Unit impulse response uses N s. Convert the input force samples
    # (newtons) to impulse using the audio sampling interval.
    return (out/SR).astype('f')
