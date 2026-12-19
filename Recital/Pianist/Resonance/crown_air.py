"""Direct dipole radiation from hammer recoil during the collision.

Approximate each hammer head by a translating rigid sphere of equal
displaced volume. The moving air includes reactive near pressure and the
outgoing wave. Keep only direct and lid rays from the head. Units SI.
The balance of the keybed and the rest of the action is independent.
"""
from functools import lru_cache

import numpy as np
from scipy import fft,signal

import assembly
import pickup
import shank
import wires

SR = wires.SR


@lru_cache(264)
def centre(k,porosity=0.):
    """Acoustic volume centre and velocity arm, at the aimed strike."""
    if not 0.<=porosity<=1.:
        raise ValueError('Check the vented fraction of wool')
    a = assembly.parts()
    tag = 'Hammer_%03d'%k
    pivot = assembly.pivot(a[tag])
    h = wires.fixed()[0][k][0]['hammer']
    ang = h['strike_radians']
    c,s = np.cos(ang),np.sin(ang)
    total = 0.
    loc = np.zeros(3)
    for suffix,weight in (('_003',1.),('_004',1.-porosity),('_005',1.-porosity)):
        p = a[tag+suffix]
        vol,g,_ = assembly._moments(p['design'])
        arm = assembly.pivot(p)-pivot
        arm[1:] += g
        total += weight*vol
        loc += weight*vol*arm
    a0,y,z = loc/total
    centre = np.array([a0,c*y-s*z,s*y+c*z])
    tip = .001*(np.array(h['crown_reference'])-h['pivot'])
    return pivot+centre,centre,tip,float((total*3./(4.*np.pi))**(1./3.))


def accelerance(key,voice,arm,tip,s):
    """Cartesian acceleration of the moving volume per newton on wires."""
    L = tip[1]
    m = wires.hammer(key,voice)[0]
    # The hammer reaction is downward. The flange is free to turn.
    rigid = np.array([0.,arm[2]/L,-arm[1]/L])/m
    out = np.zeros((3,len(s)),complex)+rigid[:,None]
    if voice.shank:
        E,loss,limit = voice.shank
        modes = shank.flexure(key,voice.pressed_density,voice.wood_density,E)
        count = np.searchsorted(modes.frequency,limit)
        w = 2.*np.pi*modes.frequency[:count,None]
        response = s*s/(s*s+loss*w*s+w*w)
        tilt = -modes.axial[:count]/tip[2]
        out[1] += (arm[2]*tilt)@response
        out[2] -= (modes.participation[:count]+(arm[1]-L)*tilt)@response
    return out


def dipole(s,d,r,c=343.2,rho=1.2):
    """Pressure divided by radial acceleration. For an outgoing dipole
    differentiate (1+s*d/c) exp(-s*(d-r)/c) / d^2 at d=r and prescribe
    the normal velocity. The low frequency coefficient is rho*r^3/2.
    """
    x = s*r/c
    return rho*(r**3/d**2)*(1.+s*d/c)/(2.+2.*x+x*x)*np.exp(-s*(d-r)/c)


def impulse(voice,air,position,reference,keys=range(21,109),porosity=.22):
    keys = list(keys)
    heads = [centre(k,porosity) for k in keys]
    points = np.stack([a[0] for a in heads])
    ears = np.array(position)+np.array([[0.,-air.spacing/2.,0.],[0.,air.spacing/2.,0.]])
    mesh = pickup.scene()
    rays = pickup.visible(points,ears,*mesh)
    _,plane,normal,_ = mesh
    mirrored = ears-2.*((ears-plane)@normal)[:,None]*normal
    # Evaluate the causal transfer on a damped contour. A second half
    # catches the tail, instead of wrapping it behind the next strike.
    n = 16384
    offset = 16.
    f = fft.rfftfreq(n,1./SR)
    s = offset+2j*np.pi*f
    roll = .5+.5*np.cos(np.pi*np.clip((f-17200.)/5300.,0.,1.))
    out = np.zeros((len(keys),2,len(f)),np.complex128)
    for j,(k,info) in enumerate(zip(keys,heads)):
        xyz,arm,tip,r = info
        A = accelerance(k,voice,arm,tip,s)
        for i in range(2):
            for b,receivers in enumerate((ears,mirrored)):
                d = rays[b,i,j]
                if d<=0.:
                    continue
                along = (receivers[i]-xyz)/d
                C = dipole(s,d,r,air.speed)
                out[j,i] += np.exp(-air.loss(f)*d)*C*(along@A)*(.96 if b else 1.)
    t = np.arange(n//2)/SR
    out = fft.irfft(out*roll/reference)[:,:,:len(t)]*np.exp(offset*t)
    # Allow a short antialiasing skirt at the wave front. There should
    # be no pressure from the key before the first unblocked path.
    first = np.min(np.where(rays>0.,rays,np.inf),axis=0).T
    for j,(_,_,_,r) in enumerate(heads):
        w = np.clip(2.+(t-(first[j,:,None]-r)/air.speed)*SR/12.,0.,1.)
        out[j] *= .5-.5*np.cos(np.pi*w)
    out[:,:,-960:] *= .5+.5*np.cos(np.linspace(0.,np.pi,960))
    return out.astype('f'),rays


def add(dst,pulse,events,ir):
    """Apply only where a hammer can exert a force. Overlapping windows
    share the same pulse train. The duration comes from wires.play.
    """
    end = 0
    spans = []
    for t,_,_ in events:
        centre = round(t*SR)
        i = max(centre-432, end)
        end = min(len(pulse), centre+576)
        if i<end and np.any(pulse[i:end]):
            spans.append((i,end))
    if not spans:
        return
    lengths = [end-i for i,end in spans]
    width = max(lengths)
    n = fft.next_fast_len(width+ir.shape[1]-1,real=True)
    H = fft.rfft(ir,n=n)
    work = np.zeros((min(16,len(spans)),width),np.float32)
    for start in range(0,len(spans),len(work)):
        block = spans[start:start+len(work)]
        work[:] = 0.
        for row,(i,end) in enumerate(block):
            work[row,:end-i] = pulse[i:end]
        Y = fft.rfft(work[:len(block)],n=n)[:,None,:]*H[None,:,:]
        y = fft.irfft(Y,n=n)
        for row,(i,end) in enumerate(block):
            stop = min(len(dst),end+ir.shape[1]-1)
            dst[i:stop] += y[row,:,:stop-i].T


def render(pulse,ir):
    return signal.oaconvolve(pulse[None,:].astype('f'),ir,axes=-1)[:,:len(pulse)].T
