"""Finitely restrained wire ends. Positions and material do not move.

Euler-Bernoulli beam with tension T. At the nut u = 0, EI u'' = K u',
with the opposite sign at the bridge. The dimensionless fraction b sets
K = b/(1-b) sqrt(EI*T); b=0 is a hinge and b=1 a built-in end.
K is a regulation hypothesis. Both boundaries are stationary in this
local problem. Bridge mobility enters later as weak damping and coupling.
Two evanescent layers recover the end rotations. Cross-terms of order
exp(-q L) are negligible on the current scale. All distances in metres.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import standard
import stretch


def fractions(keys,settings):
    if len(settings)!=3 or not np.all((np.array(settings)>=0)&(np.array(settings)<=1)):
        raise ValueError('Need three restraint fractions from 0 to 1')
    agraffe,capo,bridge = settings
    return np.array([capo if m[0]['front_kind']=='capo' else agraffe
                     for m in keys.values()]),bridge


def phase(k,q,beta,b):
    return np.arctan2(b*beta*k,(1.-b)*(k*k+q*q)+b*beta*q)


def roots(n,L,T,EI,left,right):
    beta = np.sqrt(T/EI)
    k = n*np.pi/L
    for _ in range(11):
        q = np.sqrt(k*k+beta*beta)
        a = phase(k,q,beta,left)
        b = phase(k,q,beta,right)
        k = (n*np.pi+a+b)/L
    return k,np.sqrt(k*k+beta*beta),a,b


def tension(L,mu,f,EI,left,right):
    """Restore the target fundamental with the new elastic supports."""
    k = np.pi/L
    w = (2*np.pi*f)**2*mu
    for _ in range(13):
        T = w/k**2-EI*k**2
        if np.any(T<=0):
            raise ValueError('Wire is too stiff to reach this pitch')
        beta = np.sqrt(T/EI)
        q = np.sqrt(k*k+beta*beta)
        k = (np.pi+phase(k,q,beta,left)+phase(k,q,beta,right))/L
    return w/k**2-EI*k**2


def retune(keys,settings,winding=(),trim=()):
    base = standard.fit(keys)
    correction = np.ones((8,88))
    individual = {}
    if winding:
        from winding import blank,correction as adjustment
        for k,group in keys.items():
            if group[0]['wrap_mm'] is None:
                continue
            for m in group:
                i = m['member']
                base[i] = blank(m,base[i],winding)
                individual[i] = adjustment(m,base[i],settings,winding)
            correction[:,k-21] = np.mean([individual[m['member']] for m in group],axis=0)
    ref = np.array([base[group[0]['member']] for group in keys.values()])
    L,p,mu,f,T,B = ref.T
    EI = T*B*(L/np.pi)**2
    left,right = fractions(keys,settings)
    def adjusted(delta):
        target = f*2**(delta/1200.)
        return target,tension(L,mu,target/correction[0],EI,left,right)
    def partials(delta):
        target,force = adjusted(delta)
        x = roots(np.arange(1,9)[:,None],L,force,EI,left,right)[0]
        hz = correction*x*np.sqrt((force+EI*x*x)/mu)/(2.*np.pi)
        np.testing.assert_allclose(hz[0],target,atol=1.e-6,rtol=1.e-9)
        return hz.T
    curve = stretch.octave_checks(partials)
    if trim:
        if np.shape(trim)!=(88,) or not np.isfinite(trim).all():
            raise ValueError('Tuning requires 88 finite adjustments')
        curve += np.asarray(trim)
    target,force = adjusted(curve)
    out = list(base)
    for j,group in enumerate(keys.values()):
        for m in group:
            i = m['member']
            load = force[j]
            if i in individual:
                load = float(tension(L[j],mu[j],target[j]/individual[i][0],EI[j],left[j],right))
            out[i] = (L[j],p[j],mu[j],target[j],load,T[j]*B[j]/load)
    return keys,out,curve


@dataclass
class Modes:
    omega: np.ndarray
    k: np.ndarray
    q: np.ndarray
    left: np.ndarray
    right: np.ndarray
    parity: np.ndarray
    norm: np.ndarray
    rigidity: np.ndarray
    impedance: np.ndarray
    front: np.ndarray
    L: float

    def contact(self,p,width):
        """Uniform work-conjugate pressure and displacement on the crown."""
        x = self.L*p
        k,q,a,b = self.k,self.q,self.left,self.right
        if np.any(np.minimum(x,self.L-x)<.5*width):
            raise ValueError('Contact outside active wire')
        tail = np.sinh(.5*q*width)/(.5*q*width)
        y = (np.sin(k*x-a)*np.sinc(k*width/(2*np.pi)) +
             tail*(np.sin(a)*np.exp(-q*x)+self.parity*np.sin(b)*np.exp(-q*(self.L-x))))
        return self.norm*y

    def footprint(self,head):
        # Average square mode shape on the two wool patches. Differences
        # in phase within a unison are negligible for this linearisation.
        arrays = (self.k,self.q,self.left,self.right,self.norm,self.parity)
        if np.ndim(self.L):
            k,q,a,b,c,n = (z[:,None,:] for z in arrays)
            L = self.L[:,:,None]
        else:
            k,q,a,b,c,n = (z[0] for z in arrays)
            L = self.L
        x = L*head.centre[:,:,None]
        d = L*head.width[:,None]
        def tail(x,phi):
            u = np.sin(phi)
            r = -q+1j*k
            t = np.exp(r*x-1j*phi)*np.sinh(.5*r*d)/(.5*r*d)
            return 2*u*t.imag+u**2*np.exp(-2.*q*x)*np.sinh(q*d)/(q*d)
        base = .5*(1.-np.cos(2.*(k*x-a))*np.sinc(k*d/np.pi))
        both = 2.*n*np.sin(a)*np.sin(b)*np.exp(-q*L)
        return (base+tail(x,a)+tail(L-x,b)+both)*c*c


def solve(wire,row,settings,order,unison):
    L,p,mu,f,T,B = row
    left = settings[1 if wire['front_kind']=='capo' else 0]
    right = settings[2]
    EI = T*B*(L/np.pi)**2
    target = f*2**(np.asarray(unison)[:,None]/1200.)
    force = tension(L,mu,target,EI,left,right)
    n = order[None,:]
    k,q,a,b = roots(n,L,force,EI,left,right)
    if np.min(q*L)<17.:
        raise ValueError('Need a full two-end beam solution')
    # Normalise so that each generalised mass is still mu*L/2.
    def energy(t):
        s = np.sin(t)
        return (-np.sin(2.*t)/(4.*k)+s*s/(2.*q)
                +2.*s*(k*np.cos(t)-q*s)/(k*k+q*q))
    norm = np.sqrt(.5*L/(.5*L+energy(a)+energy(b)))
    D = force+EI*k*k
    omega = k*np.sqrt(D/mu)
    # Shear reaction T u' - EI u''' at either end per modal velocity.
    def end(t):
        return norm*np.sqrt(mu*D)*(np.cos(t)+(k/q)*np.sin(t))
    return Modes(omega,k,q,a,b,(-1.)**(n+1.),norm,D,end(b),end(a),L)


@lru_cache(512)
def centre(wire_id,row,is_capo,settings,count):
    return solve(dict(front_kind='capo' if is_capo else 'agraffe'),row,
                 settings,np.arange(1,count+1,dtype=float),[0.])
