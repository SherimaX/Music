"""Two bare ends and a copper helical winding on the installed bass core.

Ritz correction to the uniform restrained string. No spatial mesh is needed
in the middle. Integrate only the difference on the short bare segments.
Estimate each bridge force by virtual work against a linear displacement,
avoiding a third spatial derivative at the discontinuity. Generalised
mass remains mu*L/2. SI units, peak amplitudes.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import linalg

import standard
import terminations


def section(w,settings):
    # The outer layer is close wound. A remaining radial gap on the two
    # lowest courses is interpreted as an underwinding of the same metal.
    fill,stiffening = settings
    if not 0<fill<=1.04 or stiffening<0:
        raise ValueError('Invalid winding')
    core = w['steel_mm']*.001
    outer = w['outside_mm']*.001
    pitch = w['wrap_mm']['pitch']*.001
    rho = standard.COPPER_RHO
    solid = np.pi*.25*core**2*standard.STEEL_RHO
    mu = solid
    for d,base in ((pitch,outer-2*pitch),(.5*(outer-core)-pitch,core)):
        if d>1.e-9:
            length = np.hypot(1.,np.pi*(base+d)/d)
            mu += fill*rho*(np.pi*.25*d*d)*length
    EI = standard.STEEL_E*np.pi*core**4/64.
    # One published example D/d=4 gave a 72% increase. Interpolation
    # by the annulus's second moment is a hypothesis for other gauges.
    return mu,solid,EI*(1.+stiffening*((outer/core)**4-1.)/255.),EI


def blank(w,row,settings):
    L,p,_,f,T,B = row
    mu,_,EI,_ = section(w,settings)
    bend = EI*(np.pi/L)**2
    force = mu*(2.*f*L)**2-bend
    return L,p,mu,f,force,bend/force


def lengths(w):
    return tuple(.001*w['wrap_mm'][e] for e in ('start','end'))


@lru_cache(12)
def quadrature(n):
    return np.polynomial.legendre.leggauss(n)


def shape(z,x):
    """Rows at requested positions, columns for the uniform reference modes."""
    k,q,a,b = z.k,z.q,z.left,z.right
    phase = np.sin(k*x[:,None]-a)
    near = (np.sin(a)*np.exp(-q*x[:,None])+
            z.parity*np.sin(b)*np.exp(-q*(z.L-x[:,None])))
    return z.norm*(phase+near),z.norm*(-k*k*phase+q*q*near)


@dataclass
class Projection:
    basis: terminations.Modes
    transform: np.ndarray
    omega: np.ndarray
    impedance: np.ndarray
    front: np.ndarray
    stiffness: np.ndarray
    shift: float

    def contact(self,p,width):
        return self.basis.contact(p,width)[0]@self.transform

    def pads(self,centre,width):
        u,w = quadrature(32)
        points = (centre[:,None]+u*.5*width[:,None])*self.basis.L
        f = shape(self.basis,points.ravel())[0]@self.transform
        return np.einsum('d,bdk->bk',.5*w,f.reshape(2,len(w),-1)**2)


@lru_cache(90)
def projection(row,restraint,lengths,material,number=224,dimension=336):
    L,p,mu,f,T,B = row
    _,solid,EI,core = material
    l,r = lengths
    # The reference is the *wound* string throughout. All bass wires
    # in this construction terminate at an agraffe.
    n = np.arange(1,dimension+1,dtype=float)
    z = terminations.solve(dict(front_kind='agraffe'),row,restraint,n,[0.])
    x,weight = quadrature(46)
    points = np.r_[.5*l*(x+1.),L-.5*r*(x+1.)]
    w = np.r_[.5*l*weight,.5*r*weight]
    v,d = shape(z,points)
    m = mu*L*.5
    mass = np.eye(dimension)+(solid-mu)/m*(v.T*w)@v
    stiffness = np.diag(z.omega[0]**2)+(core-EI)/m*(d.T*w)@d
    ev,U = linalg.eigh(stiffness,mass,subset_by_index=(0,number-1),
                        check_finite=False,driver='gvx')
    if ev[0]<=0:
        raise ArithmeticError('Nonpositive wound-string mode')
    # Eigenvector sign is arbitrary. Use the sign of the principal entry
    # to maintain a common convention for the two end reactions.
    U *= np.where(np.diag(U)<0.,-1.,1.)
    a,b = z.left[0],z.right[0]
    odd = z.parity[0]
    term = EI*(z.k[0]**2+z.q[0]**2)*z.norm[0]*(odd*np.sin(b)-np.sin(a))/L
    def at(x,load,moment):
        lump = (load*z.omega[0]-moment)/(z.omega[0]**2)
        lump += (solid-mu)*((x*w)@v)
        return ((lump@U)*ev+moment@U)/np.sqrt(ev)
    bridge = at(points/L,z.impedance[0]*odd,term)*odd[:number]
    front = at(1.-points/L,z.front[0],-term)
    # Order the phase of each member by its bridge force. Frequency
    # ordering is consistent even in the region of strong dispersion.
    backwards = bridge<0.
    U[:,backwards] *= -1.
    front[backwards] *= -1.
    omega = np.sqrt(ev)
    D = (U**2).T@z.rigidity[0]/np.sum(U**2,axis=0)
    # The cheaper low-mode tuning solve precedes this full solve. Cancel
    # its small residual detuning by a final linearised tension adjustment.
    shift = (2.*np.pi*f/omega[0])**2-1.
    if abs(shift)>.0004 and dimension>=256:
        raise ArithmeticError('Insufficient accuracy in bass tuning')
    omega *= np.sqrt(1.+shift*D[0]/D)
    return Projection(z,U,omega,abs(bridge),front,D,shift)


def get(w,row,restraint,winding):
    # The action position enters only when the moving head meets the
    # wire. A new strike point leaves every free eigenfunction unchanged.
    L,_,mu,f,T,B = row
    return projection((L,0.,mu,f,T,B),tuple(restraint),lengths(w),section(w,winding))


def correction(w,row,restraint,winding):
    # Approximate before the octave checks. At this stage evaluate only
    # the first eight. The lower 88 trial functions resolve long waves.
    L,p,mu,f,T,B = row
    T1 = terminations.tension(L,mu,f,T*B*(L/np.pi)**2,restraint[0],restraint[2])
    provisional = (L,0.,mu,f,float(T1),float(B*T/T1))
    trial = projection(provisional,tuple(restraint),lengths(w),section(w,winding),8,88)
    return (trial.omega/trial.basis.omega[0,:8]/
            np.sqrt(1.+trial.shift*trial.stiffness[0]/trial.stiffness))
