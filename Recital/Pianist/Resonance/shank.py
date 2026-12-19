"""Pin-jointed hammer after escapement, plus bending of the hornbeam stem.

The head and staple rotate at the free end. The knuckle stays near the
flange. A rigid rotation and a few free modes are enough for the *normal*
impact. This is a small-deflection calculation at the strike angle.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import linalg

import assembly


@dataclass
class Freedom:
    frequency: np.ndarray
    participation: np.ndarray  # inverse kg, evaluated at crown
    axial: np.ndarray          # same impulse to tangential motion
    static: float
    support: np.ndarray
    momentum: np.ndarray  # free rotation, followed by the bending modes


def lump(key,name,angle,station):
    """Mass moments relative to a chosen station in the striking pose."""
    part = assembly.parts()[name]
    centre = assembly.pivot(assembly.parts()['Hammer_%03d'%key])[1:]
    x = assembly.pivot(part)[1:]-centre
    volume,g,r = assembly._moments(part['design'])
    cy,cz = g+x
    arm = cy*np.cos(angle)-cz*np.sin(angle)
    J = np.sum(r+2*x*g+x*x)
    return volume*np.array([[1.,arm-station],[arm-station,J-2.*station*arm+station**2]])


@lru_cache(128)
def flexure(key,density,wood,E,elements=12):
    import wires
    hammer = wires.fixed()[0][key][0]['hammer']
    alpha = hammer['strike_radians']
    L = .001*(hammer['crown_reference'][1]-hammer['pivot'][1])
    height = .001*(hammer['crown_reference'][2]-hammer['pivot'][2])
    part = 'Hammer_%03d'%key
    shank = lump(key,part,alpha,0.)
    A = shank[0,0]/L
    I = A*A/(4.*np.pi)
    l = L/elements
    C = E*I/l**3
    ke = C*np.array([[12,6*l,-12,6*l],[6*l,4*l*l,-6*l,2*l*l],
                     [-12,-6*l,12,-6*l],[6*l,2*l*l,-6*l,4*l*l]])
    me = A*l*wood/420.*np.array([[156.,22*l,54,-13*l],[22*l,4*l*l,13*l,-3*l*l],
                               [54.,13*l,156.,-22*l],[-13*l,-3*l*l,-22*l,4*l*l]])
    M = np.zeros((2*elements+2,2*elements+2))
    K = np.zeros_like(M)
    for i in range(elements):
        u = slice(2*i,2*i+4)
        M[u,u] += me
        K[u,u] += ke
    # The integral of the actual head gives its rotational inertia and
    # the coupling of centre-of-mass translation to tilt at the bore.
    for name,rho in ((part+'_003',wood),(part+'_004',density),
                     (part+'_005',460.),('Staple_%03d'%key,8500.)):
        M[-2:,-2:] += rho*lump(key,name,alpha,L)
    for name,rho in (('KnuckleCore_%03d'%key,920.),('KnuckleFelt_%03d'%key,320.),
                     ('KnuckleSkin_%03d'%key,680.)):
        M[:2,:2] += rho*lump(key,name,alpha,0.)
    # The jack supports the roller during acceleration. Removing it gives
    # the true zero-frequency rotation around the flange at escapement.
    held = linalg.eigvalsh(K[2:,2:],M[2:,2:],subset_by_index=[0,2])
    d,R = linalg.eigh(K[1:,1:],M[1:,1:])
    if abs(d[0])>.01 or d[1]<=0.:
        raise ArithmeticError("Expected one free rotation")
    mass = assembly.inertia(key,density,wood)[2]
    if abs(mass*R[-2,0]**2-1.)>.035:
        raise ArithmeticError("Unexpected rigid inertia")
    # Vertical momentum per unit impulse on the crown for each mode.
    # The missing generalized coordinate is the restrained translation
    # at the flange. Keep its mass row in the total momentum.
    momentum = M[::2,1:].sum(axis=0)@R*R[-2]
    return Freedom(np.sqrt(d[1:])/(2.*np.pi),R[-2,1:]**2,
                   -height*R[-1,1:]*R[-2,1:],1./R[-2,0]**2,
                   np.sqrt(held)/(2.*np.pi),momentum)


def advance(key,density,wood,settings,dt):
    """Exact constant-force advance. z = v+(alpha+i*wd)x. Return a
    displacement state already divided by wd, so its imaginary part is x.
    """
    if not settings:
        return np.empty((2,0),np.complex128),0.
    E,loss,limit = settings
    if not (E>0. and 0.<loss<1. and 0.<limit<.49/dt and density>0.):
        raise ValueError("Need a physical shank and head")
    modes = flexure(key,density,wood,E)
    n = np.searchsorted(modes.frequency,limit)
    w = 2.*np.pi*modes.frequency[:n]
    wd = w*np.sqrt(1.-loss**2/4.)
    pole = -.5*loss*w+1j*wd
    step = np.exp(pole*dt)
    b = np.expm1(pole*dt)/pole*modes.participation[:n]/wd
    return np.stack([step,b]),float(b.imag.sum())
