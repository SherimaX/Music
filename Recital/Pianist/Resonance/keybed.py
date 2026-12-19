"""Sound of the planks, action rails and keys of the installed piano.

Rayleigh-Ritz bending modes of a uniform orthotropic keybed. Simply
supported at the sides and back, free at the front. Include rails and
an estimated share of the moving action. SI units throughout.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss,Legendre
from scipy import linalg,signal

import assembly
from dampers import _moments
from wires import SR


@dataclass(frozen=True)
class Bed:
    density: float = 420.
    along: float = 11.2e9
    across: float = .79e9
    shear: float = .69e9
    poisson: float = .34
    joint: float = .71
    carried: float = .26
    support: float = 27.
    loss: float = .033
    contact: float = .0024


RHO = dict(Concert_Spruce=425.,Keyframe_Spruce=425.,Linden=490.,
           White_Key=1280.,Natural_Face=1060.,Concert_Sharp=1090.,
           Key_Bond=1150.,Regulating_Brass=8500.,Cushion_Red=340.,
           Bushing_Cloth=330.,Balance_Lead=11340.)


@lru_cache(1)
def keyboard():
    """Mass, first moment, inertia and three support coordinates per key."""
    a = assembly.parts()
    table = []
    for k in range(21,109):
        front = assembly.pivot(a[f'FrontFelt_{k:03d}'])
        bal = assembly.pivot(a[f'BalanceFelt_{k:03d}'])
        back = assembly.pivot(a['BackRailCloth'])
        back[0] = assembly.pivot(a[f'Capstan_{k:03d}'])[0]
        mass = first = I = 0.
        for p in a.values():
            if p['midi']!=str(k) or not p['section'].startswith('Keys/'):
                continue
            volume,cm,m2 = _moments(p['design'])
            d = (assembly.pivot(p)-bal)[1:]
            kg = volume*RHO[p['materials']]
            mass += kg
            first += kg*(d[0]+cm[0])
            I += kg*np.sum(m2+2*d*cm+d*d)
        table.append([mass,first,I,*front[:2],*bal[:2],*back[:2]])
    b = np.array(table)
    if np.any(b[:,0]<=0.) or np.any(b[:,2]*b[:,0]<b[:,1]**2):
        raise ValueError('Unphysical key inertia')
    return b[:,:3],b[:,3:].reshape(88,3,2)


@lru_cache(1)
def extent():
    parts = assembly.parts()
    planks = [assembly.solid(p)[0] for p in parts.values() if p['section']=='Case/Keybed']
    if len(planks)!=14:
        raise ValueError('Check keybed construction')
    v = np.vstack(planks)
    rails = []
    for name in ('FrontRail','SharpRail','Balance_Rail','BackRail'):
        p = parts[name]
        xyz = assembly.solid(p)[0]
        w,b,h = np.ptp(xyz,axis=0)
        volume = _moments(p['design'])[0]
        centre = (xyz.min(0)+xyz.max(0))*.5
        rails.append((centre[:2],w,volume/w,h))
    return v.min(0)[:2],np.ptp(v,axis=0),rails


def trial_space(nx,ny):
    origin,(lx,ly,h),rails = extent()
    x = np.pi*np.arange(1,nx+1)/lx
    p = [Legendre.basis(i)-Legendre.basis(i+1) for i in range(ny)]
    b = [[v.deriv(i) for v in p] for i in range(3)]
    def phi(pos,dx=0,dy=0):
        u,v = (pos-origin).T
        a = np.sin(u[:,None]*x+dx*np.pi/2)*x**dx
        c = np.column_stack([f(2.*v/ly-1.) for f in b[dy]])*(2./ly)**dy
        return np.einsum('ij,ik->ijk',a,c).reshape(len(u),nx*ny)
    def rule(n,l):
        a,w = leggauss(n)
        return l*(a+1)*.5,w*(l*.5)
    s,sw = rule(max(46,2*nx+8),lx)
    t,tw = rule(ny+7,ly)
    xy = origin+np.array(np.meshgrid(s,t,indexing='ij')).reshape(2,-1).T
    area = np.outer(sw,tw).ravel()
    return phi,xy,area


def solve(bed,nx=21,ny=12,points_extra=None):
    """Ritz eigensystem, normalised to 1 kg. Load from actual rail sections."""
    origin,(lx,ly,h),rails = extent()
    def matrix(a,weight,b=None):
        return a.T@(weight[:,None]*(a if b is None else b))
    phi,xy,area = trial_space(nx,ny)
    xx,yy,xy2 = phi(xy,2),phi(xy,0,2),phi(xy,1,1)
    drive = phi(xy)
    M = matrix(drive,area*h*bed.density)
    nu = bed.poisson
    f = area*h**3/12.
    d = f/(1.-nu*nu*bed.across/bed.along)
    cross = matrix(xx,d*nu*bed.across,yy)
    K = (matrix(xx,d*bed.across)+matrix(yy,d*bed.along)+cross+cross.T+
         matrix(xy2,4.*bed.shear*f))
    z,w = leggauss(60)
    for centre,width,A,height in rails:
        line = centre+np.column_stack([z*(width*.5),z*0.])
        volume = w*(width*.5*A)
        M += matrix(phi(line),volume*bed.density)
        K += matrix(phi(line,2),volume*bed.along*bed.joint*height**2/12.)
    mass,points = keyboard()
    M += matrix(phi(points[:,1]),mass[:,0]*bed.carried)
    ev,U = linalg.eigh(K,M,subset_by_value=(0.,(2.*np.pi*2450.)**2))
    modes = drive@U
    excitation = (phi(points.reshape(-1,2))@U).reshape(88,3,-1)
    result = np.sqrt(ev),excitation,modes,xy,area
    if points_extra is None:
        return result
    return (*result,phi(np.asarray(points_extra))@U)


def radiators(omega,shape,xy,area):
    # Volume flux over a shallow cone of directions leaving the lower face.
    xy = xy-np.average(xy,axis=0,weights=area)
    phi = np.linspace(-.28,.86,13)
    planes = .66*np.column_stack([np.cos(phi),np.sin(phi)])
    phase = (planes@xy.T)[:,:,None]*(omega/343.)
    return np.einsum('dak,ak->dk',np.exp(1j*phase),shape*area[:,None])


def kernels(bed,nx=21,ny=12):
    omega,exc,shape,xy,area = solve(bed,nx,ny)
    q = radiators(omega,shape,xy,area)
    mass,points = keyboard()
    kg,dy,rot = mass.T
    a = points[:,1,1]-points[:,0,1]
    b = points[:,2,1]-points[:,1,1]
    front,bal,back = exc.transpose(1,0,2)
    # Reactions at the balance pin and the front (or back) rail
    # from angular and linear impulse balance. Unit incoming speed.
    body = (front-bal)*(rot/a**2)[:,None]-bal*(dy/a)[:,None]
    lifted = (back-bal)*(rot/b**2)[:,None]+bal*(dy/b)[:,None]
    finger = bal*(rot/a**2+dy/a)[:,None]
    force = np.stack([finger,body,lifted])
    t = np.arange(round(.22*SR))/SR
    alpha = bed.support+bed.loss*omega*.5
    wd = np.sqrt(omega**2-alpha**2)
    # One-metre equivalent pressure for existing hall paths.
    mag = np.sqrt(np.mean(abs(q)**2,axis=0))
    phase = np.angle(q[len(q)//2])
    coef = -2.*alpha+1j*(omega**2-2.*alpha**2)/wd
    response = np.real((mag*np.exp(1j*phase)*coef)[:,None]*
                       np.exp((-alpha+1j*wd)[:,None]*t))
    response[:,0] -= response.sum(axis=1)
    response *= 1.2/(2*np.pi)
    raw = force@response
    out = []
    for r,scale in zip(raw,(.67,1.,1.38)):
        contact = np.sin(np.linspace(0,np.pi,round(bed.contact*scale*SR)))
        impulse = signal.fftconvolve(r,contact[None,:]/contact.sum(),axes=1)[:,:len(t)]
        impulse[:,-960:] *= np.linspace(1.,0.,960)
        out.append(impulse.astype('f'))
    return np.stack(out),omega/(2*np.pi)


@lru_cache(8)
def responses(bed=Bed()):
    return kernels(bed)[0]
