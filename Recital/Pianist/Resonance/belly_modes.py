"""Low and middle soundboard modes from the installed spruce and beams.

Quadratic bending energy of an orthotropic Kirchhoff plate, plus Euler
beams on the rib and bridge axes. Displacements outside the rim are zero.
Solve in a mass-normalised basis. A separate high band covers wavelengths
that cannot be resolved by this grid. No sampled transfer functions.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse,linalg
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

import assembly


@dataclass(frozen=True)
class Construction:
    dx: float = .032
    shear: float = .70e9
    poisson: float = .37
    # Principal grain axis from the long edges of the centre staves.
    grain_deg: float = 114.5
    pine_density: float = 390.
    maple_density: float = 670.
    maple: float = 11.e9
    rib_bond: float = .94
    bridge_bond: float = .66
    edge: float = .55
    cutoff: float = 1850.
    # Loss factors along, across, in torsion and in ribs/bridges.
    # Empty uses the scalar damping model of the first studies.
    loss_factors: tuple = ()
    radiation_faces: float = 1.65
    # Optional bridge load. See afterlength.attach for the five parameters.
    returns: tuple = ()
    # Empty for the original grid. See lattice.Lattice for the smooth basis.
    lattice: tuple = ()
    # Include horizontal work at the height of each maple cap.
    rocking: bool = False
    # Empty for the local neutral axis. See inplane.Sheet for global motion.
    membrane: tuple = ()
    # Resolve the tension increment along the speaking string.
    pull: bool = False
    # Diagonal acceleration reaction of the air on the baffled board.
    air_loading: bool = False


@dataclass
class Modes:
    f: np.ndarray
    sites: np.ndarray       # mode shapes interpolated at bridge stations
    mass: float             # common modal mass in kg
    shape: np.ndarray       # surface shape vectors, count x sites
    xy: np.ndarray
    dx: float
    masses: np.ndarray
    mismatch: float


def derivatives(x,y,inside):
    nx,ny = len(x),len(y)
    dx = x[1]-x[0]
    def D(n,order):
        if order==1:
            a = np.array([1.,-8.,0.,8.,-1.])/(12*dx)
        else:
            a = np.array([-1.,16.,-30.,16.,-1.])/(12*dx*dx)
        return sparse.diags(a,[-2,-1,0,1,2],shape=(n,n),format='csr')
    mask = inside.ravel()
    kx = sparse.kron(D(nx,2),sparse.eye(ny),format='csr')[:,mask]
    ky = sparse.kron(sparse.eye(nx),D(ny,2),format='csr')[:,mask]
    kxy = sparse.kron(D(nx,1),D(ny,1),format='csr')[:,mask]
    return kx,ky,kxy


def rotate(c,s,kx,ky,kxy):
    along = c*c*kx+s*s*ky+2.*c*s*kxy
    across = s*s*kx+c*c*ky-2.*c*s*kxy
    twist = (c*c-s*s)*kxy+c*s*(ky-kx)
    return along,across,twist


def weighted(v,matrix):
    return matrix.multiply(v[:,None]).tocsr()


def distribute(tree,locations,sigma,r):
    """Conservative force interpolation from a finite footprint."""
    d,i = tree.query(locations,k=r)
    w = np.exp(-.5*((d/sigma[:,None])**2))
    w /= w.sum(axis=1,keepdims=True)
    if not np.isfinite(w).all() or d[:,0].max()>.13:
        raise ValueError('Load fell outside panel')
    return sparse.csr_matrix((w.ravel(),i.ravel(),np.arange(len(i)+1)*r),
                             shape=(len(i),tree.n))


def beams(tree,keys,plan,timber,h,curves):
    pts,dirn,ds,width,depth,density,modulus,losses = [],[],[],[],[],[],[],[]
    def line(x,t,d,w,b,rho,E,join):
        pts.extend(x)
        dirn.extend(t)
        ds.extend(d)
        for arr,val in [(width,w),(depth,b),(density,rho),(modulus,E),(losses,join)]:
            arr.extend([val]*len(d))
    for p,v,length,w,b in assembly.belly()[3]:
        n = int(np.ceil(length/plan.dx*2.))
        x = (np.arange(n)+.5)/n-.5
        line(p+x[:,None]*length*v,np.broadcast_to(v,(n,2)),np.full(n,length/n),
             w,b,plan.pine_density,timber.rib,plan.rib_bond)
    boundary = len(pts)
    for beam in assembly.bridges(keys):
        line(*beam,plan.maple_density,plan.maple,plan.bridge_bond)
    x = np.array(pts)
    w,b,rho,E,joint,ds = map(np.asarray,(width,depth,density,modulus,losses,ds))
    width_rms = np.sqrt(w*w/12+(.39*plan.dx)**2)
    wmap = distribute(tree,x,width_rms,12)
    mass = ds*w*b*rho
    c,s = np.asarray(dirn).T
    dxx,dyy,dxy = [wmap@a for a in curves]
    bend = weighted(c*c,dxx)+weighted(s*s,dyy)+weighted(2*c*s,dxy)
    # Parallel-axis part from the portion of the plate axially engaged
    # with each beam. Use one local rib bay as the effective flange.
    t = wmap@h
    theta = np.arctan2(s,c)-np.radians(plan.grain_deg)
    ex = (np.cos(theta)**4/timber.along+np.sin(theta)**4/timber.across+
          ((1./plan.shear)-2.*plan.poisson/timber.along)*(np.sin(theta)*np.cos(theta))**2)
    flange = (t*.115)/ex
    beam = E*w*b
    separation = (.5*(t+b))**2
    stiffness = joint*(beam*b*b/12.+separation*beam*flange/(flange+beam))
    k = bend.T@weighted(stiffness*ds,bend)
    return k,wmap.T@mass,np.array([mass[:boundary].sum(),mass[boundary:].sum()])


def solve(keys,timber,plan=Construction()):
    if plan.lattice:
        import lattice
        return lattice.solve(keys,timber,plan,lattice.Lattice(*plan.lattice))
    x,y,h = assembly.grid(plan.dx)
    inside = h>0.
    xy = np.column_stack([z[inside] for z in np.meshgrid(x,y,indexing='ij')])
    tree = cKDTree(xy)
    step = plan.dx
    curv = derivatives(x,y,inside)
    alpha = np.radians(plan.grain_deg)
    u,v,twist = rotate(np.cos(alpha),np.sin(alpha),*curv)
    # Penalty on the slopes at the rim via ghost nodes with w=0.
    extension = maximum_filter(h,size=5)
    I = np.where(inside,h**3,plan.edge*extension**3).ravel()*(step*step/12.)
    nu = plan.poisson
    corr = 1.-nu*nu*timber.across/timber.along
    K = ((u.T@weighted(I*timber.along/corr,u))+
         (v.T@weighted(I*timber.across/corr,v))+
         (4.*twist.T@weighted(I*plan.shear,twist)))
    cross = u.T@weighted(I*nu*timber.across/corr,v)
    K += cross+cross.T
    m = h[inside]*step*step*timber.density
    kb,mb,aux = beams(tree,keys,plan,timber,h[inside],
                      [z[inside.ravel()] for z in curv])
    diagnostic = np.r_[m.sum(),aux]
    m += mb
    K += kb
    s = sparse.diags(m**(-.5))
    A = (s@K@s).toarray(order='F')
    # A dense eigensolve is faster for a small test plate than extracting
    # hundreds of vectors with an iterative method. Save only useful modes.
    ev,V = linalg.eigh(A,overwrite_a=True,check_finite=False,driver='evd')
    if ev[0]<=0:
        raise ValueError('Panel stiffness was not positive')
    n = np.searchsorted(ev,(2*np.pi*plan.cutoff)**2)
    mass = m.sum()/4.
    U = V[:,:n]*np.sqrt(mass/m[:,None])
    Y = K@U
    mismatch = np.linalg.norm(Y-m[:,None]*U*ev[:n])/np.linalg.norm(Y)
    if mismatch>1.e-7:
        raise ArithmeticError('Mode residual')
    points = []
    for group in keys.values():
        p = np.mean([w['front_and_rear_bridge'][0][:2] for w in group],axis=0)
        points.append(p*.001-[.05875,0.])
    # Pressure from a pin pair is spread over the cap.
    load = distribute(tree,np.array(points),np.full(88,np.hypot(.006,.34*step)),8)
    return Modes(np.sqrt(ev[:n])/(2*np.pi),load@U,mass,U.T.copy(),xy,step,
                 diagnostic,mismatch)


def partitions(modes,timber,plan):
    """Nonnegative fractions of the four parts of elastic strain energy."""
    if plan.lattice:
        if not hasattr(modes,'strain') or modes.strain.shape!=(4,len(modes.f)):
            raise ValueError('A smooth panel needs its stored energy partition')
        return modes.strain
    x,y,h = assembly.grid(plan.dx)
    if modes.dx!=plan.dx or len(modes.xy)!=np.count_nonzero(h):
        raise ValueError('The grid and soundboard modes disagree')
    angle = np.radians(plan.grain_deg)
    u,v,t = rotate(np.cos(angle),np.sin(angle),*derivatives(x,y,h>0.))
    I = np.where(h>0.,h**3,plan.edge*maximum_filter(h,size=5)**3).ravel()*(plan.dx**2/12.)
    # Complete the square to allocate Poisson coupling without a signed loss.
    q = plan.poisson*timber.across/timber.along
    def part(a,modulus):
        z = a@modes.shape.T
        np.square(z,out=z)
        return (I@z)*modulus/(modes.mass*(2*np.pi*modes.f)**2)
    l = part(u+q*v,timber.along/(1.-plan.poisson*q))
    r = part(v,timber.across)
    g = part(t,4.*plan.shear)
    beam = 1.-l-r-g
    if beam.min() < -1.e-6:
        raise ValueError('Inconsistent material or construction for this eigensystem')
    return np.stack([l,r,g,np.maximum(0.,beam)])


def decay(modes,power,timber,plan):
    """Amplitude decay rates in 1/s. Radiated power divided by twice energy."""
    if plan is None or not plan.loss_factors:
        return timber.support+np.pi*timber.loss*modes.f
    eta = np.asarray(plan.loss_factors)
    if eta.shape!=(4,) or not np.all(eta>0.) or plan.radiation_faces<0.:
        raise ValueError('Invalid structural loss parameters')
    if plan.returns:
        # Coupled eigenvectors contain kinetic and elastic energy outside
        # the panel. Allocate both material and attachment losses there.
        structure = modes.fractions@np.r_[eta,plan.returns[3:]]
        structure += getattr(modes,'metal_loss',0.)
        mount = timber.support*modes.participation
    else:
        structure = eta@partitions(modes,timber,plan)
        mount = timber.support
    # Reference air. The angular average of |Q|² is for one hemisphere.
    k = 2*np.pi*modes.f/343.
    radiation = 1.2*343.*k*k*power*plan.radiation_faces/(4.*np.pi*modes.mass)
    radiation /= 1.+(timber.dipole/modes.f)**4
    return mount+np.pi*modes.f*structure+radiation


def flux(modes,unit,chunk=8):
    """Rayleigh surface integral of each normal mode at its resonance.
    Positive phase advances for patches closer to a far-field receiver.
    """
    dirs = np.asarray(unit)[:,:2]
    xy = modes.xy-modes.xy.mean(axis=0)
    distance = (xy@dirs.T).T.astype('f')
    phase = (2*np.pi*modes.f/343).astype('f')
    u = modes.shape.astype('f')
    out = []
    for i in range(0,len(u),chunk):
        w = phase[i:i+chunk,None,None]*distance[None,:,:]
        a = u[i:i+chunk,None,:]
        out.append(np.sum(a*np.cos(w),axis=2)+1j*np.sum(a*np.sin(w),axis=2))
    # Finite area represented by each displacement degree of freedom.
    x,y = phase[:,None]*modes.dx*dirs.T[:,None,:]/(2*np.pi)
    return np.vstack(out)*modes.dx**2*np.sinc(x)*np.sinc(y)


def sky(n):
    j = np.arange(n)+.5
    phi = j*np.pi*(3-np.sqrt(5))
    z = j/n
    r = np.sqrt(1-z*z)
    return np.column_stack([r*np.cos(phi),r*np.sin(phi),z])
