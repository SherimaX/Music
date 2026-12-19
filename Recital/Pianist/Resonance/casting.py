"""Out-of-plane modes of the installed casting and its rockers.

Height and second moment from signed intersections through the closed
casting. Shear-deformable quadrilaterals with transverse shear sampled
on the edge midpoints. The rim and pinblock fasteners are spring supports.
Small motions about the loaded pose. No geometric prestress or torsion
of the entire cabinet. Dimensions and material constants are in SI.
"""
from dataclasses import dataclass
import os

import numpy as np
from numba import njit
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import eigsh

import assembly
import belly_modes
import wires


@dataclass(frozen=True)
class Iron:
    dx: float = .030
    density: float = 7100.
    young: float = 104.e9
    nu: float = .26
    loss: float = .009
    joint_loss: float = .072
    bolt: float = 13.e6
    block: float = 28.e6
    cutoff: float = 4120.
    subcells: int = 9
    modes: int = 300


@dataclass
class Casting:
    f: np.ndarray
    shape: np.ndarray       # displacement per cell, one row per mode
    top: np.ndarray
    area: np.ndarray
    alpha: np.ndarray       # structural loss factor
    feet: np.ndarray        # fraction of elastic energy at fixings
    nut: np.ndarray
    rear: np.ndarray
    mass: float
    volume: float
    error: float
    bolts: int


@njit(cache=bool(os.environ.get('NUMBA_CACHE_DIR')))
def integrate(x,y,faces):
    result = np.zeros((len(x),len(y),5))
    for tri in faces:
        a,b,c = tri
        u,v = b-a,c-a
        det = u[0]*v[1]-u[1]*v[0]
        if abs(det)<1.e-17:
            continue
        s = 1. if det>0. else -1.
        i0 = np.searchsorted(x,min(a[0],b[0],c[0]))
        i1 = np.searchsorted(x,max(a[0],b[0],c[0]))
        j0 = np.searchsorted(y,min(a[1],b[1],c[1]))
        j1 = np.searchsorted(y,max(a[1],b[1],c[1]))
        for i in range(i0,i1):
            for j in range(j0,j1):
                p,q = x[i]-a[0],y[j]-a[1]
                g = (p*v[1]-q*v[0])/det
                h = (q*u[0]-p*u[1])/det
                if min(g,h,1.-g-h)<0.:
                    continue
                z = a[2]+u[2]*g+v[2]*h
                result[i,j,0] += s*z
                result[i,j,1] += .5*s*z*z
                result[i,j,2] += s*z*z*z/3.
                result[i,j,3] += s
                result[i,j,4] = max(result[i,j,4],z)
    return result


def sections(plan):
    v,tri = assembly.solid(assembly.parts()['CastIronPlate'])
    height = v[:,2].min()-.001
    v[:,2] -= height
    step,b = plan.dx,plan.subcells
    lo = v[:,:2].min(axis=0)-.5*step
    nx,ny = np.ceil((v[:,:2].max(axis=0)-lo)/step).astype(int)
    x = lo[0]+step*(np.arange(nx*b)+.50031)/b
    y = lo[1]+step*(np.arange(ny*b)+.50063)/b
    m = integrate(x,y,v[tri])
    m[:,:,:3] *= np.sign(m[:,:,0].sum())
    if (abs(m[:,:,3])>.5).sum()>.0003*len(x)*len(y):
        raise ValueError("Check closed casting sections")
    def collect(g):
        return g.reshape(nx,b,ny,b)
    valid = (m[:,:,0]>.00002)&(abs(m[:,:,3])<.5)
    def mean(g):
        return collect(g*valid).mean(axis=(1,3))
    h,y1,y2 = [mean(m[:,:,i]) for i in range(3)]
    a = mean(valid)
    i,j = np.nonzero((h>.0003)&(a>.019))
    t = h[i,j]
    I = y2[i,j]-y1[i,j]**2/t
    if I.min()<=0.:
        raise ArithmeticError("Invalid section")
    material = assembly._moments('CastIronPlate')[0]
    volume = t.sum()*step**2
    if abs(volume/material-1.)>.025:
        raise ArithmeticError("Casting quadrature")
    # Preserve volume despite the coarsened plate boundaries.
    fix = material/volume
    top = np.column_stack([lo[0]+(i+.5)*step,lo[1]+(j+.5)*step,
                           height+collect(m[:,:,4]).max((1,3))[i,j]])
    # Local centres are in the casting. Spatial integration is over their
    # actual visible plan area, with empty material outside the boundary.
    nodes = np.stack([i*(ny+1)+j,(i+1)*(ny+1)+j,(i+1)*(ny+1)+j+1,i*(ny+1)+j+1],axis=1)
    kept,ids = np.unique(nodes,return_inverse=True)
    xy = lo+step*np.column_stack([kept//(ny+1),kept%(ny+1)])
    return t*fix,I*fix,xy,ids.reshape(nodes.shape),top,step**2*a[i,j],volume


def element(plan):
    # Rotation coordinates have the sign of the transverse slope.
    h = plan.dx
    x = np.array([-1.,1.,1.,-1.])
    y = np.array([-1.,-1.,1.,1.])
    def shape(a,b):
        return .25*(1+a*x)*(1+b*y),.5/h*x*(1+b*y),.5/h*y*(1+a*x)
    def shear(axis):
        z = np.zeros((2,12))
        for j,d in enumerate([-1.,1.]):
            r = shape(0.,d) if axis==0 else shape(d,0.)
            z[j,0::3] = r[1+axis]
            z[j,1+axis::3] = -r[0]
        return z
    sx,sy = shear(0),shear(1)
    E,g = plan.young,plan.nu
    D = E/(1.-g*g)*np.array([[1.,g,0.],[g,1.,0.],[0.,0.,.5*(1.-g)]])
    S = E/(2.*(1+g))*5./6.
    Kb,Ks,Mt,Mr = np.zeros((4,12,12))
    for a,b in zip(x/np.sqrt(3.),y/np.sqrt(3.)):
        N,u,v = shape(a,b)
        T = np.zeros((3,12))
        T[0,1::3],T[1,2::3] = u,v
        T[2,1::3],T[2,2::3] = v,u
        shearx = np.array([1-b,1+b])@sx*.5
        sheary = np.array([1-a,1+a])@sy*.5
        Kb += T.T@D@T
        Ks += S*(np.outer(shearx,shearx)+np.outer(sheary,sheary))
        for j,m in enumerate([Mt,Mr,Mr]):
            m[j::3,j::3] += plan.density*np.outer(N,N)
    return np.array([Kb,Ks,Mt,Mr])*h*h*.25


def solve(plan=Iron()):
    h,I,xy,cells,top,area,volume = sections(plan)
    kb,ks,mt,mr = element(plan)
    idx = (3*cells[:,:,None]+np.arange(3)).reshape(-1,12)
    row = np.repeat(idx,12,axis=1).ravel()
    col = np.tile(idx,(1,12)).ravel()
    def build(A,B):
        v = h[:,None,None]*A+I[:,None,None]*B
        t = sparse.coo_matrix((v.ravel(),(row,col))).tocsr()
        t.eliminate_zeros()
        return t
    K = build(ks,kb)
    M = build(mt,mr)
    tree = cKDTree(xy)
    bolts = [v for k,v in assembly.parts().items() if k.startswith(('FlangeBolt_','RimBolt_'))]
    p = np.array([assembly.pivot(v)[:2] for v in bolts])
    on = belly_modes.distribute(tree,p,np.full(len(p),plan.dx*.49),6)
    stiffness = np.array([plan.bolt if v['part'].startswith('Rim') else plan.block for v in bolts])
    beds = sparse.kron(on.T@belly_modes.weighted(stiffness,on),sparse.diags([1.,0.,0.]),format='csr')
    K += beds
    # Shift-invert Lanczos. A deterministic non-symmetric initial vector
    # allows both symmetric and antisymmetric plate modes to appear.
    rng = np.random.default_rng(3230)
    e,R = eigsh(K,k=plan.modes,M=M,sigma=0.,which='LM',ncv=plan.modes+38,
                v0=rng.normal(size=K.shape[0]),tol=1.e-10)
    if e[0]<=0.:
        raise ArithmeticError("Unstable casting")
    f = np.sqrt(e)/(2.*np.pi)
    if f[-1]<plan.cutoff:
        raise ArithmeticError(f"Need more casting modes. Reached {f[-1]:.1f} Hz")
    keep = f<plan.cutoff
    f,R,e = f[keep],R[:,keep],e[keep]
    Z = K@R
    residual = np.linalg.norm(Z-(M@R)*e)/np.linalg.norm(Z)
    feet = (R*(beds@R)).sum(axis=0)/e
    if feet.min()<0. or feet.max()>1. or residual>1.e-6:
        raise ArithmeticError("Invalid casting eigenpairs")
    energy_loss = plan.loss+(plan.joint_loss-plan.loss)*feet
    # FE eigenvectors are already normalised to a unit generalized mass.
    def field(points):
        q = np.asarray(points)*.001-[.05875,0.]
        return belly_modes.distribute(tree,q,np.full(len(q),plan.dx*.45),5)@R[0::3]
    nut,rear = [],[]
    for group in wires.fixed()[0].values():
        for w in group:
            nut.append(w['front_bearing'][:2])
            rear.append((w['rear_duplex'] or w['hitch']['termination_tangent'])[:2])
    shape = R[0::3][cells].mean(axis=1).T
    return Casting(f,shape,top,area,energy_loss,feet,field(nut),field(rear),
                   np.sum(h)*plan.dx**2*plan.density,volume,float(residual),len(bolts))
