"""A smooth Ritz approximation of the installed soundboard and its beams.

Displacement uses tensor-product cubic B-splines with continuous curvature.
The physical sections, bearing positions, quadrature and rim stay fixed when
the number of unknowns changes. Each rib and bridge has independent shear
rotation, consistent inertia, bending and torsion. SI units throughout.
"""
from dataclasses import dataclass
import numpy as np
from scipy import linalg,sparse,ndimage
from scipy.spatial import cKDTree

import assembly
from belly_modes import Modes,rotate,weighted


@dataclass(frozen=True)
class Lattice:
    # Only pitch and beam_pitch change the size of the eigenproblem.
    pitch: float = .028
    beam_pitch: float = .028
    quad: float = .004
    panel_block: int = 4
    # Line springs, N/m^2 and N/rad. Effective 24 mm glued joint.
    edge: float = 6.8e8
    clamp: float = 32640.
    # G/E for longitudinal shear, engineering estimates. USDA Forest
    # Products Laboratory, Wood Handbook 2010, Table 5-1, LR and LT.
    pine_G: float = .1185
    maple_G: float = .087
    flange: float = .115
    pins: float = .006
    torsion: float = 1.


def basis(t,pitch):
    """Four local polynomials and their spatial derivatives."""
    u = t-np.floor(t)
    a = 1.-u
    b = np.stack((a**3,4.-6.*u*u+3.*u**3,4.-6.*a*a+3.*a**3,u**3),axis=1)/6.
    g = np.stack((-.5*a*a,-2.*u+1.5*u*u,2.*a-1.5*a*a,.5*u*u),axis=1)/pitch
    h = np.stack((a,-2.+3.*u,-2.+3.*a,u),axis=1)/(pitch*pitch)
    return b,g,h


class Surface:
    def __init__(self,xy,pitch,weight):
        self.step = pitch
        low = np.floor(xy.min(0)/pitch).astype(int)-6
        self.size = np.ceil(xy.max(0)/pitch).astype(int)-low+7
        self.origin = low*pitch
        self.columns = np.arange(self.size.prod())
        self.n = len(self.columns)
        # Omit splines wholly outside the board and numerical slivers.
        # Near the edge, springs support both slope and displacement.
        measure = self.sample(xy,[(0,0)])[0]
        area = np.asarray(measure.power(2).T@weight).ravel()
        useful = area>.00018*pitch*pitch
        self.columns = np.where(useful,np.cumsum(useful)-1,-1)
        self.n = int(useful.sum())

    def sample(self,xy,terms):
        t = (xy-self.origin)/self.step
        cell = np.floor(t).astype(np.int64)
        if (cell<1).any() or (cell+2>=self.size).any():
            raise ValueError('Point outside the Ritz basis')
        k = cell[:,:,None]+np.arange(-1,3)
        idx = self.columns[k[:,0,:,None]*self.size[1]+k[:,1,None,:]].reshape(-1,16)
        keep = idx>=0
        offsets = np.r_[0,np.cumsum(keep.sum(1))].astype(np.int32)
        cols = idx[keep].astype(np.int32)
        a,b = [basis(s,self.step) for s in t.T]
        def pair(i,j):
            z = (a[i][:,:,None]*b[j][:,None,:]).reshape(-1,16)
            return sparse.csr_matrix((z[keep],cols,offsets),shape=(len(xy),self.n))
        return [pair(i,j) for i,j in terms]


def gram(x,w):
    return (x.T@weighted(w,x)).tocsr()


def border(mesh,x,y,mask,settings):
    """March the fixed silhouette. Correct stair-step line length with
    the components of the normal from a smoothed indicator function.
    """
    norm = -np.stack(np.gradient(ndimage.gaussian_filter(mask.astype(float),2.4)))
    norm /= np.maximum(np.linalg.norm(norm,axis=0),1.e-11)
    a = sparse.csr_matrix((mesh.n,mesh.n))
    length = 0.
    for axis in (0,1):
        for sign in (-1,1):
            i,j = np.nonzero(mask&~np.roll(mask,-sign,axis=axis))
            ds = abs(norm[axis,i,j])*settings.quad
            pts = np.column_stack((x[i],y[j]))
            pts[:,axis] += .5*settings.quad*sign
            u,g,h = mesh.sample(pts,[(0,0),(1,0),(0,1)])
            tilt = weighted(norm[0,i,j],g)+weighted(norm[1,i,j],h)
            a += gram(u,ds*settings.edge)+gram(tilt,ds*settings.clamp)
            length += ds.sum()
    return a,float(length)


def slab(mesh,xy,h,settings,timber,plan):
    area = settings.quad**2
    angle = np.radians(plan.grain_deg)
    q = plan.poisson*timber.across/timber.along
    c,s = np.cos(angle),np.sin(angle)
    m = sparse.csr_matrix((mesh.n,mesh.n))
    a = [m.copy() for _ in range(3)]
    for start in range(0,len(h),24000):
        i = slice(start,start+24000)
        w,g,f,xx,yy,t = mesh.sample(xy[i],[(0,0),(1,0),(0,1),(2,0),(0,2),(1,1)])
        l,r,z = rotate(c,s,xx,yy,t)
        I = area*h[i]**3/12.
        mass = timber.density*area*h[i]
        # Rotary inertia of the cross-section about the middle surface.
        m += gram(w,mass)+gram(g,timber.density*I)+gram(f,timber.density*I)
        a[0] += gram(l+q*r,timber.along*I/(1.-q*plan.poisson))
        a[1] += gram(r,timber.across*I)
        a[2] += gram(z,4.*plan.shear*I)
    return m,a


def rotation(ds,resolution):
    """Cubic relative rotation of a Timoshenko beam, free ends."""
    L = ds.sum()
    cells = max(3,round(L/resolution))
    dx = L/cells
    u = (np.cumsum(ds)-ds*.5)/dx
    i = (u.astype(int)[:,None]+np.arange(4)).ravel()
    rows = np.arange(len(ds)+1)*4
    def B(a):
        return sparse.csr_matrix((a.ravel(),i,rows),shape=(len(ds),cells+3))
    return tuple(map(B,basis(u,dx)[:2]))


def strips(keys,timber,plan,s):
    for p,t,L,w,b in assembly.belly()[3]:
        n = int(np.ceil(L/s.quad))
        pts = p+((np.arange(n)+.5)/n-.5)[:,None]*L*t
        yield (pts,np.broadcast_to(t,(n,2)),np.full(n,L/n),w,b,False)
    for q in assembly.bridges(keys):
        yield (*q,True)


def foot(mesh,p,t,w):
    # Three-point quadrature along the width of the glued foot. Both
    # displacements and derivatives use the same physical support.
    c,d = t.T
    n = np.column_stack([-d,c])
    terms = [(0,0),(1,0),(0,1),(2,0),(0,2),(1,1)]
    q = [sparse.csr_matrix((len(t),mesh.n)) for _ in terms]
    for f,k in [(-np.sqrt(.6),5./18.),(0.,8./18.),(np.sqrt(.6),5./18.)]:
        mat = mesh.sample(p+.5*w*f*n,terms)
        for l,x in enumerate(mat):
            q[l] += k*x
    x,a,b,xx,yy,xy = q
    grad = weighted(c,a)+weighted(d,b)
    across = weighted(-d,a)+weighted(c,b)
    along = weighted(c*c,xx)+weighted(d*d,yy)+weighted(2*c*d,xy)
    mixed = weighted(c*d,yy-xx)+weighted(c*c-d*d,xy)
    return [x,grad,across,along,mixed]


def rockers(keys,grid,tangent,along,across,u,v,axial=False):
    """Horizontal displacement for unit instrument coordinates, by virtual work.

    Resolve each pin reaction in the local tangent and transverse directions
    of its bridge. A tilt dw/dx moves the top of a section by -z dw/dx.
    Use the neutral axes and independent shear rotation of beams(). Points
    beyond the last integration centre use the end section. The underpassing
    bass and long bridges are distinct, including where their shadows cross.
    """
    table = list(assembly.belly()[-1])
    first = len(grid)-len(table)
    starts = np.cumsum([0]+[len(w) for w in grid])
    rows = {name:(cKDTree(grid[first+j]),starts[first+j]) for j,name in enumerate(table)}
    h = np.concatenate(u)
    z = np.concatenate(v)
    t = np.concatenate(tangent)
    normal = np.column_stack((-t[:,1],t[:,0]))
    count = np.zeros(88)
    ids,site,ra,rb = [],[],[[],[]],[[],[]]
    for k,wires in keys.items():
        for w in wires:
            tree,offset = rows[w['body_names']['bridge']]
            p,q = np.array(w['front_and_rear_bridge'])*.001
            a = np.asarray(w['front_bearing'])*.001
            tail = w['rear_duplex'] if w['rear_duplex'] is not None else w['hitch']['termination_tangent']
            b = np.asarray(tail)*.001
            ids.append(k-21)
            count[k-21] += 1.
            for j,(x,lane) in enumerate(((p,p-a),(q,b-q))):
                y = x[:2]-[.05875,0.]
                nn = tree.query(y,2)[1]+offset
                delta = grid[table.index(w['body_names']['bridge'])+first][nn-offset]
                diff = delta[1]-delta[0]
                ratio = np.clip((y-delta[0])@diff/(diff@diff),0.,1.)
                side = np.array([lane[1],-lane[0]])/np.linalg.norm(lane[:2])
                if axial:
                    side = (-1. if j else 1.)*lane[:2]/np.linalg.norm(lane[:2])
                site.append(nn)
                weights = np.array([1.-ratio,ratio])
                ra[j].append(-weights*h[nn]*(t[nn]@side))
                rb[j].append(-weights*z[nn]*(normal[nn]@side))
    site = np.array(site).reshape((-1,2,2))
    result = []
    for j in range(2):
        def matrix(r):
            if axial:
                loc = (np.repeat(np.arange(len(ids)),2),site[:,j,:].ravel())
                return sparse.coo_matrix((np.asarray(r[j]).ravel(),loc),shape=(len(ids),len(t))).tocsr()
            vals = (np.asarray(r[j])/count[ids,None]).ravel()
            loc = (np.repeat(ids,2),site[:,j,:].ravel())
            return sparse.coo_matrix((vals,loc),shape=(88,len(t))).tocsr()
        result.append(matrix(ra)@along+matrix(rb)@across)
    return result


def beams(mesh,xy,h,keys,timber,plan,s):
    tree = cKDTree(xy)
    surfaces,weights = [],[]
    R,U = [],[]
    grid,tangent,along,transverse = [],[],[],[]
    masses = np.zeros(2)
    for p,t,ds,w,b,bridge in strips(keys,timber,plan,s):
        if bridge:
            rho,E,bond = plan.maple_density,plan.maple,plan.bridge_bond
            G = E*s.maple_G
        else:
            rho,E,bond = plan.pine_density,timber.rib,plan.rib_bond
            G = E*s.pine_G
        Y,D = rotation(ds,s.beam_pitch)
        R.append(Y)
        U.append(D)
        surfaces.append(foot(mesh,p,t,w))
        # A local composite neutral axis. This neglects global membrane
        # modes and longitudinal slip along the underside of the board.
        height = h[tree.query(p)[1]]
        theta = np.arctan2(t[:,1],t[:,0])-np.radians(plan.grain_deg)
        sn,cs = np.sin(theta),np.cos(theta)
        ex = cs**4/timber.along+sn**4/timber.across
        ex += ((1./plan.shear)-2.*plan.poisson/timber.along)*(sn*cs)**2
        flange = height*s.flange/ex
        offset = (.5*(height+b))**2
        area = w*b
        q = flange/(flange+E*area)
        if plan.rocking:
            grid.append(p)
            tangent.append(t)
            along.append(.5*b+.5*q*(height+b))
            transverse.append(b+.5*height)
        m = ds*area*rho
        masses[int(bridge)] += m.sum()
        r2 = b*b/12.+q*q*offset
        I = area*(b*b/12.+q*offset)
        short,long = min(w,b),max(w,b)
        J = short**3*long/3.*(1.-.63*short/long*(1.-short**4/(12.*long**4)))
        weights.append((m,m*r2,m*(b*b/12.+offset),bond*E*I*ds,
                        s.torsion*bond*G*J*ds,(5./6.)*bond*G*area*ds))
    y = sparse.block_diag(R,format='csr')
    dy = sparse.block_diag(U,format='csr')
    def expand(block):
        a = sparse.vstack(block,format='csr')
        return sparse.hstack((a,sparse.csr_matrix(y.shape)),format='csr')
    w,g,l,H,Ht = map(expand,zip(*surfaces))
    empty = sparse.csr_matrix((y.shape[0],mesh.n))
    rot = sparse.hstack((empty,y),format='csr')
    tilt = sparse.hstack((empty,dy),format='csr')
    mu,roll,pitch,EI,GJ,GA = map(np.concatenate,zip(*weights))
    # theta = dw/ds + psi. Relative rotation psi enables transverse shear.
    # The bending energy vanishes for a rigid translation or tilt, even
    # along a curved bridge. Transverse rotation follows the bonded plate.
    m = gram(w,mu)+gram(g+rot,roll)+gram(l,pitch)
    a = gram(H+tilt,EI)+gram(Ht,GJ)+gram(rot,GA)
    side = rockers(keys,grid,tangent,g+rot,l,along,transverse) if plan.rocking else None
    return m,a,masses,side


def pins(mesh,keys,settings):
    pts,group = [],[]
    for k,wires in keys.items():
        for v in wires:
            p = np.asarray(v['front_and_rear_bridge'][0])[:2]*.001-[.05875,0.]
            pts.append(p)
            group.append(k-21)
    pts = np.array(pts)
    count = np.bincount(group)
    a = sparse.csr_matrix((len(pts),mesh.n))
    # A smooth pressure footprint of fixed variance on the cap.
    for f,i in zip([-1.,0.,1.],[1./6.,2./3.,1./6.]):
        for g,j in zip([-1.,0.,1.],[1./6.,2./3.,1./6.]):
            p = pts+settings.pins*np.sqrt(3.)*np.array([f,g])
            a += (i*j)*mesh.sample(p,[(0,0)])[0]
    m = sparse.coo_matrix((1./count[group],(group,np.arange(len(pts)))),shape=(88,len(pts)))
    return m.tocsr()@a


def radiators(mesh,xy,index,settings):
    # Keep subcell area and centroid at the curved boundary. The modal
    # displacement stored for a partially covered cell includes its fill.
    b = settings.panel_block
    _,labels = np.unique(np.transpose(index)//b,axis=0,return_inverse=True)
    count = np.bincount(labels)
    pos = np.stack([np.bincount(labels,weights=q)/count for q in xy.T],axis=1)
    C = sparse.coo_matrix((np.full(len(xy),1./(b*b)),(labels,np.arange(len(xy)))),
                          shape=(len(count),len(xy)))
    return pos,C.tocsr()@mesh.sample(xy,[(0,0)])[0]


def solve(keys,timber,plan,settings,log=None):
    """Return the same force/velocity ports as the finite-difference model."""
    s = settings
    if min(s.quad,s.pitch,s.beam_pitch,s.clamp,s.edge,s.pine_G,s.maple_G)<=0.:
        raise ValueError('Invalid soundboard settings')
    if s.panel_block<1 or s.quad>s.pitch/3 or s.quad>s.beam_pitch/3:
        raise ValueError('Refine the integration rule')
    x,y,thickness = assembly.grid(s.quad)
    inside = thickness>0.
    index = np.nonzero(inside)
    xy = np.column_stack((x[index[0]],y[index[1]]))
    h = thickness[index]
    area = np.full(len(h),s.quad**2)
    mesh = Surface(xy,s.pitch,area)
    mp,parts = slab(mesh,xy,h,s,timber,plan)
    rim,length = border(mesh,x,y,inside,s)
    extra = None
    if plan.membrane:
        import inplane
        mb,kb,aux,bearing,extra = inplane.assembly_matrix(mesh,xy,h,keys,timber,plan,s,x,y,inside)
    else:
        mb,kb,aux,bearing = beams(mesh,xy,h,keys,timber,plan,s)
    ma = np.r_[np.sum(area*h)*timber.density,aux]
    mass = ma.sum()/4.
    blank = sparse.csr_matrix((mb.shape[0]-mesh.n,)*2)
    def big(z):
        return sparse.block_diag((z,blank),format='csr')
    M = mb+big(mp)
    if extra is not None:
        parts = [big(k)+z for k,z in zip(parts,extra)]
        K = kb+sum(parts)+big(rim)
    else:
        K = kb+big(sum(parts)+rim)
    # Scale translation and rotation separately. Remove round-off asymmetry.
    scaling = sparse.diags(1./np.sqrt(M.diagonal()))
    A = (scaling@K@scaling).toarray(order='F')
    B = (scaling@M@scaling).toarray(order='F')
    if log is not None:
        log('plate',mesh.n,'auxiliary',len(A)-mesh.n,'line',length,
            'integration points',len(xy),'mass',ma)
    limit = (2.*np.pi*plan.cutoff)**2
    e,V = linalg.eigh(A,B,driver='gvx',subset_by_value=[-np.inf,limit],
                       check_finite=False,overwrite_a=True,overwrite_b=True)
    del A,B
    if not len(e) or e[0]<=0.:
        raise ArithmeticError('Non-positive bending frequency')
    U = scaling@V*np.sqrt(mass)
    load = K@U
    residual = np.linalg.norm(load-(M@U)*e)/np.linalg.norm(load)
    norm = np.max(abs((U.T@(M@U))/mass-np.eye(len(e))))
    if residual>1.e-6 or norm>1.e-6:
        raise ArithmeticError(('Unresolved bending mode',residual,norm))
    def energy(k):
        v = U[:k.shape[0]]
        return np.sum(v*(k@v),axis=0)/(mass*e)
    strain = np.stack(list(map(energy,parts))+[energy(kb)+energy(rim)])
    error = abs(strain.sum(0)-1.).max()
    if error>5.e-6 or strain.min() < -1.e-6:
        raise ArithmeticError(('Ritz strain partition',error))
    pos,w = radiators(mesh,xy,index,s)
    contacts = pins(mesh,keys,s)
    physical = U[:mesh.n]
    modes = Modes(np.sqrt(e)/(2.*np.pi),contacts@physical,mass,(w@physical).T.copy(),pos,
                  s.quad*s.panel_block,ma,float(residual))
    modes.strain = np.maximum(0.,strain)
    if bearing is not None:
        modes.side,modes.tail_side = (part@U for part in bearing[:2])
        if len(bearing)>2:
            modes.along,modes.tail_along = (part@U for part in bearing[2:])
    if log is not None:
        log('modes',len(e),modes.f[:10].round(2),'errors',residual,norm,error)
    return modes
