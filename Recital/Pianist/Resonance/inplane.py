"""Small-signal in-plane motion of the spruce and eccentric beams.

The plate has two continuous mid-plane displacement fields in addition to
its normal deflection. Ribs and bridges share the horizontal displacement of
the bonded face. Independent shear rotation acts over the beam height only.
No guessed flange width or neutral line is needed. Retain extensional and
out-of-plane beam work, shear and torsion. Neglect beam bending in its own
plane and slip across the glue line. SI units.
"""
from dataclasses import dataclass,replace
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from belly_modes import weighted,rotate
from lattice import Surface,border,foot,gram,rockers,rotation,strips


@dataclass(frozen=True)
class Sheet:
    pitch: float = .052
    edge: float = 6.8e8


def lateral(surface,xy,h,s,timber,plan):
    area = s.quad**2
    angle = np.radians(plan.grain_deg)
    q = plan.poisson*timber.across/timber.along
    c,d = np.cos(angle),np.sin(angle)
    m = sparse.csr_matrix((surface.n,)*2)
    a = [sparse.csr_matrix((2*surface.n,)*2) for _ in range(3)]
    for start in range(0,len(h),16000):
        i = slice(start,start+16000)
        H = area*h[i]
        u,x,y = surface.sample(xy[i],[(0,0),(1,0),(0,1)])
        m += gram(u,timber.density*H)
        o = sparse.csr_matrix(x.shape)
        l,r,z = rotate(c,d,sparse.hstack((x,o)),sparse.hstack((o,y)),
                       .5*sparse.hstack((y,x)))
        a[0] += gram(l+q*r,timber.along*H/(1.-q*plan.poisson))
        a[1] += gram(r,timber.across*H)
        a[2] += gram(z,4.*plan.shear*H)
    return sparse.block_diag([m,m],format='csr'),a


def assembly_matrix(mesh,xy,h,keys,timber,plan,s,x,y,mask):
    sh = Sheet(*plan.membrane)
    if not plan.rocking or sh.pitch<3.*s.quad or sh.edge<=0.:
        raise ValueError('Check membrane restraint, pitch and lateral ports')
    plane = Surface(xy,sh.pitch,np.full(len(h),s.quad**2))
    tree = cKDTree(xy)
    pieces,rotations,weights = [],[],[]
    grid,tangent,feet = [],[],[]
    masses = np.zeros(2)
    for pts,t,ds,w,b,bridge in strips(keys,timber,plan,s):
        if bridge:
            rho,E,bond = plan.maple_density,plan.maple,plan.bridge_bond
            G = E*s.maple_G
        else:
            rho,E,bond = plan.pine_density,timber.rib,plan.rib_bond
            G = E*s.pine_G
        rotations.append(rotation(ds,s.beam_pitch))
        pieces.append(foot(mesh,pts,t,w))
        grid.append(pts)
        tangent.append(t)
        feet.append(foot(plane,pts,t,w)[:2])
        r = 1. if bridge else -1.
        z = .5*r*h[tree.query(pts)[1]]
        k = np.full(len(pts),.5*r*b)
        area = w*b
        m = ds*area*rho
        masses[int(bridge)] += m.sum()
        short,long = min(w,b),max(w,b)
        J = short**3*long/3.*(1.-.63*short/long*(1.-short**4/(12.*long**4)))
        weights.append((z,k,m,m*b*b/12.,m*(b*b+w*w)/12.,
                        bond*E*area*ds,bond*E*area*b*b*ds/12.,
                        s.torsion*bond*G*J*ds,(5./6.)*bond*G*area*ds))
    z,k,m,Ir,It,EA,EI,GJ,GA = map(np.concatenate,zip(*weights))
    Y,DY = (sparse.block_diag(q,format='csr') for q in zip(*rotations))
    nrow = Y.shape[0]
    p = mesh.n+Y.shape[1]
    def pad(mat,before,after):
        return sparse.hstack((sparse.csr_matrix((nrow,before)),mat,
                              sparse.csr_matrix((nrow,after))),format='csr')
    w,g,l,H,Ht = (pad(sparse.vstack(q),0,Y.shape[1]+2*plane.n) for q in zip(*pieces))
    psi,dpsi = (pad(q,mesh.n,2*plane.n) for q in (Y,DY))
    u,du = (sparse.vstack(q,format='csr') for q in zip(*feet))
    c,d = np.concatenate(tangent).T
    def component(matrix,x,y):
        return pad(sparse.hstack((weighted(x,matrix),weighted(y,matrix))),p,0)
    a = component(u,c,d)
    b = component(u,-d,c)
    E = component(du,c,d)
    # Signed height to the centroid and to the bond, for both sides.
    ac = a-weighted(z+k,g)-weighted(k,psi)
    bc = b-weighted(z+k,l)
    elong = E-weighted(z+k,H)-weighted(k,dpsi)
    M = gram(w,m)+gram(ac,m)+gram(bc,m)+gram(g+psi,Ir)+gram(l,It)
    K = gram(elong,EA)+gram(H+dpsi,EI)+gram(Ht,GJ)+gram(psi,GA)
    # The two contact coordinates below refer to the same physical cap.
    ax = ac-weighted(k,g+psi)
    tr = bc-weighted(k,l)
    unit = [np.ones(len(v)) for v in grid]
    ports = (keys,grid,tangent,-ax,-tr,unit,unit)
    bearing = rockers(*ports)+rockers(*ports,axial=True)
    mp,parts = lateral(plane,xy,h,s,timber,plan)
    rim,_ = border(plane,x,y,mask,replace(s,edge=sh.edge,clamp=0.))
    blank = sparse.csr_matrix((p,p))
    def extend(a):
        return sparse.block_diag((blank,a),format='csr')
    return (M+extend(mp),K+extend(sparse.block_diag((rim,rim))),masses,bearing,
            [extend(a) for a in parts])
