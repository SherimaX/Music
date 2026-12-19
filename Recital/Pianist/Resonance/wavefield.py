"""Low-frequency room field by reciprocity, including both sides of the grand.

A pressure impulse injected at an ear is observed on the two faces of the
instrument. With the same source and receiver weights the discrete Green
matrix is symmetric. One solve per ear serves all notes and partials.

Cell-centred finite volumes on a uniform grid. A scene triangle crossing
a link closes that link in BOTH directions, including thin objects. The
wall admittance is real in this band. Projected areas of the axis-aligned
faces reduce the staircasing bias in absorption. Model units are SI.
"""
import os
from dataclasses import dataclass,asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from recital_hall import ALPHA,group_ids
import piano


CACHE = bool(os.environ.get('NUMBA_CACHE_DIR'))
SR = 48000
UPPER,LOWER = .8275,.6991


@dataclass(frozen=True)
class Wave:
    step: float = .0642
    span: float = .175
    # The ray model supplies the later reverberant field.
    blend: float = .063
    start: float = 390.
    end: float = 585.
    # Plane-wave impedance corresponding to a diffuse-field absorption.
    incidence: float = .66
    # Ratio of underside to upper face velocity. Positive values refer
    # to the same direction in space, opposite outward normal velocities.
    lower: float = 1.
    casting: float = 1.
    # Optional finer first arrivals. Step, span, time blend, start and end Hz.
    near: tuple = ()

    def __post_init__(self):
        object.__setattr__(self,'near',tuple(self.near))


@njit(cache=CACHE)
def stamp(triangles,normals,material,strides,size,closed,beta,wall,crop=False):
    # Intersect triangle projections against grid lines. The coordinate
    # axes are permuted cyclically to treat all three directions alike.
    for t in range(len(triangles)):
        T = triangles[t]
        for p in range(3):
            u = (p+1)%3
            v = (p+2)%3
            a,b = T[1,u]-T[0,u],T[1,v]-T[0,v]
            d,e = T[2,u]-T[0,u],T[2,v]-T[0,v]
            det = a*e-d*b
            if abs(det)<1.e-13:
                continue
            ma = material[t]
            c = np.sign(normals[t,p])*(1+ma)
            adm = wall[ma]*abs(normals[t,p])
            xlo,xhi = int(np.ceil(T[:,u].min())),int(np.floor(T[:,u].max()))+1
            ylo,yhi = int(np.ceil(T[:,v].min())),int(np.floor(T[:,v].max()))+1
            if crop:
                xlo,xhi = max(1,xlo),min(size[u]-1,xhi)
                ylo,yhi = max(1,ylo),min(size[v]-1,yhi)
            for i in range(xlo,xhi):
                x = i-T[0,u]
                for j in range(ylo,yhi):
                    y = j-T[0,v]
                    s,r = (x*e-y*d)/det,(a*y-b*x)/det
                    if s< -1.e-9 or r< -1.e-9 or s+r>1.+1.e-9:
                        continue
                    k = int(T[0,p]+s*(T[1,p]-T[0,p])+r*(T[2,p]-T[0,p]))
                    if not (1<=k<size[p]-2 and 1<=i<size[u]-1 and 1<=j<size[v]-1):
                        if crop:
                            continue
                        raise ValueError('Geometry outside padding')
                    n = k*strides[p]+i*strides[u]+j*strides[v]
                    if abs(normals[t,p])>1.e-10 and (not closed[p,n] or adm>beta[p,n]):
                        closed[p,n] = c
                        beta[p,n] = adm


@njit(cache=CACHE)
def flood(start,strides,closed,size):
    count = closed.shape[1]
    fluid = np.zeros(count,np.bool_)
    idx = np.empty(count,np.int32)
    fluid[start] = True
    idx[0] = start
    i,end = 0,1
    while i<end:
        n = idx[i]
        i += 1
        for p in range(3):
            step = strides[p]
            j = (n//step)%size[p]
            if j<=0 or j>=size[p]-1:
                raise ValueError('Scene has a leak at this resolution')
            for sign in (1,-1):
                z = n+sign*step
                if not fluid[z] and not closed[p,min(n,z)]:
                    fluid[z] = True
                    idx[end] = z
                    end += 1
    return fluid


@njit(cache=CACHE)
def boundaries(strides,closed,beta,fluid,courant):
    count = 0
    for n in range(len(fluid)):
        if not fluid[n]:
            continue
        for p in range(3):
            if closed[p,n] or closed[p,n-strides[p]]:
                count += 1
                break
    centre = np.empty(count,np.int32)
    lost = np.empty((count,6),np.int32)
    loss = np.empty(count,np.float32)
    m = 0
    for n in range(len(fluid)):
        if not fluid[n]:
            continue
        d = 0.
        hit = False
        for p in range(3):
            step = strides[p]
            for sign in (1,-1):
                j = n+sign*step
                b = min(n,j)
                if closed[p,b]:
                    d += beta[p,b]
                    hit = True
        if not hit:
            continue
        centre[m] = n
        loss[m] = .5*courant*d
        for p in range(3):
            step = strides[p]
            # Blocked links are replaced by the centre value, so the wall
            # has zero normal pressure gradient in the rigid limit.
            lost[m,2*p] = n+step if closed[p,n] else n
            lost[m,2*p+1] = n-step if closed[p,n-step] else n
        m += 1
    return centre,lost,loss


@njit(cache=CACHE,fastmath=True)
def propagate(size,strides,centre,lost,loss,ghost,src,weights,taps,r2,density,drive,out):
    """Output discrete transfer from volume acceleration to p/rho.

    A unit source adds c² dt² / cell volume to the discrete wave equation.
    The centred wall derivative adds D (p[n+1]-p[n-1]) at a cut cell.
    """
    ny,nz = strides[0],strides[1]
    N = size[0]*ny
    q = np.zeros(N,np.float32)
    prev = np.zeros(N,np.float32)
    a,b = np.float32(2.-6.*r2),np.float32(r2)
    edge = np.zeros(len(centre),np.float32)
    for t in range(len(out)):
        for m in range(len(centre)):
            j = centre[m]
            edge[m] = prev[j]*loss[m]
        # Outside cells begin at zero. Overwrite the outgoing pressure
        # on the exterior side of a cut link too, to keep the ghost air
        # exactly silent. A separate pass below clears those neighbours.
        for i in range(ny,N-ny):
            prev[i] = (a*q[i]-prev[i]+b*(q[i-ny]+q[i+ny]+q[i-nz]+q[i+nz]+q[i-1]+q[i+1]))
        for m in range(len(centre)):
            j = centre[m]
            u = np.float32(0.)
            for k in range(6):
                u += q[j]-q[lost[m,k]]
            prev[j] = (prev[j]+edge[m]+b*u)/(np.float32(1.)+loss[m])
        for i in range(len(ghost)):
            prev[ghost[i]] = 0.
        if t<len(drive):
            for i in range(len(src)):
                prev[src[i]] += density*weights[i]*drive[t]
        for j in range(len(taps)):
            out[t,j] = q[taps[j]]
        q,prev = prev,q

class Space:
    """An installed empty hall at one spatial resolution."""
    def __init__(self,design,air):
        self.design,self.air = design,air
        h = design.step
        self.skip = int(np.floor(.575*h*SR/air.speed))
        self.rate = SR/self.skip
        self.courant = air.speed/(h*self.rate)
        if not (0<self.courant<1/np.sqrt(3)):
            raise ValueError('Unstable time step')
        if not (0.<design.incidence<=1. and 0<design.blend<design.span):
            raise ValueError('Invalid boundary or transition parameter')
        geom = piano.REC/'Geometry/HallAir.npz'
        self.geometry = sha256(geom.read_bytes()).hexdigest()
        with np.load(geom) as g:
            tri = g['vertices_m'][g['triangles']].astype(float)
            normals = g['normals'].astype(float)
            groups = group_ids(g['material_name'])[g['material_id']]
            self.volume = float(g['free_volume_m3'])
        # Keep the board halfway between adjacent pressure nodes. The small
        # offsets in x and y avoid placing lines right on object seams.
        origin = np.array([.4231*h,.1734*h,UPPER-.5*h])
        origin -= (3+np.ceil((origin-tri.min((0,1)))/h))*h
        self.origin = origin
        self.dims = np.ceil((tri.max((0,1))-origin)/h).astype(np.int64)+4
        n = self.dims.prod()
        self.strides = np.array([self.dims[1]*self.dims[2],self.dims[2],1])
        a = np.minimum(.96,air.absorption*ALPHA[:,1])
        root = np.sqrt(1.-a)
        wall = design.incidence*(1.-root)/(1.+root)
        closed = np.zeros((3,n),np.int8)
        beta = np.zeros((3,n),np.float32)
        stamp((tri-origin)/h,normals,groups,self.strides,self.dims,closed,beta,wall)
        point = self.index(np.array([2.,1.11,1.53]))
        mask = flood(point,self.strides,closed,self.dims)
        self.air_volume = mask.sum()*h**3
        if abs(self.air_volume-self.volume)>.05*self.volume:
            raise ValueError('Unphysical connected air volume')
        self.fluid = mask
        self.bound = boundaries(self.strides,closed,beta,mask,self.courant)
        idx,other,d = self.bound
        self.ghost = np.unique(other[~mask[other]])
        self.top,self.bottom = self.faces(closed)
        self.check = dict(dim=self.dims.tolist(),cells=int(mask.sum()),wall=len(idx),
                          ghost=len(self.ghost),volume=float(self.air_volume),exact=self.volume,
                          top=len(self.top)*h**2,bottom=len(self.bottom)*h**2,
                          faces=[len(self.top),len(self.bottom)],rate=self.rate)

    def faces(self,closed):
        # Require air on the outer side. Include the underside of the
        # keyboard apron where it occludes the case from below.
        u = np.flatnonzero((closed[2]==10)&np.roll(self.fluid,-1))+1
        v = np.flatnonzero(((closed[2]==-9)|(closed[2]==-1))&self.fluid)
        x = self.xyz(v)
        keep = ((x[:,2]>.59-self.design.step)&(x[:,2]<LOWER)&(abs(x[:,0])<.82)
                &(x[:,1]>-.06)&(x[:,1]<2.77))
        if min(len(u),np.sum(keep))<30:
            raise ValueError('Unresolved instrument')
        return u.astype(np.int32),v[keep].astype(np.int32)

    def xyz(self,ids):
        return self.origin+(np.asarray(ids)[...,None]//self.strides%self.dims)*self.design.step

    def index(self,positions):
        p = np.rint((np.asarray(positions)-self.origin)/self.design.step).astype(np.int64)
        if (p<0).any() or (p>=self.dims).any():
            raise ValueError('Point outside the hall')
        return p@self.strides

    def ear(self,xyz):
        pos = (np.asarray(xyz)-self.origin)/self.design.step
        lo = np.floor(pos)
        p = lo+np.indices((2,2,2)).reshape(3,8).T
        if (p<1).any() or (p>=self.dims-1).any():
            raise ValueError('Source outside the room')
        src = p.astype(np.int64)@self.strides
        if not np.all(self.fluid[src]) or np.isin(src,self.bound[0]).any():
            raise ValueError('Choose a microphone clear of the nearest wall')
        weights = (1.-np.abs(p-pos)).prod(1)
        return src,weights

    def solve(self,point,taps,duration=None):
        # The same boundary equation and finite impulse as propagate.
        # The reciprocal taps let us discard unreachable regions.
        import pressure_tiles
        return pressure_tiles.solve(self,point,taps,duration)


def test_free(step=.086):
    # Numeric Green pressure against 1/(4 pi r) before any returned wave.
    # Use the same update and source normalisation as in the actual hall.
    nx = 86
    size = np.full(3,nx,dtype=np.int64)
    stride = np.array([nx*nx,nx,1])
    src = np.array([nx//2*stride.sum()])
    taps = np.array([src[0]+16,src[0]+12*nx*nx+9*nx+4])
    empty = np.zeros(0,np.int32)
    r = .55
    signal = np.array([1,4,6,4,1],np.float32)/16.
    x = np.empty((120,2),np.float32)
    propagate(size,stride,empty,empty.reshape(0,6),empty.astype('f'),empty,src,
              np.array([1.]),taps,r*r,r*r/step,signal,x)
    d = np.array([16.,np.sqrt(241.)])*step
    w = (2*np.pi*np.arange(5,18,4)/256.)[:,None]
    z = (np.exp(-1j*w*np.arange(len(x)))@x)/(np.exp(-1j*w*np.arange(len(signal)))@signal)[:,None]
    return z*4.*np.pi*d*np.exp(1j*w*d/(r*step))

def observe(space,centre,destination,progress=None):
    """Save reciprocal pressure on available upper and lower air cells.

    This is an acoustic calculation, independent of hammer, strings, score
    and wood. Keep only the two surface pressure histories and coordinates.
    """
    file = Path(destination)
    if file.exists():
        raise FileExistsError(file)
    positions = np.asarray(centre)+np.array([[0.,s*space.air.spacing*.5,0.] for s in (-1,1)])
    for x in positions:
        space.ear(x)
    taps = np.r_[space.top,space.bottom]
    out = []
    for j,x in enumerate(positions):
        start = perf_counter()
        y,pulse = space.solve(x,taps)
        out.append(y)
        if progress is not None:
            progress(j,perf_counter()-start)
    with file.open('xb') as stream:
        np.savez(stream,design=json.dumps(asdict(space.design)),air=json.dumps(asdict(space.air)),
                 report=json.dumps(space.check),positions=positions,
                 top=space.xyz(space.top),bottom=space.xyz(space.bottom),
                 geometry=space.geometry,rate=space.rate,pulse=pulse,pressure=np.array(out))
    return file
