"""Early acoustic field of the installed grand, on a finer local grid.

Crop the same triangle scene to a neighbourhood large enough that the
pressure cannot travel from either microphone, out to an artificial wall
and back to a surface cell inside the retained propagation time. Check
that bound again on the actual cells. Keep atmospheric/geometry units
and face signs of the full-room solve. No image paths are added here.
"""
import numpy as np
from hashlib import sha256
from pathlib import Path
import wavefield as wf


class Stage(wf.Space):
    def __init__(self,design,air,centre):
        self.design,self.air = design,air
        h = design.step
        self.skip = int(np.floor(.575*h*wf.SR/air.speed))
        if self.skip<1:
            raise ValueError('Early grid needs a higher temporal rate')
        self.rate = wf.SR/self.skip
        self.courant = air.speed/(h*self.rate)
        if not (.0<self.courant<1./np.sqrt(3) and
                .0<design.incidence<=1. and .0<design.blend<design.span<.04):
            raise ValueError('Invalid early wave parameters')
        path = wf.piano.REC/'Geometry/HallAir.npz'
        self.geometry = sha256(path.read_bytes()).hexdigest()
        with np.load(path) as g:
            tri = g['vertices_m'][g['triangles']].astype(float)
            normals = g['normals'].astype(float)
            groups = wf.group_ids(g['material_name'])[g['material_id']]
        xy = np.asarray(centre)+air.spacing*np.array([[0.,-.5,0.],[0.,.5,0.]])
        span = air.speed*design.span
        ext = np.array([[-.84,-.07,.515],[.84,2.79,.92]])
        mid = xy.copy()
        mid[0] = xy.min(0)
        mid[1] = xy.max(0)
        lo,hi = (mid+ext+np.array([-1.,1.])[:,None]*span)*.5
        lo,hi = np.minimum(lo,ext[0]),np.maximum(hi,ext[1])
        # A few additional cells allow for the source stencil and minor
        # group-delay error at frequencies retained for the pickup.
        origin = np.array([.4231*h,.1734*h,wf.UPPER-.5*h])
        self.origin = origin-(9+np.ceil((origin-lo)/h))*h
        self.dims = np.ceil((hi-self.origin)/h).astype(np.int64)+11
        n = self.dims.prod()
        if n>93000000:
            raise ValueError('Use a shorter early field')
        self.strides = np.array([self.dims[1]*self.dims[2],self.dims[2],1])
        a = np.minimum(.96,air.absorption*wf.ALPHA[:,3])
        root = np.sqrt(1.-a)
        wall = design.incidence*(1.-root)/(1.+root)
        closed = np.zeros((3,n),np.int8)
        beta = np.zeros((3,n),np.float32)
        wf.stamp((tri-self.origin)/h,normals,groups,self.strides,self.dims,
                 closed,beta,wall,True)
        # Bounding faces close the exterior shell, with an unused tag.
        for j in range(3):
            box = closed[j].reshape(self.dims).swapaxes(0,j)
            box[0] = 32
            box[-2] = -32
        point = self.index(xy[0])
        mask = wf.flood(point,self.strides,closed,self.dims)
        self.fluid = mask
        self.bound = wf.boundaries(self.strides,closed,beta,mask,self.courant)
        idx,other,_ = self.bound
        self.ghost = np.unique(other[~mask[other]])
        self.top,self.bottom = self.faces(closed)
        x = self.xyz(np.r_[self.top,self.bottom])
        dist = []
        for ear in xy:
            self.ear(ear)
            for edge in (.5,self.dims-1.5):
                mirror = 2.*(self.origin+edge*h)-ear
                for j in range(3):
                    a = ear.copy()
                    a[j] = mirror[j]
                    dist.append(np.min(np.linalg.norm(x-a,axis=1)))
        if min(dist)<span+6*h:
            raise ValueError('Insufficient causal padding')
        self.check = dict(dim=self.dims.tolist(),cells=int(mask.sum()),wall=len(idx),
                    ghost=len(self.ghost),top=len(self.top)*h**2,bottom=len(self.bottom)*h**2,
                    faces=[len(self.top),len(self.bottom)],rate=self.rate,
                    fastest_return_s=float(min(dist)/air.speed),local=True)


def prepare(path,design,air,centre,log=None):
    stage = Stage(design,air,centre)
    if log is not None:
        log(stage.check)
    return wf.observe(stage,centre,Path(path),log)
