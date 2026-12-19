"""Finite first-order reflectors seen by a spatially extended source.

Candidates come from the hall's coarse source survey. For each of those
planes launch a specular ray from each quadrature point to each virtual
microphone. Only a hit on the actual polygon, visible from the listener,
is accepted. The two-way travel time is retained to sub-sample precision.
The lid, the stage underneath and diffuse scattering are solved elsewhere.
"""
import os
import numpy as np
from numba import njit
from scipy import sparse

import piano
import tracing
from recital_hall import ALPHA,SCATTER

SR = 48000


@njit(cache=bool(os.environ.get('NUMBA_CACHE_DIR')))
def sight(tree,planes,ids,selected,sources,mics):
    out = np.zeros((len(mics),len(selected),len(sources)))
    for j in range(len(mics)):
        mic = mics[j]
        for a,k in enumerate(selected):
            normal = planes[k,:3]
            loc = planes[k,3]
            b = np.dot(mic,normal)-loc
            if b<=0.:
                continue
            image = mic-2.*b*normal
            for l in range(len(sources)):
                src = sources[l]
                h = np.dot(src,normal)-loc
                if h<=0.:
                    continue
                face,dist = tracing.trace(src,image,tree)
                if face<0 or ids[face]!=k:
                    continue
                # Test the segment from the intersection to the mic.
                delta = image-src
                full = np.sqrt(np.dot(delta,delta))
                hit = src+delta*(dist/full)
                occ,d2 = tracing.trace(hit,mic,tree)
                if occ<0 and abs(dist+d2-full)<.00015:
                    out[j,a,l] = dist+d2
    return out


def survey(modes,centre,air,atlas,tree,grid=None):
    with (np.load(piano.REC/'Geometry/HallAir.npz') as h,
          np.load(atlas) as r):
        if 'desk_m' not in r:
            raise ValueError("Need a stage microphone survey")
        tags = h['material_name']
        material = h['material_id']
        normals = h['normals'].astype(float)
        p = h['vertices_m'][h['triangles'][:,0]].astype(float)
        hits = r['bounce_face']
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    arr = np.column_stack([normals,(normals*p).sum(axis=1)])
    _,idx,group = np.unique(np.round(arr,5),axis=0,return_index=True,return_inverse=True)
    group = group.ravel().astype(np.int64)
    active = np.unique(group[hits])
    names = tags[material[idx[active]]]
    active = active[~np.isin(names,['soundboard','lid'])]
    materials = tracing.group_ids(tags)[material[idx[active]]]
    if grid is None:
        grid = np.column_stack([modes.xy,np.full(len(modes.xy),.828)])
    ears = np.asarray(centre)+np.array([[0.,-air.spacing/2.,0.],[0.,air.spacing/2.,0.]])
    dist = sight(tree,arr[idx],group,active,grid,ears)
    return dist,materials


def aperture(modes,dist,materials,air,metal=False):
    """Spatial integration, retaining time and phase for every path.
    Use the midband specular reflection coefficient. Atmospheric loss
    common to the direct path is applied by the pickup module.
    """
    if metal:
        area,shape = modes.area,modes.iron
    else:
        area,shape = np.full(len(modes.xy),modes.dx**2),modes.shape
    width = max(8,int(dist.max()*SR/air.speed)+3)
    out = np.empty((2,len(modes.f),width),'f')
    loss = air.loss(np.array([1000.]))[0]
    for j,d in enumerate(dist):
        a,i = np.nonzero(d>0)
        t = d[a,i]*SR/air.speed
        b = t.astype(int)
        r = materials[a]
        weight = np.sqrt((1.-SCATTER[r])*np.maximum(0.,1.-air.absorption*ALPHA[r,2]))
        g = area[i]*weight*np.exp(-loss*np.maximum(0.,d[a,i]-1.))/d[a,i]
        L = sparse.coo_matrix((np.r_[g*(1.+b-t),g*(t-b)].astype('f'),
                              (np.r_[b,b+1],np.r_[i,i])),shape=(width,len(area)))
        out[j] = (L.tocsr()@shape.T.astype('f',copy=False)).T
    return out
