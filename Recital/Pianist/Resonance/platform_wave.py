"""Acoustic return from the underside of the plate via the stage.

Use the solid piano case in the room only as a far-field obstacle. For
paths leaving the bottom, open that box and trace against the instrument's
bracing. The underside has opposite polarity. No delay is chosen by ear.
"""
from functools import lru_cache
import os
import numpy as np
from numba import njit

import assembly
import piano
import tracing


@lru_cache(1)
def scene():
    with np.load(piano.REC/'Geometry/HallAir.npz') as h:
        xyz = h['vertices_m'][h['triangles']]
        name = h['material_name'][h['material_id']]
        floor = xyz[name=='oak_stage']
        # Drop the solid surrogate bottom, replace the cutaway part by the
        # case rim, keybed, cross-members, joins and bell of this instrument.
        fixed = xyz[name!='case']
    a = [fixed]
    for p in assembly.parts().values():
        if p['section'] in ('Belly/Bracing','Belly/Joinery','Belly/Treble bell',
                            'Case/Keybed','Case/Rim'):
            v,f = assembly.solid(p)
            if v[:,2].min()<.828:
                a.append(v[f])
    if np.max(abs(floor[:,:,2]))>1.e-6:
        raise ValueError('Expected a horizontal stage')
    return tracing.build_tree(np.vstack(a).astype(float)),floor.astype(float)


@njit(cache=bool(os.environ.get('NUMBA_CACHE_DIR')))
def reflected(sources,mics,tree,floor):
    paths = np.full((len(mics),len(sources)),-1.)
    for j,mic in enumerate(mics):
        for i,s in enumerate(sources):
            t = s[2]/(s[2]+mic[2])
            q = s+t*(mic-s)
            q[2] = 0.
            for tri in floor:
                a = tri[1]-tri[0]
                b = tri[2]-tri[0]
                y = q-tri[0]
                det = a[0]*b[1]-a[1]*b[0]
                if abs(det)<1.e-15:
                    continue
                u = (y[0]*b[1]-y[1]*b[0])/det
                v = (y[1]*a[0]-y[0]*a[1])/det
                if min(u,v,1.-u-v)<-1.e-9:
                    continue
                f,d1 = tracing.trace(s,q,tree)
                if f<0:
                    g,d2 = tracing.trace(q,mic,tree)
                    if g<0:
                        paths[j,i] = d1+d2
                break
    return paths


def paths(modes,centre,spacing):
    x,y,h = assembly.grid(modes.dx)
    top = assembly.belly()[0][:,:,2].max()
    z = h[h>0.]
    i,j = np.nonzero(h)
    if len(i)!=len(modes.xy) or not np.allclose(modes.xy,np.column_stack((x[i],y[j]))):
        # A partially filled surface cell radiates at its area centroid.
        # Query the installed thickness at that point on the finer grid.
        from scipy.spatial import cKDTree
        x,y,h = assembly.grid(min(.004,modes.dx))
        i,j = np.nonzero(h)
        d,at = cKDTree(np.column_stack((x[i],y[j]))).query(modes.xy)
        if d.max()>modes.dx:
            raise ValueError("Underside point outside the installed board")
        z = h[i[at],j[at]]
    sources = np.column_stack([modes.xy,top-z-1.e-5])
    mics = np.asarray(centre)+np.array([[0,-spacing/2.,0],[0,spacing/2.,0]])
    return reflected(sources,mics,*scene())
