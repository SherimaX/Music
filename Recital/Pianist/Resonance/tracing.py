"""Generate a reusable energy path list on Recital/Geometry/HallAir.npz.

Use the project's existing nearest-triangle intersector. Specular direct and
first reflections above the piano are accounted for separately by Paths.npz.
Geometry is metres in the hall frame, distances here do not depend on speed.
"""
import math
import sys
from pathlib import Path
from hashlib import sha256

import numpy as np
from numba import njit

import piano
sys.path.insert(0,str(piano.REC/'Art/Tools'))
from room_paths import trace,build_tree,bounces,grid
del sys.path[0]

GROUPS = [
    'oak_stage apron apron_face oak_stairs forestage_floor aisle seating_footprint tier_riser',
    'door stage_shell upper_shell gallery_wood',
    'seat_velvet gallery_seats cushion',
    'seat_wood',
    'lateral_wall rear_wall ceiling',
    'reflector',
    'side_diffuser stage_fin',
    'lid front_leaf',
    'bent_rim case score_desk score_shelf fallboard keyboard',
    'soundboard',
]
SCATTER = np.array([.07,.10,.31,.21,.075,.095,.29,.04,.12,.13])


def group_ids(material):
    lookup = {s:i for i,n in enumerate(GROUPS) for s in n.split()}
    return np.array([lookup[s] for s in material],np.int32)


@njit
def travel(tree,normals,kind,scatter,sources,which,receiver,radius,max_distance,seed):
    """Ray tracing for multiply reflected power in an empty hall.
    Uniform hemispheres. A diffuse bounce samples the cosine-weighted law.
    Record material counts rather than committing to absorption or climate.
    """
    np.random.seed(seed)
    data = np.empty((max(10000,len(which)*3),7+len(scatter)))
    low = missed = used = 0
    for i in range(len(which)):
        site = which[i]
        start = sources[site].copy()
        sign = 1.-2.*(i%2)
        if sign<0:
            # Lower surface of the instrument solid lies at z=.6991 m.
            start[2] = .698
            low += 1
        az = np.random.random()*2.*math.pi
        vertical = np.random.random()
        side = math.sqrt(1.-vertical*vertical)
        direction = np.array([side*math.cos(az),side*math.sin(az),sign*vertical])
        hits = np.zeros(len(scatter))
        distance = 0.
        diff = False
        for order in range(190):
            f,d = trace(start,start+36.*direction,tree)
            if f<0:
                missed += 1
                break
            a = receiver-start
            along = a[0]*direction[0]+a[1]*direction[1]+a[2]*direction[2]
            if 0.<along<d and distance+along<max_distance:
                off2 = a[0]**2+a[1]**2+a[2]**2-along**2
                if off2<radius*radius and (order>1 or diff or sign<0):
                    if used==len(data):
                        raise OverflowError("Too many receiver arrivals")
                    row = data[used]
                    row[0] = site
                    row[1] = sign
                    row[2] = vertical
                    row[3] = distance+along
                    row[4] = -direction[1]
                    row[5] = order
                    row[6] = off2/(radius*radius)
                    row[7:] = hits
                    used += 1
            distance += d
            if distance>=max_distance:
                break
            start += direction*d
            n = normals[f]
            material = kind[f]
            hits[material] += 1
            if np.random.random()<scatter[material]:
                # Normal plus a uniform vector on the sphere, normalised.
                t = np.random.random()*2.*math.pi
                z = 2.*np.random.random()-1.
                x = math.sqrt(1.-z*z)
                direction[0] = n[0]+x*math.cos(t)
                direction[1] = n[1]+x*math.sin(t)
                direction[2] = n[2]+z
                r = math.sqrt(direction[0]**2+direction[1]**2+direction[2]**2)
                direction /= r
                diff = True
            else:
                mu = n[0]*direction[0]+n[1]*direction[1]+n[2]*direction[2]
                direction -= (2*mu)*n
            start += .000001*n
    return data[:used].copy(),missed,low


def stage_paths(sources,receiver,xyz,normals,tree,area):
    # Re-use the same specular visibility solver as the hall atlas. Store
    # the centreline, then apply a small time/level stereo baseline.
    audience = receiver[None,:]
    visible = grid(sources,audience,tree)[0][0]<0
    tables = [bounces(q,audience,xyz,normals,tree)[0] for q in sources]
    if not np.any(visible):
        raise ValueError("Microphone cannot see the instrument")
    return dict(desk_m=receiver,visible=visible,position_m=sources,area=area,
                start=np.cumsum([0]+[len(r['bounce_face']) for r in tables]),
                **{k:np.concatenate([r[k] for r in tables]) for k in
                   ('bounce_face','bounce_m','path_length_m')})


def shoot(destination,count=80000,radius=.54,range_m=322.,seed=84293,seat=piano.SEAT,desk=None):
    geom = piano.REC/'Geometry/HallAir.npz'
    with np.load(geom) as scene:
        xyz = scene['vertices_m'][scene['triangles']]
        normals = scene['normals'].astype(float)
        kind = group_ids(scene['material_name'])[scene['material_id']]
        sources = scene['patch_m'].astype(float)
        areas = scene['patch_area_m2']
        if desk is None:
            receiver = scene['receiver_m'][list(scene['receiver_id']).index(seat)]
        else:
            receiver = np.asarray(desk,dtype=float)
            seat = 'Stage pair'
    rng = np.random.default_rng(seed)
    which = rng.choice(len(areas),count,p=areas/areas.sum())
    tree = build_tree(xyz.astype(float))
    atlas = {} if desk is None else stage_paths(sources,receiver,xyz,normals,tree,areas)
    events,misses,low = travel(tree,normals,kind,SCATTER,sources,which,receiver,
                               radius,range_m,seed+57)
    if misses>count*.001 or low!=count//2 or not np.isfinite(events).all():
        raise ArithmeticError('Invalid propagation')
    with Path(destination).open('xb') as out:
        np.savez_compressed(out,events=events.astype('f'),samples=count,seed=seed,
                            radius=radius,range_m=range_m,seat=seat,misses=misses,
                            scattering=SCATTER,groups=GROUPS,**atlas,
                            air_sha256=sha256(geom.read_bytes()).hexdigest())
    return len(events),misses
