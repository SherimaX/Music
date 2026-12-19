"""Project installed wool crowns along each wire. Millimetres in C4 frame."""
import json
from functools import lru_cache
from pathlib import Path
import struct
import numpy as np
from scipy.spatial import ConvexHull

REC = Path(__file__).resolve().parents[2]


@lru_cache(1)
def action():
    a = json.loads((REC/'Work/Assembly/scene.json').read_text('utf8'))
    return {p['name']:p for p in a['assembly']['components'] if p['section']=='Action/Hammers'}


@lru_cache(88)
def vertices(key):
    p = action()[f'Hammer_{key:03d}_004']
    shank = action()[p['owner']]
    from acoustic_solids import read_component
    b = read_component(p['design'] + '.lod')
    magic,n,_ = struct.unpack_from('<3I',b)
    assert magic==0xd274 and p['label']=='Hammer felt'
    xyz = np.frombuffer(b,'<f4',n*3,12).reshape(-1,3)[:,[1,0,2]]
    a = np.deg2rad(shank['angle_deg'])
    c,s = np.cos(a),np.sin(a)
    pivot = np.array(shank['pos'])
    up = (xyz+p['pos']-pivot)@np.array([[1,0,0],[0,c,s],[0,-s,c]])+pivot
    v = up*10 + [58.75,0.,-740.]
    return v[v[:,2]>v[:,2].max()-9]


def edge_curve(m, shift):
    """Distance to an infinite cylinder as felt travels past nominal impact.
    Local tangent-plane translation and fixed lateral wire axis during impact.
    Derivative of compression w.r.t. approach gives a projected reaction.
    """
    v = vertices(m['midi'])
    tangent = np.asarray(m['hammer']['tangent'])
    side = np.cross(tangent,[0.,0.,1.])
    side /= np.linalg.norm(side)
    normal = np.cross(side,tangent)
    basis = np.array([side,normal]).T
    origin = m['hammer']['point']
    xy = (v+[shift,0.,0.]-origin)@basis
    hull = ConvexHull(xy)
    a = xy[hull.vertices]
    h = np.roll(a,-1,axis=0)-a
    # Positive relative motion puts the string axis inside the wool.
    q = -np.arange(241)[:,None]*.025*basis[2]
    rel = q[:,None,:]-a
    alpha = np.clip((rel*h).sum(2)/(h*h).sum(1),0,1)
    dist = np.sqrt(((rel-alpha[:,:,None]*h)**2).sum(2).min(1))
    eq = hull.equations
    inside = np.max(q@eq[:,:2].T+eq[:,2],axis=1)<=0
    depth = .5*m['outside_mm']-np.where(inside,-dist,dist)
    return np.maximum(0.,depth)*.001


@lru_cache(1)
def members():
    return json.loads((REC/'Art/Instrument/Stringing_I/Members.json').read_text('utf8'))


@lru_cache(352)
def curves(key,shift):
    return np.stack([edge_curve(m,shift) for m in members() if m['midi']==key])
