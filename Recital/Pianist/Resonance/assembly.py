"""Integrate projected sections from the installed piano solids in metres.

The hall model contains a simplified obstacle above the stage. Instrument
mass always comes from the LOD0 parts, with their own origins and axes.
"""
from functools import lru_cache
import csv
import struct

import numpy as np
from numba import njit

from dampers import REC,_moments


@lru_cache(1)
def parts():
    with (REC/'Validation/Assembly/Parts.csv').open(encoding='utf-8-sig') as source:
        return {p['part']:p for p in csv.DictReader(source)}


def pivot(p):
    return .001*np.array([float(p['pivot_'+k+'_mm']) for k in 'xyz'])


def solid(p):
    from acoustic_solids import read_component
    raw = read_component(p['design'] + '.lod')
    magic,n,m = struct.unpack_from('<3I',raw)
    if magic!=0xd274 or m%3:
        raise ValueError(p['part'])
    xyz = np.frombuffer(raw,'<f4',n*3,12).reshape(-1,3).astype(float)[:,[1,0,2]]*.01
    tri = np.frombuffer(raw,'<i4',m,12+12*n).reshape(-1,3)
    return xyz+pivot(p),tri


def inertia(key,density=650.,wood=780.):
    """Moving hammer mass, rotational inertia and transverse inertia at
    the nominal crown. Ignore screws and fixed hammer flange."""
    p = parts()
    stem = 'Hammer_%03d'%key
    axis = pivot(p[stem])[1:]
    motion = {stem:wood,stem+'_003':wood,stem+'_004':density,stem+'_005':460.,
              'Staple_%03d'%key:8500.,'KnuckleCore_%03d'%key:920.,
              'KnuckleFelt_%03d'%key:320.,'KnuckleSkin_%03d'%key:680.}
    mass = inertia = 0.
    for name,rho in motion.items():
        part = p[name]
        vol,first,second = _moments(part['design'])
        r = pivot(part)[1:]-axis
        mass += vol*rho
        inertia += vol*rho*np.sum(second+2*r*first+r*r)
    return mass,inertia,inertia/.130**2


@njit
def raster(x,y,triangles):
    """Vertical thickness from intersections with pairs of triangles."""
    dx,dy = x[1]-x[0],y[1]-y[0]
    top = np.full((len(x),len(y)),-10.)
    base = np.full((len(x),len(y)),10.)
    for s in triangles:
        xmin = max(0,int((np.min(s[:,0])-x[0])/dx))
        xmax = min(len(x),int((np.max(s[:,0])-x[0])/dx)+1)
        ymin = max(0,int((np.min(s[:,1])-y[0])/dy))
        ymax = min(len(y),int((np.max(s[:,1])-y[0])/dy)+1)
        a,b,c = s
        e,g = b-a,c-a
        area = e[0]*g[1]-e[1]*g[0]
        if abs(area)<1.e-16:
            continue
        for i in range(xmin,xmax):
            u = x[i]-a[0]
            for j in range(ymin,ymax):
                v = y[j]-a[1]
                h = (u*g[1]-v*g[0])/area
                k = (v*e[0]-u*e[1])/area
                if min(h,k,1-h-k)>=-1.e-9:
                    z = a[2]+h*e[2]+k*g[2]
                    top[i,j] = max(top[i,j],z)
                    base[i,j] = min(base[i,j],z)
    return np.maximum(0.,top-base)


@lru_cache(1)
def belly():
    region,ribs,bridges = [],[],{}
    area = vol = 0.
    for p in parts().values():
        section = p['section']
        if section=='Belly/Soundboard':
            v,f = solid(p)
            a = v[f]
            region.append(a)
            area += .25*np.sum(abs(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])[:,2]))
            vol += _moments(p['design'])[0]
        elif p['materials']=='Sugar_Pine':
            v,f = solid(p)
            a = v[f]
            cross = .25*np.sum(abs(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])[:,2]))
            size = _moments(p['design'])[0]
            # Estimate rib centreline and section in its principal plane.
            rotated = v[:,:2]-v[:,:2].mean(0)
            axis = np.linalg.eigh(rotated.T@rotated)[1][:,-1]
            if axis[0]<0.:
                axis *= -1.
            length = np.ptp(v[:,:2]@axis)
            u = np.array([-axis[1],axis[0]])
            centre = np.array([.5*(np.min(v[:,:2]@d)+np.max(v[:,:2]@d)) for d in [axis,u]])@np.stack([axis,u])
            ribs.append((centre,axis,length,cross/length,size/cross))
        elif section in ('Belly/Bridges','Belly/Bridge laminations'):
            length = _moments(p['design'])[0]
            a = bridges.setdefault(p['assembly'],np.zeros(2))
            a[0] += length
            a[1] = max(a[1],float(p['height_mm'])*.001)
    assert len(region)==17 and len(ribs)==15 and len(bridges)==4
    return np.concatenate(region),area,vol,ribs,bridges


def grid(size):
    from scipy.ndimage import binary_fill_holes,maximum_filter
    panel,area,vol,_,_ = belly()
    x,y,_ = np.ptp(panel,axis=(0,1))
    grid = []
    for j,length in enumerate([x,y]):
        n = int(np.ceil(length/size))+6
        mid = np.min(panel[:,:,j])+.5*length
        grid.append((np.arange(n)-(n-1)*.5)*size+mid)
    x,y = grid
    h = raster(x,y,panel)
    inside = binary_fill_holes(h>.004)
    h = np.where(inside,np.where(h>.004,h,maximum_filter(h,3)),0.)
    h *= vol/(h.sum()*size**2)
    if abs(inside.sum()*size**2/area-1)>.045 or h.max()>.010:
        raise ValueError('Board raster failed the area or thickness check')
    return x,y,h


def bridges(keys):
    """Smooth line along all bridge pins, with mass from each bridge."""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d
    (_,_,_,_,info) = belly()
    for name,(volume,web) in info.items():
        places = []
        for wires in keys.values():
            for w in wires:
                if w['body_names']['bridge']==name:
                    q = np.mean(np.array(w['front_and_rear_bridge'])[:,:2],0)*.001
                    places.append(q-np.array([.05875,0.]))
        p = np.asarray(places)
        p[1:-1] = gaussian_filter1d(p,1.8,axis=0)[1:-1]
        t = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        line = CubicSpline(t,p,axis=0,bc_type='natural')
        s = np.linspace(.0,t[-1],max(40,round(t[-1]/.006)))
        centres = line(.5*(s[1:]+s[:-1]))
        diff = np.diff(line(s),axis=0)
        ds = np.linalg.norm(diff,axis=1)
        # Include the maple cap above the lamination stack.
        height = web+.0115
        yield centres,diff/ds[:,None],ds,volume/(ds.sum()*height),height
