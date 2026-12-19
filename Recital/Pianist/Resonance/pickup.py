"""Directional direct and lid radiation from the installed panel.

Compute the Rayleigh pressure integral from the moving area, including the
actual distances and occlusions to the two microphones. The grid covers the
low and middle register. Keep the unresolved diffuse model above the last
reliable bending modes, and for the remaining room paths.
"""
from dataclasses import dataclass
import os
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import fft,signal

import piano
import tracing
from recital_hall import ray_taps,ALPHA,SCATTER

SR = 48000


@lru_cache(1)
def scene():
    with np.load(piano.REC/'Geometry/HallAir.npz') as h:
        pts = h['vertices_m'][h['triangles']]
        normals = h['normals']
        tag = h['material_name'][h['material_id']]
    tree = tracing.build_tree(pts)
    ids = np.flatnonzero((tag=='lid')&(normals[:,2]<-.8))
    tri = pts[ids]
    lens = np.linalg.norm(np.cross(tri[:,0]-tri[:,1],tri[:,2]-tri[:,1]),axis=1)
    main = ids[lens.argmax()]
    return tree,pts[main,0],normals[main],tri


@njit
def visible(sources,mics,tree,plane,normal,lid):
    paths = np.full((2,len(mics),len(sources)),-1.)
    for i,src in enumerate(sources):
        for j,end in enumerate(mics):
            f,d = tracing.trace(src,end,tree)
            if f<0:
                paths[0,j,i] = d
            a = (src-plane)@normal
            b = (end-plane)@normal
            if a<=0 or b<=0:
                continue
            image = end-2.*b*normal
            x = src+(image-src)*(a/(a+b))
            for triangle in lid:
                # Cross products on the XY projection of the raised lid.
                e = triangle[1]-triangle[0]
                g = triangle[2]-triangle[0]
                y = x-triangle[0]
                det = e[0]*g[1]-e[1]*g[0]
                if abs(det)<1.e-13:
                    continue
                u = (y[0]*g[1]-y[1]*g[0])/det
                v = (y[1]*e[0]-y[0]*e[1])/det
                if min(u,v,1.-u-v)<-1.e-9:
                    continue
                f,d1 = tracing.trace(src,x,tree)
                h,d2 = tracing.trace(x,end,tree)
                if f<0 and h<0:
                    paths[1,j,i] = d1+d2
                break
    return paths


def paths(modes,centre,distance):
    sources = np.column_stack([modes.xy,np.full(len(modes.xy),.828)])
    mics = np.asarray(centre)+np.array([[0,-distance/2.,0],[0,distance/2.,0]])
    p = visible(sources,mics,*scene())
    if np.any((p[0]>0).sum(1)<10):
        raise ValueError("No usable direct view")
    return p


def apertures(modes,rays,speed):
    n = round(np.max(rays)*SR/speed)+4
    out = np.empty((len(rays),2,len(modes.f),n),np.float32)
    for i in range(len(rays)):
        for j in range(2):
            r = rays[i,j]
            ids = np.flatnonzero(r>0.)
            delay = r[ids]*SR/speed
            inv = modes.dx**2/r[ids]
            a = np.zeros((len(r),n),np.float32)
            t = delay.astype(int)
            a[ids,t] = (t+1.-delay)*inv
            a[ids,t+1] = (delay-t)*inv
            out[i,j] = modes.shape.astype('f')@a
    return out


def metal_paths(modes,centre,air,atlas,ap,extra,room,reflections):
    """Merge the upper face of the casting in the same phase convention."""
    from scipy import sparse
    import reflection
    ears = np.asarray(centre)+np.array([[0.,-air.spacing/2.,0.],[0.,air.spacing/2.,0.]])
    rays = visible(modes.top,ears,*scene())
    end = int(rays.max()*SR/air.speed)+3
    if end>ap.shape[-1]:
        ap = np.pad(ap,((0,0),(0,0),(0,0),(0,end-ap.shape[-1])))
    for a in range(2):
        for j in range(2):
            d = rays[a,j]
            r = np.flatnonzero(d>0.)
            t = d[r]*SR/air.speed
            i = t.astype(int)
            w = modes.area[r]/d[r]
            M = sparse.coo_matrix((np.r_[w*(i+1.-t),w*(t-i)].astype('f'),
                                  (np.r_[i,i+1],np.r_[r,r])),shape=(end,len(d)))
            ap[a,j,:,:end] += (M.tocsr()@modes.iron.T).T
    if reflections:
        dist,mats = reflection.survey(modes,centre,air,atlas,scene()[0],modes.top)
        h = reflection.aperture(modes,dist,mats,air,metal=True)*room.early
        if h.shape[-1]>extra.shape[-1]:
            extra = np.pad(extra,((0,0),(0,0),(0,h.shape[-1]-extra.shape[-1])))
        extra[:,:,:h.shape[-1]] += h
    return ap,extra


def projected(modes,air,timber,aperture,lid_gain,n,mode_decay=None):
    # Sum the retarded modal acceleration of individual patches at the mic.
    # A common baffled half-space and a rigid finite lid are approximations.
    f = fft.rfftfreq(n,1/SR)
    omega = 2j*np.pi*f
    freq = modes.f[:,None]
    loss = timber.support+np.pi*timber.loss*freq if mode_decay is None else mode_decay[:,None]
    transfer = omega**2/(omega**2+2*loss*omega+(2*np.pi*freq)**2)
    transfer *= (freq/1000.)**timber.colour
    transfer *= (1.+(freq/1170.)**2)**(-.5*timber.localisation)
    transfer *= 1.2/(2*np.pi*modes.mass)
    transfer = transfer.astype('complex64')
    reflection = np.sqrt(np.maximum(0.,1.-air.absorption*ALPHA[7,2])*(1-SCATTER[7]))
    waves = np.zeros((88,2,len(f)),np.complex64)
    for j in range(2):
        q = aperture[0,j]+lid_gain*reflection*aperture[1,j]
        waves[:,j] = modes.sites.astype('complex64')@(fft.rfft(q,n)*transfer)
    if timber.dipole:
        sos = signal.butter(2,timber.dipole,'highpass',fs=SR,output='sos')
        waves *= signal.sosfreqz(sos,worN=f,fs=SR)[1]
    return waves


@njit(cache=bool(os.environ.get('NUMBA_CACHE_DIR')))
def impulse(accel,omega,alpha,aperture):
    # z = v+(alpha+i*wd)*x, with a piecewise linear forcing per patch.
    # The source and propagation kernel commute. Propagate the short
    # time-of-flight histogram first, then let each oscillator ring freely.
    for j in range(len(omega)):
        w,a = omega[j],alpha[j]
        wd = np.sqrt(w*w-a*a)
        p = complex(-a,wd)/SR
        step = np.exp(p)
        right = (step-1.-p)/(p*p*SR)
        left = (step-1.)/(p*SR)-right
        z = 0.j
        prev = 0.
        d = (2.*a*a-w*w)/wd
        for i in range(aperture.shape[1]):
            q = aperture[j,i]
            z = step*z+q*right+prev*left
            accel[j,i] = q-2.*a*z.real+d*z.imag
            prev = q
        z = step*z+prev*left
        for i in range(aperture.shape[1],accel.shape[1]):
            accel[j,i] = -2.*a*z.real+d*z.imag
            z *= step
            if (i%128==0 and abs(z.real)+abs(z.imag)<1.e-29):
                accel[j,i+1:] = 0.
                break


def time_projection(modes,air,timber,aperture,lid_gain,n,mode_decay,extended=None):
    """No periodic wrap of long low modes to times before the first ray."""
    w = 2.*np.pi*modes.f
    loss = mode_decay
    if np.any(w<=loss) or n<=aperture.shape[-1]:
        raise ValueError('Expected underdamped modes and a complete path histogram')
    accel = np.zeros((len(w),n),np.float32)
    norm = ((modes.f/1000.)**timber.colour*(1.+(modes.f/1170.)**2)**
            (-.5*timber.localisation)*1.2/(2.*np.pi*modes.mass))
    ports = np.vstack((modes.sites,modes.front)) if hasattr(modes,'front') else modes.sites
    if hasattr(modes,'side'):
        ports = np.vstack((ports,modes.side))
    if hasattr(modes,'pull'):
        ports = np.vstack((ports,modes.pull))
    L = (ports*norm).astype('f')
    def reflection(surface):
        return np.sqrt(max(0.,1.-air.absorption*ALPHA[surface,2])*(1-SCATTER[surface]))
    waves = np.empty((len(ports),2,n),np.float32)
    for j in range(2):
        q = aperture[0,j]+lid_gain*reflection(7)*aperture[1,j]
        if air.stage:
            q -= air.stage*np.sqrt(air.underside)*reflection(0)*aperture[2,j]
        if extended is not None:
            end = max(q.shape[1],extended.shape[2])
            q = np.pad(q,((0,0),(0,end-q.shape[1])))
            q[:,:extended.shape[2]] += extended[j]
        impulse(accel,w,loss,q)
        waves[:,j] = L@accel
    if timber.dipole:
        sos = signal.butter(2,timber.dipole,'highpass',fs=SR,output='sos')
        waves = signal.sosfilt(sos,waves).astype('f')
    return fft.rfft(waves)


@dataclass(frozen=True)
class Array:
    gain: float = 1.
    extent: float = 1.
    lid: float = 1.
    start: float = 925.
    end: float = 1460.
    causal: bool = False
    reflections: bool = False


class Pickup:
    def __init__(self,grand,explicit,room,config=Array(),near=None):
        hall = grand.hall
        board = grand.board
        self.room = room
        modes,_ = explicit
        air = hall.air
        if hall.seat=='Stage pair':
            with np.load(hall.atlas) as z:
                centre = z['desk_m']
        else:
            with np.load(piano.REC/'Geometry/Paths.npz') as z:
                centre = z['listener_m'][list(z['listener_id']).index(hall.seat)]
        rays = paths(modes,centre,air.spacing)
        if air.stage:
            from platform_wave import paths as reflection
            rays = np.concatenate([rays,reflection(modes,centre,air.spacing)[None,:,:]])
        self.visible_m2 = ((rays>0)*modes.dx**2).sum(axis=-1)
        ap = apertures(modes,rays,air.speed)
        n = 32768
        extra = None
        if config.reflections:
            import reflection
            d,mat = reflection.survey(modes,centre,air,hall.atlas,scene()[0])
            self.paths = np.sum(d>0.,axis=(1,2))
            extra = reflection.aperture(modes,d,mat,air)*room.early
        frame = hasattr(modes,'front')
        if frame:
            ap,extra = metal_paths(modes,centre,air,hall.atlas,ap,extra,room,config.reflections)
        if config.causal or air.stage or config.reflections or frame:
            q = time_projection(modes,air,board.timber,ap,config.lid,n,board.decay,extra)/hall.reference
        else:
            q = projected(modes,air,board.timber,ap,config.lid,n,board.decay)/hall.reference
        q *= np.exp(-air.loss(fft.rfftfreq(n,1/SR))*np.mean(rays[rays>0]))
        # Replace only the resolved fraction, including the first specular
        # paths when they have already been integrated over the panel.
        _,r = ray_taps(air,hall.seat,hall.atlas,lid=False)
        if config.reflections:
            r = 0.
        endpoint = hall.direct+room.early*(ray_taps(air,hall.seat,hall.atlas)[1]-r)/hall.reference
        buses = np.argmin(abs(piano.ANCHORS[:,None]-np.arange(21,109)),axis=0)
        if hasattr(modes,'side'):
            buses = np.tile(buses,3)
            pressure = np.vstack([board.ir,board.front_ir,board.side_ir])
        elif frame:
            buses = np.tile(buses,2)
            pressure = np.vstack([board.ir,board.front_ir])
        else:
            pressure = board.ir
        if hasattr(modes,'pull'):
            buses = np.r_[buses,buses[:88]]
            pressure = np.vstack((pressure,board.pull_ir))
        front = fft.rfft(pressure,n)[:,None,:]*fft.rfft(endpoint[buses].astype('f'),n)
        f = fft.rfftfreq(n,1/SR)
        w = .5+.5*np.cos(np.pi*np.clip((f-config.start)/(config.end-config.start),0.,1.))
        self.norms = np.sqrt(np.mean(abs(np.stack([front,q])[:,:,:,f<1200])**2,axis=(1,2,3)))
        self.ir = fft.irfft((config.gain*q-front)*w*config.extent).astype('f')
        if near is not None:
            if not (config.reflections and frame and air.stage and extra is not None):
                raise ValueError('Early correction needs complete surface and specular paths')
            # Partition paths by *propagation time*, before applying the
            # oscillator response. A short path excites a long resonance.
            from wave_pickup import fade
            def early(x):
                return x*fade(np.arange(x.shape[-1])/SR,near).astype('f')
            near_field = time_projection(modes,air,board.timber,early(ap),config.lid,
                                         n,board.decay,early(extra))/hall.reference
            near_field *= np.exp(-air.loss(f)*np.mean(rays[rays>0]))
            spec = early(endpoint)
            prior = fft.rfft(pressure,n)[:,None,:]*fft.rfft(spec[buses].astype('f'),n)
            self.initial = fft.irfft((config.gain*near_field-prior)*w*config.extent).astype('f')
            self.initial[:,:,-1800:] *= np.linspace(1.,0.,1800)
            self.specular = endpoint,spec
        self.ir[:,:,-1800:] *= np.linspace(1,0,1800)
        if hasattr(modes,'pull'):
            self.ir,self.front_ir,self.side_ir,self.pull_ir = np.split(self.ir,4)
        elif hasattr(modes,'side'):
            self.ir,self.front_ir,self.side_ir = np.split(self.ir,3)
        elif frame:
            self.ir,self.front_ir = np.split(self.ir,2)

    def render(self,k,wave):
        return signal.oaconvolve(wave[None,:].astype('f'),self.ir[k-21],axes=1)[:,:len(wave)].T
