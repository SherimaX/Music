"""Force at the bridge -> radiated pressure. Reduced orthotropic soundboard.
A finite modal sum with position-dependent loading and angular radiation.
This computes impulse responses from the installed model. No recorded IRs.
"""
from dataclasses import dataclass
import numpy as np
from scipy import signal,fft

import standard
import piano

SR = piano.SR
# Same plate spans, rib section, spacing and diaphragm prescription as D study.
LX,LY = 1.48,2.30


@dataclass(frozen=True)
class Timber:
    density: float = 420.
    along: float = 11.2e9
    across: float = .85e9
    rib: float = 9.e9
    loss: float = .023
    support: float = 10.
    variation: float = .024
    strength: float = 1.
    dispersion: float = .26
    colour: float = 0.
    diffuse: float = 0.
    localisation: float = 0.
    dipole: float = 0.
    averaging: float = 0.
    guide: float = 0.
    low_conductance: float = 1.


def diaphragm(material):
    h,area,masses = standard.board(piano.REC)
    rib_h,fraction = .023,.022/.124
    mu = material.density*h+390.*fraction*rib_h
    A = material.rib*fraction*rib_h
    centroid = .5*(rib_h+h)
    neutral = A*centroid/(material.across*h+A)
    dx = material.across*h*(h*h/12+neutral**2)+A*(rib_h**2/12+(centroid-neutral)**2)
    dy = material.along*h**3/12
    return *(np.average(z,weights=area) for z in (dx,dy,mu)),area.sum(),masses


def plate(keys,material):
    dx,dy,mu,area,masses = diaphragm(material)
    mi,ni = np.mgrid[1:46,1:92].reshape(2,-1)
    m,n = mi.astype(float),ni.astype(float)
    u,v = (m+.55)/LX,(n+.55)/LY
    sites = [members[0] for members in keys.values()]
    xy = np.array([s['front_and_rear_bridge'][0][:2] for s in sites])*.001
    # C4 coordinates -> case frame, the same transform as the acoustic patches.
    x,y = (xy[:,0]-.05875+LX/2)/LX,(xy[:,1]-.290)/LY
    shape = np.sin(np.pi*np.outer(x,m))*np.sin(np.pi*np.outer(y,n))
    modal_mass = np.full(len(n),mu*area*.25)
    for name,kg in masses.items():
        indices = np.array([s['body_names']['bridge']==name for s in sites])
        modal_mass += kg*np.mean(shape[indices]**2,axis=0)
    f = np.pi/2*np.sqrt((dx*u**4+2*.52*np.sqrt(dx*dy)*u*u*v*v+dy*v**4)
                         *area/(4*modal_mass))
    # The homogeneous plate cannot resolve irregular spacing or local damping.
    gen = np.random.default_rng(790)
    f *= gen.lognormal(0.,material.variation,len(f))
    keep = np.argsort(f[f<20000.])
    ids = np.flatnonzero(f<20000.)[keep]
    f = f[ids]
    alpha = material.support+np.pi*f*material.loss*gen.lognormal(0.,.19,len(f))
    return f,alpha,modal_mass[ids],shape[:,ids],mi[ids],ni[ids],area


def projected(m,k):
    """Integral of sin(pi*m*x) exp(-i*k*x) over a unit length."""
    a,b = (k-np.pi*m)*.5,(k+np.pi*m)*.5
    return (np.exp(-1j*a)*np.sinc(a/np.pi)-np.exp(-1j*b)*np.sinc(b/np.pi))/(2j)


def radiation(f,m,n,area):
    # Far-field volume flux integrated over each plate mode and over a
    # hemisphere. Use a Fibonacci quadrature to avoid favouring a nodal line.
    j = np.arange(192)+.5
    az = j*np.pi*(3-np.sqrt(5))
    r = np.sqrt(1-(j/len(j))**2)
    k = np.outer(2*np.pi*f/343,r)
    x = projected(m[:,None],k*LX*np.cos(az))
    y = projected(n[:,None],k*LY*np.sin(az))
    return area*np.sqrt(np.mean(abs(x*y)**2,axis=1))


def beam(f,scale):
    # Travelling bending wave in a maple bridge at the contact. Approximate
    # the bridge's added impedance with the infinite-beam characteristic.
    EI = 11.e9*.019*.031**3/12
    mu = .019*.031*670+.18
    return 2*scale*EI**.25*mu**.75*np.sqrt(2*np.pi*f)


class Soundboard:
    def __init__(self,keys,timber=Timber()):
        self.timber = timber
        modes = plate(keys,timber)
        self.f,self.alpha,self.mass,self.shape,m,n,area = modes
        self.z = beam(self.f,timber.strength)
        self.q = radiation(self.f,m,n,area)
        self.ratio = 1/(1+self.z/740.)
        if timber.localisation:
            # Increasing confinement of radiation to a few inter-rib bays.
            self.ratio *= (1+(self.f/1170.)**2)**(-.5*timber.localisation)
        self.finish(keys)

    def finish(self,keys):
        timber = self.timber
        self.ir = self._pressure()
        if timber.dipole:
            # Approximate the acoustic short circuit of an unbaffled
            # surface, i.e. cancellation between upper and lower faces.
            sos = signal.butter(2,timber.dipole,'highpass',fs=SR,output='sos')
            self.ir = signal.sosfilt(sos,self.ir).astype('f')
        if timber.guide:
            self.ir = self._edge(keys,self.ir)

    def line_load(self,freq):
        return beam(freq,self.timber.strength)

    def mobility(self,key,freq):
        # Mean of the in-phase part of the driving point velocity admittance
        # over the finite bridge footprint, loaded by the maple beam.
        w = 2j*np.pi*freq
        y = w/(w*w+2*self.alpha[:,None]*w+(2*np.pi*self.f[:,None])**2)
        idx = slice(max(0,key-22),min(88,key-19))
        local = (self.shape[idx]**2).mean(0)
        estimate = ((.77*local+.23*.25)/self.mass)@y
        value = estimate/(1+estimate*self.line_load(freq))
        value *= 1+(self.timber.low_conductance-1)/(1+(freq/530.)**4)
        return value.real+1j*self.timber.dispersion*value.imag

    def _edge(self,keys,ir):
        # Trial estimate of the relative radiating area of the short treble
        # bridges in the localised regime. Effective half-width is bounded
        # by distance from the treble rim. The other bridges retain the full
        # radiation of the panel. No individual pitch corrections.
        x = np.array([v[0]['front_and_rear_bridge'][0][0] for v in keys.values()])*.001-.05875
        width = np.clip((LX/2-x)/.465,0.,1.)
        f = fft.rfftfreq(8192,1/SR)
        alpha = self.timber.guide
        mag = 1.-(1.-width[:,None]**alpha)*(1.-1/(1+(f/1250.)**4))
        c = fft.irfft(np.log(mag))
        c[:,1:4096] *= 2
        c[:,4097:] = 0.
        impulse = fft.irfft(np.exp(fft.rfft(c)))[:,:1024].astype('f')
        return signal.fftconvolve(ir,impulse,axes=-1)[:,:ir.shape[1]].copy()

    def _pressure(self):
        # Statistical angular projection. The mode-dependent signed phase
        # represents the unresolved radiation directions reaching the lid.
        f,a = self.f,self.alpha
        w = 2*np.pi*f
        wd = np.sqrt(w*w-a*a)
        random = np.random.default_rng(438)
        phase = random.uniform(-np.pi,np.pi,len(f))
        if hasattr(self,'pole_phase'):
            phase[:len(self.pole_phase)] = self.pole_phase
        gain = (self.q*w*self.ratio/self.mass)*(1.2/(2*np.pi*SR))
        gain *= (f/1000.)**self.timber.colour
        gain *= np.minimum(1.,f/86.)
        ir = np.zeros((88,32768),np.float32)
        for i,j in zip([0,1024,3072,8192,16384],[1024,3072,8192,16384,32768]):
            active = np.flatnonzero(a*i/SR<12.)
            if len(active)==0:
                break
            t = np.arange(i,j)/SR
            u = active[:,None]
            # Impulse response of an underdamped velocity mode.
            ring = np.exp(-a[u]*t)*np.cos(wd[u]*t+phase[u])
            ir[:,i:j] = (self.shape[:,active]*gain[active]).astype('f')@ring.astype('f')
        ir[:,-2048:] *= np.linspace(1,0,2048)
        if self.timber.diffuse:
            # Only the angularly unresolved part adds as power. A causal
            # minimum-phase equivalent keeps its envelope independent of the
            # choice of random phases in one particular microphone direction.
            amount = self.timber.diffuse
            return ir*(1.-amount)+self._diffuse(gain,ir.shape[1])*amount
        return ir

    def _diffuse(self,gain,length):
        freq = fft.rfftfreq(8192,1/SR)
        x = (2*np.pi*freq)**2
        y = (2*np.pi*self.f)**2
        power = np.zeros((88,len(freq)))
        for i in range(0,len(y),256):
            r = slice(i,i+256)
            mag = x/((x-y[r,None])**2+4*x*self.alpha[r,None]**2)
            force = (self.shape[:,r]*(SR*gain[r]))**2
            power += force@mag
        power[:,0] = 1.e-9
        # Power at the actual station, with nearby bridge stations included.
        from scipy.ndimage import gaussian_filter1d
        power = .52*power+.48*gaussian_filter1d(power,2.,axis=0)
        if self.timber.averaging:
            # Unresolved angular averaging. Smooth only the field component
            # in which modal energies add incoherently, not the near mic.
            amount = self.timber.averaging
            p0 = gaussian_filter1d(power,7.,axis=1)
            p0 = gaussian_filter1d(p0,4.,axis=0)
            power = (1-amount)*power+amount*p0
        cepstrum = fft.irfft(.5*np.log(power+1.e-15))
        cepstrum[:,1:4096] *= 2
        cepstrum[:,4097:] = 0.
        wave = fft.irfft(np.exp(fft.rfft(cepstrum)))
        wave[:,-1024:] *= np.linspace(1,0,1024)
        return np.pad(wave.astype('f'),((0,0),(0,length-8192)))

    def radiate(self,k,wave):
        return signal.oaconvolve(wave.astype('f'),self.ir[k-21])[:len(wave)]


@dataclass(frozen=True)
class Room:
    early: float = .39
    late: float = .35
    grouped: bool = False


class Hall:
    """Reuse only explicit propagation paths and the diffuse far field."""
    def __init__(self):
        self.direct,self.early,self.late = piano.auditorium()
        self.rays = grouped_rays()

    def sit(self,buses,room=Room()):
        ir = np.pad(room.late*self.late,((0,0),(0,0),(2200,0)))
        direct,early = self.rays if room.grouped else (self.direct,self.early)
        ir[:,:,:direct.shape[2]] += direct+room.early*early
        hop = 131072
        length = buses.shape[1]
        output = np.zeros((2,length+hop*2),np.float32)
        spectrum = fft.rfft(ir.astype('f'),hop*2)
        for i in range(0,length,hop):
            body = fft.rfft(buses[:,i:i+hop],hop*2)
            output[:,i:i+2*hop] += fft.irfft((body[:,None,:]*spectrum).sum(axis=0),hop*2)
        return output[:,:length].T.copy()


def grouped_rays():
    """Use one unobstructed arrival per bridge region and one per reflector.
    Spatial integration is already done in the plate. Summing all 82 copies
    a second time as coherent sources aliases their grid into the music.
    """
    keys = piano.strings()
    bridge = np.array([keys[k][0]['front_and_rear_bridge'][0] for k in piano.ANCHORS])*.001
    bridge[:,0] -= .05875
    with np.load(piano.REC/'Geometry/Paths.npz') as z,np.load(piano.REC/'Geometry/HallAir.npz') as h:
        seat = list(z['listener_id']).index(piano.SEAT)
        pos = z['listener_m'][seat]
        source = z['source_m'][1:]
        offset = z['offset'][seat,1:]
        visible = z['block_face'][seat,1:]<0
        refl = slice(offset[0],offset[-1])
        parent = np.repeat(np.arange(len(source)),np.diff(offset))
        face = z['bounce_face'][refl]
        tag = h['material_name'][h['material_id'][face]]
        point = z['bounce_m'][refl]
        distance = z['path_length_m'][refl]
        area = z['patch_area_m2']
    response = np.zeros((2,4,2,6000))
    def ray(kind,i,q,d,gain):
        az = (q-pos)/np.linalg.norm(q-pos)
        for side,sign in enumerate([-1,1]):
            delay = SR*(d-.095*sign*az[1])/343
            a = int(delay)
            if a>0 and a+1<6000:
                volume = gain*(1+.23*sign*az[1])/d
                response[kind,i,side,a] += volume*(a+1-delay)
                response[kind,i,side,a+1] += volume*(delay-a)
    for i,b in enumerate(bridge):
        weight = area*np.exp(-np.sum((source-b)**2,axis=1)/.28)
        q = source[np.argmax(weight*visible)]
        ray(0,i,q,np.linalg.norm(q-pos),1.)
        for name in sorted(set(tag)-{'soundboard'}):
            for half in (-1,1):
                select = np.flatnonzero((tag==name)&(half*(point[:,1]-pos[1])>=0))
                if not len(select):
                    continue
                w = weight[parent[select]]
                j = select[np.argmax(w)]
                gain = .86 if name=='lid' else .54
                if name=='bent_rim':
                    gain *= .44
                ray(1,i,point[j],distance[j],gain*np.sqrt(w.sum()/weight.sum()))
    response /= np.sqrt(.5*np.sum(response**2,axis=(2,3),keepdims=True))
    return response
