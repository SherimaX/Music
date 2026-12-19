"""Hybrid directional room response. Computed paths only. Empty hall.
The late field is synthesised from band energy, not a recorded response.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d

import piano
import radiation
from tracing import SCATTER,GROUPS,group_ids

SR = 48000
BAND = np.array([125,250,500,1000,2000,4000,8000,16000])
# Estimates for an empty small hall. Absorption per encounter, not per
# occupied seating area. No calibrated coefficients exist for this mesh.
ALPHA = np.array([
    [.15,.115,.085,.075,.070,.070,.090,.11], # timber floor
    [.16,.100,.070,.070,.065,.075,.090,.11], # shell and doors
    [.22,.340,.510,.610,.640,.640,.650,.66], # exposed upholstery
    [.15,.120,.090,.090,.090,.095,.110,.13], # solid seat surfaces
    [.07,.055,.045,.045,.050,.060,.075,.09], # walls and ceiling
    [.14,.100,.065,.060,.055,.060,.080,.10], # suspended canopy
    [.13,.100,.075,.070,.090,.110,.135,.15], # diffusion surfaces
    [.12,.080,.060,.045,.045,.050,.065,.08], # lid
    [.16,.120,.090,.090,.105,.110,.120,.14], # case and furniture
    [.22,.180,.130,.115,.120,.135,.150,.20], # soundboard on return
])


@dataclass(frozen=True)
class Air:
    humidity: float = 48.
    celsius: float = 20.
    pressure: float = 101325.
    underside: float = .65    # power ratio, underside to top
    directional: float = .62
    absorption: float = 1.
    seed: int = 254606
    spacing: float = .19
    lateral: float = 1.
    # Fraction of the projected pressure returned by the wooden stage.
    # Nonzero requires a directional Pickup. The power is counted only once.
    stage: float = 0.

    @property
    def speed(self):
        return 343.2*np.sqrt((self.celsius+273.15)/293.15)

    def loss(self,f=BAND):
        # ISO 9613-1 atmospheric absorption, pressure Np per metre.
        T = self.celsius+273.15
        t = T/293.15
        p = self.pressure/101325.
        h = self.humidity*10.**(4.6151-6.8346*(273.16/T)**1.261)/p
        fo = p*(24.+4.04e4*h*(.02+h)/(.391+h))
        fn = p*t**(-.5)*(9+280*h*np.exp(-4.17*(t**(-1/3)-1)))
        oxygen = .01275*np.exp(-2239.1/T)/(fo+f*f/fo)
        nitrogen = .1068*np.exp(-3352./T)/(fn+f*f/fn)
        return f*f*(1.84e-11*np.sqrt(t)/p+t**(-2.5)*(oxygen+nitrogen))

    def power(self,mu):
        return (1-self.directional)+2*self.directional*abs(mu)


def stations(points,area):
    keys = piano.strings()
    pos = np.array([keys[k][0]['front_and_rear_bridge'][0] for k in piano.ANCHORS])*.001
    pos[:,0] -= .05875
    footprint = np.sum((points[None,:,:2]-pos[:,None,:2])**2,axis=-1)
    w = area*np.exp(-footprint/.26)
    return w/w.sum(axis=1,keepdims=True)


def bands(n):
    f = fft.rfftfreq(n,1/SR)
    # Smooth power-complementary crossover, a common random phase at
    # every band so equal gains reconstruct the same broadband pressure.
    u = np.log2(np.maximum(1.,f)/BAND[0])
    z = np.arange(len(BAND))[:,None]
    x = np.clip(abs(z-u.clip(0,len(BAND)-1)),0.,1.)
    return (.5+.5*np.cos(np.pi*x)).astype('f')


def ray_taps(air,seat,history=None,lid=True):
    """Single coherent ray per localised region, surface and half-space.
    Sum intercepted power over the patches to estimate the visible area.
    """
    atlas = history if seat=='Stage pair' else piano.REC/'Geometry/Paths.npz'
    with np.load(atlas) as z, np.load(piano.REC/'Geometry/HallAir.npz') as h:
        if seat=='Stage pair':
            listener = z['desk_m']
            pos = z['position_m']
            w = stations(pos,z['area'])
            vis = z['visible']
            u = z['start']
        else:
            i = list(z['listener_id']).index(seat)
            listener = z['listener_m'][i]
            pos = z['source_m'][1:]
            w = stations(pos,z['patch_area_m2'])
            vis = z['block_face'][i,1:]<0
            u = z['offset'][i,1:]
        src = np.repeat(np.arange(len(pos)),np.diff(u))
        sel = slice(u[0],u[-1])
        vertex = z['bounce_m'][sel]
        distance = z['path_length_m'][sel]
        mids = h['material_id'][z['bounce_face'][sel]]
        name = h['material_name'][mids]
        family = group_ids(h['material_name'])[mids]
    n = 8192
    direct = np.zeros((2,4,2,n))
    width = 256 if seat=='Stage pair' else 1024
    weights = bands(width)
    def put(branch,k,az,d,level):
        curve = level*np.exp(-air.loss()*d)
        for ear,sign in enumerate((-1,1)):
            t = (d-.5*air.spacing*sign*az)*SR/air.speed
            at = int(t)
            v = 1.+az*sign*air.lateral*np.array([.02,.05,.10,.19,.30,.39,.46,.5])
            phase = np.exp(-2j*np.pi*(t-at)*fft.rfftfreq(width))
            ir = fft.fftshift(fft.irfft(((v*curve)@weights)*phase))
            lo = at-width//2
            # A close stereo pair may be less than half a filter length
            # away. Retain the causal samples of the arrival in that case.
            a,b = max(0,lo),min(n,lo+width)
            if a<b:
                direct[branch,k,ear,a:b] += (ir*np.hanning(width))[a-lo:b-lo]
    for k,r in enumerate(w):
        q = r*vis
        if q.sum():
            pt = pos[np.argmax(q)]
            dist = np.linalg.norm(pt-listener)
            a = (pt-listener)/dist
            put(0,k,a[1],dist,np.sqrt(q.sum()*air.power(a[2]))/dist)
        for kind in sorted(set(name)-{'soundboard'}):
            if kind=='lid' and not lid:
                continue
            for half in (-1,1):
                hit = np.flatnonzero((name==kind)&(half*(vertex[:,1]-listener[1])>=0))
                if not len(hit):
                    continue
                v = r[src[hit]]
                j = hit[np.argmax(v)]
                a = vertex[j]-listener
                b = vertex[j]-pos[src[j]]
                m = family[j]
                mu = b[2]/np.linalg.norm(b)
                weight = (1.-SCATTER[m])*max(0.,air.power(mu))*v.sum()
                loss = np.maximum(.01,1.-air.absorption*ALPHA[m])
                put(1,k,a[1]/np.linalg.norm(a),distance[j],np.sqrt(loss*weight)/distance[j])
    return direct


def echogram(history,air):
    # Area weighted sampling over the panel, for paths travelling upwards
    # and downwards. Record power per ms in seven lateral direction bins.
    with np.load(history) as data:
        if (data['groups'].tolist()!=GROUPS or not np.array_equal(SCATTER,data['scattering'])
                or data['air_sha256'].item()!=sha256((piano.REC/'Geometry/HallAir.npz').read_bytes()).hexdigest()):
            raise ValueError("Regenerate hall paths for this geometry")
        e = data['events'].astype(float)
        seat = data['seat'].item()
        n = int(1000*data['range_m'].item()/air.speed)-2
        density = 4./(float(data['samples'])*float(data['radius'])**2)
    power = density*air.power(e[:,2])*np.where(e[:,1]>0,1.,air.underside)
    if not 0<=air.stage<=1:
        raise ValueError('Invalid stage projection')
    if air.stage:
        # First, downward, timber floor. Keep the diffusely scattered
        # portion in the echogram and account for occlusion in the integral.
        hit = (e[:,5]==1)&(e[:,1]<0)&(e[:,7]==1)
        power[hit] *= 1.-air.stage**2*(1.-SCATTER[0])
    # Smooth receiver aperture. Its mean over the cross section is 1.
    power *= 2.*(1.-e[:,6])
    trans = np.log(np.maximum(.01,1-air.absorption*ALPHA))
    attenuation = e[:,7:]@trans-2*e[:,3,None]*air.loss()
    amount = power[:,None]*np.exp(attenuation)
    t = (1000*e[:,3]/air.speed).astype(int)
    a = np.rint(e[:,4]*3.+3.).astype(int)
    energy = np.zeros((7,n+5,len(BAND)))
    np.add.at(energy,(a,t),amount)
    energy = energy[:,:n]
    first = gaussian_filter1d(energy,2.1,axis=1)
    middle = gaussian_filter1d(energy,8.,axis=1)
    last = gaussian_filter1d(energy,22.,axis=1)
    ms = np.arange(n)[None,:,None]
    x = np.clip((ms-65.)/57.,0.,1.)
    y = np.clip((ms-136.)/166.,0.,1.)
    energy = first*(1-x)+((1-y)*middle+y*last)*x
    ramp = 5.5 if seat=='Stage pair' else 43.
    energy *= np.clip((ms-ramp)/3.,0.,1.)
    # Extrapolate the declining late energy, common slopes and progressively
    # diffuse directions. The regression is only over the populated region.
    t0,t1 = 175,min(n-55,780)
    fit = np.arange(t0,t1)
    slope,intercept = np.polyfit(fit,np.log(energy[:,fit].sum(axis=0)+1.e-26),1)
    if np.max(slope)>=-.001:
        raise ArithmeticError("Non-decaying room response")
    length = 2560
    field = np.zeros((7,length,len(BAND)))
    field[:,:n] = energy
    shape = np.arange(length)[None,:,None]
    tail = np.exp(intercept+shape*slope)/7.
    mix = np.clip((shape-(t1-100))/120.,0.,1.)
    field = field*(1-mix)+mix*tail
    field[:,-105:] *= np.linspace(1,0,105)[None,:,None]**2
    return seat,field,-.006*np.log(10.)/slope


def diffuse_field(field,air):
    """Convert ray energy to a pressure process for each bridge zone.
    A shared pressure wave reaches the ears with a direction-dependent lag.
    """
    k,ms,nb = field.shape
    count = ms*48
    split = bands(count)
    rng = np.random.default_rng(air.seed)
    time = np.arange(count)/48.
    clock = np.arange(ms)+.5
    result = np.zeros((4,2,count),np.float32)
    for j,az in enumerate(np.linspace(-1.,1.,k)):
        seed = rng.standard_normal((5,count),dtype=np.float32)
        stream = .94*seed[1:]+np.sqrt(1.-.94**2)*seed[0:1]
        spec = fft.rfft(stream)
        full = np.zeros((4,count),np.float32)
        for b,w in enumerate(split):
            env = np.sqrt(np.interp(time,clock,field[j,:,b])/48.).astype('f')
            full += fft.irfft(spec*w)*env
        spread = fft.rfft(full)
        for ch,sign in enumerate((-1.,1.)):
            delay = -.5*air.spacing*sign*az*SR/air.speed
            head = (1.+az*sign*air.lateral*np.array([.015,.035,.09,.18,.32,.41,.48,.5]))@split
            h = head*np.exp(-2j*np.pi*delay*fft.rfftfreq(count))
            result[:,ch] += fft.irfft(spread*h.astype('complex64'))
    start = np.flatnonzero(field.sum(axis=(0,2))>0)[0]
    result[:,:,:max(0,(start-2)*48)] = 0.
    return result


class RecitalHall(radiation.Hall):
    """Same rendering interface as the fast four-zone hall. The microphone
    mix in Room applies independently to direct, early and later arrivals.
    """
    def __init__(self,history,air=Air()):
        seat,e,self.decay = echogram(history,air)
        d,r = ray_taps(air,seat,history)
        field = diffuse_field(e,air)
        scale = np.sqrt(np.sum(d*d)/8.)
        if scale<=1.e-9:
            raise ValueError("No direct path to the selected position")
        self.reference = scale
        self.atlas = history
        self.direct = d/scale
        end = .088 if seat=='Stage pair' else .120
        early = np.clip((end-np.arange(5760)/SR)/.027,0.,1.)
        self.early = np.zeros((4,2,8192))
        self.early[:,:,:len(early)] = field[:,:,:len(early)]*early
        field[:,:,:len(early)] *= 1.-early
        self.early = (self.early+r)/scale
        self.late = field[:,:,2200:]/scale
        self.rays = (self.direct,self.early)
        self.seat = seat
        self.air = air
