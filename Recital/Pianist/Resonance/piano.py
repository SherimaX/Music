"""CPU piano sketch. SI units, sample clock at 48 kHz. No instrument recordings."""
from pathlib import Path
import math
import json
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from scipy import signal, fft
from numba import njit
from crown import curves
import standard

REC = Path(__file__).resolve().parents[2]
SR = 48000
ANCHORS = np.array([30, 49, 67, 87])
SEAT = 'Circle_01_2_05'
ASSEMBLY = REC/'Validation/Assembly'
SHIFT = json.loads((ASSEMBLY/'UnaCorda.json').read_text('utf8'))
SHIFT_MM = SHIFT['summary']['shift_mm']


def contact(members, soft, fresh=.32):
    """LOD0 gap at full throw. New felt is less compact than the worn grooves."""
    k = members[0]['midi']
    if not 0<=soft<=1:
        raise ValueError("Pedal must be in [0,1]")
    x = np.array([m['hammer']['point'][0] for m in members])
    distance = np.min(abs(x[:,None]-soft*SHIFT_MM-x[None,:]),axis=1)
    # Gaussian approximation to a compacted groove. No level switch.
    weight = fresh+(1-fresh)*np.exp(-.5*(distance/.39)**2)
    return curves(k,SHIFT_MM*soft),weight


@njit(fastmath=True)
def course(frames, attacks, speeds, lift, mass, stiffness, exponent, profile, weight,
           coupling, a, b, push, felt, load):
    """One shared hammer. Keep every modal state through successive impacts."""
    x = np.zeros(a.shape)
    old = x.copy()
    out = np.zeros(frames, np.float32)
    impulse = np.zeros(frames, np.float32)
    z = v = 0.
    next_hit = 0
    active_until = 0
    relax = np.zeros(a.shape[0])
    peaks = np.zeros(a.shape[0])
    compression = np.zeros(a.shape[0])
    count = min(6,a.shape[1])
    for i in range(frames):
        # Avoid subnormal tails in long pedal runs without truncating audible motion.
        if i % 2048 == 0:
            for j in range(a.shape[0]):
                for k in range(a.shape[1]):
                    if abs(x[j,k])+abs(old[j,k])<1.e-28:
                        x[j,k] = old[j,k] = 0.
        if next_hit < len(attacks) and i == attacks[next_hit]:
            v = speeds[next_hit]
            z = 0.
            next_hit += 1
            active_until = i + 480
            relax[:] = 0.
        force = bridge = 0.
        touch = i < active_until
        if touch:
            z += v / SR
        decay = lift[i]
        # Rank-one loss at the common termination. Opposing polarities persist.
        if a.shape[0]==3:
            for k in range(count):
                vel = ((x[0,k]-old[0,k])+(x[1,k]-old[1,k])+(x[2,k]-old[2,k]))
                dx = coupling*vel
                old[0,k] += dx
                old[1,k] += dx
                old[2,k] += dx
        elif a.shape[0]==2:
            for k in range(count):
                dx = coupling*((x[0,k]-old[0,k])+(x[1,k]-old[1,k]))
                old[0,k] += dx
                old[1,k] += dx
        if not touch:
            for j in range(a.shape[0]):
                for k in range(a.shape[1]):
                    q = (a[j,k]*x[j,k] + b[j,k]*old[j,k])*decay
                    old[j,k] = x[j,k]*decay
                    x[j,k] = q
                    bridge += load[j,k]*q
            out[i] = bridge
            continue
        for j in range(a.shape[0]):
            pos = 0.
            for k in range(a.shape[1]):
                pos += x[j,k] * felt[j,k]
            u = max(z-pos,0.)*40000
            if u>=240:
                raise ValueError("Felt compression exceeds the 6 mm projected range")
            l = int(u)
            step = profile[j,l+1]-profile[j,l]
            depth = profile[j,l]+(u-l)*step
            strain = depth**exponent
            # Loss through history-dependent relaxation, unilateral contact.
            f = stiffness*weight[j]*max(0.,strain-.4*relax[j])*max(0.,step*40000)
            relax[j] += .071*(strain-relax[j])
            peaks[j] = max(peaks[j],f)
            compression[j] = max(compression[j],depth)
            force += f
            for k in range(a.shape[1]):
                q = (a[j,k]*x[j,k] + b[j,k]*old[j,k] + push[j,k]*f)*decay
                old[j,k] = x[j,k]*decay
                x[j,k] = q
                bridge += load[j,k]*q
        if touch:
            v -= force/(SR*mass)
        out[i] = bridge
        impulse[i] = force
    return out,impulse,peaks,compression


def wire(m):
    key = m['midi']
    start = m['front_bearing']
    length = math.dist(start, m['front_and_rear_bridge'][0])*.001
    strike = math.dist(start, m['hammer']['point'])*.001/length
    d = m['steel_mm']*.001
    mu = 7850*np.pi*d**2/4
    if m['wrap_mm']:
        # Estimated copper fill, reduced at the two unwrapped ends.
        mu += 8900*.77*np.pi/4*((m['outside_mm']*.001)**2-d*d)*m['wrap_mm']['length']*.001/length
    cents = np.interp(key, [21,36,48,60,69,84,96,108], [-22,-10,-4,-2,0,4,13,32])
    f = 440*2**((key-69+cents/100)/12)
    bend = np.pi**3*200e9*d**4/(64*length**2)
    tension = (2*length*f)**2*mu-bend
    # Effective stiffness correction from the pilot's partial spacing.
    B = bend/tension*np.interp(key,[21,40,57,60,72,84,108],[1.2,1,1,1.3,1.36,1.86,2.25])
    return length, strike, mu, f, tension, B


def coefficients(members, width, detune, loss, bloom, strike_mm, scale):
    key = members[0]['midi']
    n = np.arange(1,161)
    rows = []
    for j,m in enumerate(members):
        L, p, mu, f, T, B = scale[m['member']] if scale is not None else wire(m)
        p += strike_mm*.001/L
        assert 0 < p < 1
        df = {1:[0], 2:[-.48,.48], 3:[0.,-.65,.91]}[len(members)][j]
        freq = f * 2**(df*detune/1200) * n * np.sqrt((1+B*n*n)/(1+B))
        w = 2*np.pi*freq
        rate = (.38 + .00037*f + .00011*freq + .000000046*freq**2 + .03*n)
        extra = .00055*freq+.74*(n-1)*min(1.,f/420)
        r = np.exp(-loss*(rate+bloom*extra)/SR)
        h = np.sin(np.pi*p*n)*np.sinc(width*n/(2*L))
        g = h*r*np.sin(w/SR)/(w*SR*.5*mu*L)
        bridge = T*np.pi*n/L*(-1.)**(n+1)*(1+B*n*n)
        bridge *= (1+(freq/1200)**2)**(-.58*bloom)
        bridge *= (1+.13*(n-1)*min(1.,f/380))**(-bloom)
        rows.append([2*np.cos(w/SR)*r,-r*r,g,h,bridge])
    keep = np.searchsorted(freq,12500)
    return tuple(np.ascontiguousarray(x[:,:keep]) for x in np.array(rows).transpose(1,0,2))


def strings():
    members = json.loads((REC/'Art/Instrument/Stringing_I/Members.json').read_text('utf8'))
    return {k:[m for m in members if m['midi']==k] for k in range(21,109)}


def groups(notes,split):
    for key in sorted({row[1] for row in notes}):
        group = []
        release = 0
        for row in sorted((t,s,end) for t,k,s,end in notes if k==key):
            if split and key<=91 and group and row[0]>release+.55:
                yield key,group
                group = []
            group.append(row)
            release = max(release,row[2])
        yield key,group


def mix_wires(keys, notes, frames, hardness=1., width=.009, detune=1., loss=1.,
              bloom=1., knock=.16, soft=False, fresh=.32, strike_mm=0., audit=None, split=True,
              action=0., pedal_ms=None, reference=False, tuning_cents=None,
              treble_loss=1., treble_felt=1.):
    buses = np.zeros((4,frames),np.float32)
    scale = standard.fit(keys) if reference else None
    if tuning_cents is not None:
        if not reference:
            raise ValueError('Tension adjustment uses the fixed D geometry')
        from stretch import retension
        scale = retension(keys,scale,tuning_cents)
    if pedal_ms is not None:
        # Same 1 kHz control and travel curve as practice/sampler.cpp.
        # A partially raised damper can catch a note after its key is released.
        travel = np.asarray(pedal_ms,dtype=float)
        if (travel.ndim!=1 or len(travel)*48<frames or
            not np.all((0<=travel)&(travel<=1))):
            raise ValueError('Sustain data must cover the performance at 1 kHz')
        contact_ms = np.maximum(0.,1.-(travel/.866)**1.37)**1.73
        split = False
    if action:
        support = keybed()
    for key,group in groups(notes,split):
        start = round(group[0][0]*SR)
        stop = min(frames,round((max(t[2] for t in group)+.55)*SR)) if key<=91 and pedal_ms is None else frames
        length = stop-start
        attacks = np.array([round(t*SR)-start for t,_,_ in group])
        speeds = np.array([s for _,s,_ in group],float)
        if key>91:
            damper = np.ones(length)
        else:
            if pedal_ms is None:
                damper = np.full(length,math.exp(-(18+key*.26)/SR))
            else:
                factors = np.exp(-((18+key*.26)/SR)*contact_ms[start//48:(stop+47)//48])
                damper = np.repeat(factors,48)[start%48:start%48+length]
            for i,(_,_,end) in enumerate(group):
                damper[attacks[i]:round(end*SR)-start] = 1.
        mass = np.interp(key,[21,60,108],[.012,.0084,.0048])
        stiff = 1.e11*hardness*2**((key-60)/16)
        exponent = 3.
        if reference:
            mass,base,exponent = standard.hammer(key)
            stiff = base*hardness/len(keys[key])
        transition = np.clip((key-64)/24,0.,1.)
        stiff *= 1.+transition*(treble_felt-1.)
        local_loss = loss*(1.+transition*(treble_loss-1.))
        args = coefficients(keys[key],width*2**((60-key)/75),detune,local_loss,bloom,strike_mm,scale)
        profile,weight = contact(keys[key],soft,fresh)
        coupling = 2*np.interp(key,[21,45,60,72,84,108],[.15,.28,.46,1.32,3.7,8.])/(len(profile)*SR)
        wave,impulse,peaks,compression = course(length,attacks,speeds,damper,mass,stiff,exponent,
                                              profile,weight,coupling,*args)
        if audit is not None:
            audit.append(dict(key=key,shift_mm=SHIFT_MM*soft,peak_N=peaks.tolist(),
                              compression_mm=(1000*compression).tolist(),
                              strike_fraction=[r[1]+.001*strike_mm/r[0] for r in
                                               (scale[m['member']] if reference else wire(m) for m in keys[key])]))
        # A short force path through the action supports the start of the tone.
        if knock:
            wave += knock*impulse
        wave *= np.interp(key,[21,40,50,61,69,76,85,108],[.32,.46,.63,.93,1.,.88,.86,1.4])
        if action:
            for at,s in zip(attacks,speeds):
                # Fixed action stop after escapement, impulse proportional to speed.
                offset = at+round(SR*.006/max(.6,s))
                size = min(length-offset,len(support))
                if size>0:
                    wave[offset:offset+size] += action*s*support[:size]
        position = np.interp(key,ANCHORS,np.arange(4))
        i = min(int(position),2)
        angle = (position-i)*np.pi/2
        buses[i,start:stop] += np.cos(angle)*wave
        buses[i+1,start:stop] += np.sin(angle)*wave
    if not np.isfinite(buses).all():
        raise ArithmeticError("Unstable contact")
    return buses


@njit(fastmath=True)
def plate_modes(freq, amp, damping=1.):
    y = np.zeros(20000)
    for j,f in enumerate(freq):
        rate = (19+.024*f)*damping
        r = math.exp(-rate/SR)
        a = 2*math.cos(2*math.pi*f/SR)*r
        b = -r*r
        cur,prev = amp[j],0.
        for i in range(min(len(y),int(10*SR/rate))):
            y[i] += cur
            cur,prev = a*cur+b*prev,cur
    return y


def keybed():
    """Short, lossy wooden support response. Estimated modal frequencies."""
    f = np.array([88.,117.,163.,214.,287.,325.,396.,514.,723.,865.,1365.,1974.,2583.])
    t = np.arange(6000)/SR
    ring = np.sin(2*np.pi*f[:,None]*t)*np.exp(-(.048*f[:,None]+47)*t)
    y = np.sum(ring/(1+(f[:,None]/720)**2),axis=0)
    return (y/np.max(np.abs(y))).astype('f')


def belly(keys,diaphragm=False,board_damping=1.):
    # Equivalent orthotropic ribbed plate with effective bending constants.
    # Broad background models locally radiating modes omitted by the truncation.
    rng = np.random.default_rng(709)
    m,n = np.mgrid[1:23,1:34].reshape(2,-1)
    u,v = (m+.55)/1.48,(n+.55)/2.30
    # Quarter-sawn Sitka spruce and transformed sugar-pine ribs. SI estimates.
    h, rho, along, across = .0088, 420., 11.2e9, .85e9
    if diaphragm:
        h,area,masses = standard.board(REC)
    rib_h, fraction, rib_E = .023, .022/.124, 9.e9
    mu = rho*h + 390*fraction*rib_h
    area_E = rib_E*fraction*rib_h
    centroid = .5*(rib_h+h)
    neutral = area_E*centroid/(across*h+area_E)
    Dx = across*h*(h*h/12+neutral**2)+area_E*(rib_h**2/12+(centroid-neutral)**2)
    Dy = along*h**3/12
    if diaphragm:
        # Energy-weighted mass from actual bridge stations and mode shapes.
        Dx,Dy,mu = [np.average(z,weights=area) for z in (Dx,Dy,mu)]
        loading = np.zeros_like(u)
        for bridge,kg in masses.items():
            xyz = np.array([ms[0]['front_and_rear_bridge'][0] for ms in keys.values()
                            if ms[0]['body_names']['bridge']==bridge])
            x,y = (xyz[:,0]+735)/1480,(xyz[:,1]-290)/2300
            shape = np.sin(np.pi*m[:,None]*x)*np.sin(np.pi*n[:,None]*y)
            loading += kg*np.mean(shape**2,axis=1)
        mu += 4*loading/area.sum()
    f = np.pi/2*np.sqrt((Dx*u**4+2*.52*np.sqrt(Dx*Dy)*u*u*v*v+Dy*v**4)/mu)
    f *= rng.normal(1,.024,len(f))
    ok = f<9000
    f,m,n = f[ok],m[ok],n[ok]
    radiate = rng.standard_normal(len(f))
    filters = []
    for key in ANCHORS:
        x,y,_ = keys[key][0]['front_and_rear_bridge'][0]
        shape = np.sin(m*np.pi*(x+735)/1480)*np.sin(n*np.pi*(y-290)/2300)
        h = plate_modes(f,shape*radiate*f**1.28,board_damping)
        h /= np.linalg.norm(h)
        filters.append(h)
    return np.array(filters)


def auditorium():
    # Group the 82 emitting patches by distance to the four bridge regions.
    # Ray paths are exact at the centre seat, ear separation is first order.
    keys = strings()
    bridge = np.array([keys[k][0]['front_and_rear_bridge'][0] for k in ANCHORS])*.001
    bridge[:,0] -= .05875
    with np.load(REC/'Geometry/Paths.npz') as a, np.load(REC/'Geometry/HallAir.npz') as geo:
        idx = list(a['listener_id']).index(SEAT)
        pos = a['listener_m'][idx]
        patches = a['source_m'][1:]
        offsets = a['offset'][idx]
        visible = a['block_face'][idx,1:]<0
        bounce = a['bounce_m']
        length = a['path_length_m']
        area = a['patch_area_m2']
        mat = geo['material_name'][geo['material_id'][a['bounce_face']]]
    direct = np.zeros((4,2,6000))
    early = np.zeros_like(direct)
    for j,q in enumerate(patches):
        weights = area[j]*np.exp(-np.sum((q-bridge)**2,axis=1)/.28)
        def ray(ir,point,d,gain):
            direction = (point-pos)/np.linalg.norm(point-pos)
            for ch,sign in enumerate([-1.,1.]):
                t = SR/343*(d-sign*.095*direction[1])
                at = int(t)
                if 0<=at<ir.shape[-1]-1:
                    level = weights*gain/d*(1+.23*sign*direction[1])
                    ir[:,ch,at] += level*(at+1-t)
                    ir[:,ch,at+1] += level*(t-at)
        if visible[j]:
            ray(direct,q,np.linalg.norm(q-pos),1.)
        for r in range(offsets[j+1],offsets[j+2]):
            ray(early,bounce[r],length[r],.86 if mat[r]=='lid' else .54)
    def unit(h):
        return h/np.sqrt(np.sum(h*h,axis=(1,2),keepdims=True)*.5)
    with np.load(REC.parent/'piano_benchmark/cache/hall.npz') as h:
        late = h['far'].astype(float)
    late = np.stack([late[0]*np.cos(t)+late[1]*np.sin(t) for t in np.linspace(0,np.pi/2,4)])
    # Local coherent radiation plus the extended patch response.
    core = np.zeros_like(direct)
    for i in range(4):
        for j in range(2):
            index = np.argmax(direct[i,j])
            core[i,j,index] = 1.
    return unit(core+.32*unit(direct)),unit(early),unit(late)


class Piano:
    def __init__(self,diaphragm=False,board_damping=1.):
        self.keys = strings()
        self.body = belly(self.keys,diaphragm,board_damping)
        self.hall = auditorium()
        self.cache = {}

    def response(self,wood=.16,reflections=.37,tail=.25):
        direct,early,late = self.hall
        room = np.pad(late*tail,((0,0),(0,0),(2200,0)))
        room[:,:,:direct.shape[2]] += direct+reflections*early
        h = self.body*wood
        h[:,0] += 1.
        sos = signal.butter(2,[62,10800],fs=SR,btype='bandpass',output='sos')
        h = signal.sosfilt(sos,h)
        return signal.fftconvolve(room,h[:,None,:],axes=-1).astype('f')

    def render(self,notes,seconds,wood=.16,reflections=.37,tail=.25,**settings):
        frames = round(SR*seconds)
        buses = mix_wires(self.keys,notes,frames,**settings)
        # Block convolution. Prepared spectra are reusable across phrases.
        hop = 147456
        size = 2*hop
        key = (wood,reflections,tail)
        if key not in self.cache:
            ir = self.response(*key)
            assert ir.shape[-1]<=hop
            self.cache[key] = fft.rfft(ir,size)
        kernel = self.cache[key]
        out = np.zeros((2,frames+size),np.float32)
        for i in range(0,frames,hop):
            X = fft.rfft(buses[:,i:i+hop],size)
            Y = (X[:,None,:]*kernel).sum(axis=0)
            out[:,i:i+size] += fft.irfft(Y,size)
        return out[:,:frames].T.copy()
