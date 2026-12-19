"""Match surface pressure from wavefield to the acoustic instrument.

The reciprocal solve returns a Green function in 1/m for every boundary
node. Integrate it against the normal acceleration shape on each face.
The early wave arrival REPLACES, rather than doubles, both the direct and
reflected fields at low frequencies. Keep the later diffuse reverberation.
"""
from dataclasses import asdict
from hashlib import sha256
import json
import numpy as np
from scipy import fft,sparse
from scipy.spatial import cKDTree

import piano
from wavefield import Wave,SR


def fractions(nodes,sites,h):
    # Piecewise bilinear weights on the pressure-cell grid. Renormalise
    # interrupted stencils at curved sides and occlusions. Preserve the
    # uniform field and the sign of the underside normal.
    raw = np.asarray(sites)[:,:2]
    d,ix = cKDTree(nodes[:,:2]).query(raw,k=6)
    f = np.maximum(0.,1.-abs(nodes[ix,:2]-raw[:,None,:])/h).prod(2)
    missing = f.sum(1)<1.e-8
    f[missing,0] = 1.
    if d[:,0].max()>4*h:
        raise ValueError('Face outside reciprocal field')
    f /= f.sum(1,keepdims=True)
    cols = np.repeat(np.arange(len(sites)),ix.shape[1])
    H = sparse.coo_matrix((f.ravel(),(ix.ravel(),cols)),shape=(len(nodes),len(sites))).tocsr()
    H.eliminate_zeros()
    return H


def integrate(modes,nodes,step,metal):
    matrix = fractions(nodes,modes.xy,step)
    bound = (matrix.astype('f')@modes.shape.T.astype('f'))*modes.dx**2
    if metal and hasattr(modes,'front'):
        a = fractions(nodes,modes.top,step)
        area = (modes.iron.T*modes.area[:,None]).astype('f')
        bound += metal*(a.astype('f')@area)
    return bound


def fade(t,design):
    a = np.clip((t-design.span+design.blend)/design.blend,0.,1.)
    return np.cos(.5*np.pi*a)


def receive(path,modes,air,hall_ref,decay,design=None,centre=None):
    """Calculate the two pressure kernels from the finite-volume solution.

    A positive real Laplace offset suppresses periodic wrap of slow modes.
    The source pulse divides out in the resolved frequency range only.
    No second dipole high-pass is needed for a two-face wave solution.
    """
    with np.load(path,allow_pickle=False) as src:
        scene = (piano.REC/'Geometry/HallAir.npz').read_bytes()
        if sha256(scene).hexdigest()!=src['geometry'].item():
            raise ValueError('Recompute the acoustic field after moving the room geometry')
        installed = Wave(**json.loads(src['design'].item()))
        if design is None:
            design = installed
        if (design.step!=installed.step or design.span>installed.span or
                design.incidence!=installed.incidence):
            raise ValueError('Missing numerical wave data')
        old = json.loads(src['air'].item())
        for key in ('celsius','spacing','absorption'):
            if getattr(air,key)!=old[key]:
                raise ValueError('Recompute wavefield for changed '+key)
        if centre is not None:
            pair = np.asarray(centre)+np.array([[0.,s*air.spacing*.5,0.] for s in (-1,1)])
            np.testing.assert_allclose(src['positions'],pair,atol=1.e-8,rtol=0.)
        rate,drive = float(src['rate']),src['pulse']
        H = np.concatenate([integrate(modes,src['top'],design.step,design.casting),
                            -design.lower*integrate(modes,src['bottom'],design.step,0.)])
        fields = src['pressure']
    if not (0.<design.start<design.end<.25*rate and 0.<design.blend<design.span<.49):
        raise ValueError('Invalid wave limits')
    offset = 5.
    freq = np.arange(0.,1.68*design.end+2.,.5)
    s = offset+2j*np.pi*freq
    q0 = np.exp(-s[:,None]*np.arange(len(drive))/rate)@drive
    w = 2.*np.pi*modes.f[:,None]
    poles = (1.2/modes.mass/hall_ref)*s**2/(s**2+2*decay[:,None]*s+w*w)
    ports = np.vstack((modes.sites,modes.front)) if hasattr(modes,'front') else modes.sites
    if hasattr(modes,'side'):
        ports = np.vstack((ports,modes.side))
    if hasattr(modes,'pull'):
        ports = np.vstack((ports,modes.pull))
    taps = np.zeros((len(ports),2,len(freq)),np.complex64)
    t = np.arange(fields.shape[1])/rate
    weight = (fade(t,design)*np.exp(-offset*t)).astype('f')
    for i,P in enumerate(fields):
        aperture = (P*weight[:,None])@H
        G = fft.rfft(aperture.T.copy(),round(2.*rate))[:,:len(freq)]
        taps[:,i] = ports.astype('f')@(G*poles/q0).astype('complex64')
    taper = .5+.5*np.cos(np.pi*np.clip((freq/design.end-1.08)/.6,0.,1.))
    taps *= taper.astype('f')
    ir = fft.irfft(taps,n=2*SR)[:,:,:32768].copy()
    t = np.arange(ir.shape[-1])/SR
    ir *= np.exp(offset*t).astype('f')
    ir[:,:,-2048:] *= np.linspace(1.,0.,2048,dtype='f')
    return ir,design


def baseline(engine,room,design,local=False):
    """Pressure to remove, excluding the retained part of the late field."""
    h,b,p = engine.hall,engine.board,engine.pickup
    n = b.ir.shape[-1]
    fs = 2*n
    early = np.zeros((4,2,n),np.float32)
    stop = min(n,h.late.shape[-1]+2200)
    early[:,:,2200:stop] = room.late*h.late[:,:,:stop-2200]
    early[:,:,:h.direct.shape[-1]] += h.direct+room.early*h.early
    # Equal-power overlap between independently computed reverberant tails.
    t = np.arange(n)/SR
    a = np.clip((t-design.span+design.blend)/design.blend,0.,1.)
    if local:
        # Resolved arrivals have coherent complements. The statistical
        # field uses equal power and contains no duplicate image paths.
        total,initial = p.specular
        m = min(total.shape[-1],n)
        early[:,:,:m] -= total[:,:,:m].astype('f')
    early *= (1.-np.sin(.5*np.pi*a)).astype('f')
    if local:
        early[:,:,:m] += initial[:,:,:m].astype('f')
    bus = np.argmin(abs(piano.ANCHORS[:,None]-np.arange(21,109)),axis=0)
    F = fft.rfft(early,fs)
    def path(ir,mic):
        z = fft.rfft(ir,fs)[:,None,:]*F[bus]
        return mic+fft.irfft(z)[:,:,:n]
    if local:
        pressure = [b.ir]
        if hasattr(b,'front_ir'):
            pressure.append(b.front_ir)
        if hasattr(b,'side_ir'):
            pressure.append(b.side_ir)
        if hasattr(b,'pull_ir'):
            pressure.append(b.pull_ir)
        pieces = np.split(p.initial,len(pressure))
        return np.vstack([path(ir,mic) for ir,mic in zip(pressure,pieces)])
    cases = [path(b.ir,p.ir)]
    if hasattr(b,'front_ir'):
        cases.append(path(b.front_ir,p.front_ir))
    if hasattr(b,'side_ir'):
        cases.append(path(b.side_ir,p.side_ir))
    if hasattr(b,'pull_ir'):
        cases.append(path(b.pull_ir,p.pull_ir))
    return np.vstack(cases)


def apply(engine,room,design,computed,local=False):
    """Apply once, to the unmodified directional instrument."""
    p = engine.pickup
    if getattr(p,'wave',False):
        raise ValueError('Low-frequency propagation has already been applied')
    if local and getattr(p,'local',False):
        raise ValueError('Fine early wave already present')
    prior = baseline(engine,room,design,local)
    if local:
        del p.initial,p.specular
    n = prior.shape[-1]
    f = fft.rfftfreq(2*n,1./SR)
    w = .5+.5*np.cos(np.pi*np.clip((f-design.start)/(design.end-design.start),0.,1.))
    delta = fft.irfft(fft.rfft(computed-prior,2*n)*w.astype('f'))[:,:,:n]
    delta[:,:,-1440:] *= np.linspace(1.,0.,1440,dtype='f')
    p.ir = p.ir+delta[:88]
    if hasattr(p,'front_ir'):
        p.front_ir = p.front_ir+delta[88:176]
    if hasattr(p,'side_ir'):
        p.side_ir = p.side_ir+delta[176:264]
    if hasattr(p,'pull_ir'):
        p.pull_ir = p.pull_ir+delta[264:352]
    if local:
        p.local = True
    else:
        p.wave = True
    ref = fft.rfft(prior[:88],2*n)
    now = fft.rfft(computed[:88],2*n)
    records = []
    for lo,hi in ((40,90),(90,150),(150,240),(240,340),(340,460),(460,540)):
        mask = (f>=lo)&(f<hi)
        rms = lambda z: float(np.sqrt(np.mean(abs(z[:,:,mask])**2)))
        records.append([lo,hi,rms(ref),rms(now)])
    return records
