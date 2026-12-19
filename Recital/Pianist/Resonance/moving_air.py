"""First-order reactive air loading on soundboard modes.

Use the in-phase acceleration part of the outgoing Rayleigh integral.
The same number of effective radiating faces appears in the separate
power-loss calculation. This perturbation uses the wooden surface only,
an infinite baffle and constant reference air, without a room echo in
the structural poles. The casting still moves with the coupled mode.
"""
from copy import copy
import numpy as np
from scipy import fft

# Double area integral of 1/r for two identical unit squares.
SELF = 4.*np.arcsinh(1.)-4.*(np.sqrt(2.)-1.)/3.


def offsets(modes):
    # Stored shape includes partial coverage. Recover the undisturbed
    # lattice from interior centroids, rounding edge centres back onto it.
    xy = modes.xy/modes.dx
    origin = np.median(xy%1.,axis=0)
    ij = np.rint(xy-origin).astype(int)
    ij -= ij.min(axis=0)
    if len(np.unique(ij,axis=0))!=len(ij):
        raise ArithmeticError("Non-unique normal radiator")
    padded = tuple(fft.next_fast_len(2*n+1,real=True) for n in ij.max(axis=0))
    return ij,padded


def integral(cells,k,order=10):
    """Average cos(kr)/r over two unit squares near the singular patch.
    Distribution of each coordinate difference is triangular. Split
    the zero-frequency singularity off before Gaussian quadrature.
    """
    x,q = np.polynomial.legendre.leggauss(order)
    x = (x+1.)*.5
    q *= (1.-x)*.5
    x = np.r_[x,-x]
    q = np.tile(q,2)
    a,b = np.meshgrid(x,x)
    w = np.outer(q,q).ravel()
    d = np.hypot(cells[:,0,None]+a.ravel(),cells[:,1,None]+b.ravel())
    M = np.empty((len(k),len(cells)))
    for i,r in enumerate(d):
        z = np.cos(k[:,None]*r)
        if np.all(cells[i]==0):
            M[:,i] = SELF+(z-1.)@(w/r)
        else:
            M[:,i] = z@(w/r)
    return M


def cell_rule(a,b):
    """Symmetric pairs share one cell kernel, including the four corners."""
    p = np.broadcast_arrays(abs(a[:,None]),abs(b))
    cells,back = np.unique(np.sort(np.stack(p,axis=-1).reshape(-1,2)),
                           axis=0,return_inverse=True)
    near = np.hypot(*cells.T)<2.5
    # Three-point Gauss for the triangular separation density in each
    # direction. E[x²]=1/6, E[x⁴]=1/15 on [-1,1].
    g = np.sqrt(.4)
    z = np.array([-g,0.,g])
    w = np.array([5.,14.,5.])/24.
    x,y = np.meshgrid(z,z)
    r = np.hypot(cells[:,0,None]+x.ravel(),cells[:,1,None]+y.ravel())
    weights = (np.outer(w,w).ravel()/np.maximum(r,.1)).astype('f')
    return cells[near],near,back.reshape(len(a),len(b)),r.astype('f'),weights


def added(modes,faces=1.65,medium=(1.2,343.),count=36,cycles=3):
    """Diagonal fluid mass, sorted as the original common-mass modes.

    Spatial autocorrelation makes the cost O(N log N) per mode. Pad by
    two to exclude wrap. Resolve cell self and immediate neighbours by
    quadrature. Iterate the reactive part at the loaded frequency.
    """
    rho,speed = medium
    if not (0.<rho<2. and 300.<speed<400. and 0.<faces<=2.):
        raise ValueError("Check physical radiation and air constants")
    xy,pad = offsets(modes)
    a,b = (np.rint(fft.fftfreq(n)*n).astype(int) for n in pad)
    cells,near,back,r,weights = cell_rule(a,b)
    dx = modes.dx
    coef = rho*faces*dx**3/(2.*np.pi)
    src = np.zeros((count,*pad),np.float32)
    dm = np.zeros(len(modes.f))
    if count<1 or cycles<1:
        raise ValueError("Expected a positive batch and iteration count")
    for i in range(0,len(dm),count):
        j = min(i+count,len(dm))
        g = src[:j-i]
        g[:,xy[:,0],xy[:,1]] = modes.shape[i:j]
        V = fft.rfft2(g)
        cov = fft.irfft2(V.real**2+V.imag**2,s=pad)
        base = modes.f[i:j]*(2.*np.pi*dx/speed)
        k = base
        for _ in range(cycles):
            phase = k.astype('f')[:,None,None]*r
            table = np.einsum('ijk,jk->ij',np.cos(phase),weights)
            table[:,near] = integral(cells,k)
            law = table[:,back.ravel()].copy().reshape(cov.shape)
            add = coef*np.sum(cov*law,axis=(1,2),dtype=np.float64)
            if (add<-.00005*modes.mass).any():
                raise ArithmeticError(('Invalid reactive load',int(i),float(add.min())))
            dm[i:j] = np.maximum(0.,add)
            k = base/np.sqrt(1.+dm[i:j]/modes.mass)
    return dm


def loaded(m,dm):
    """Keep the modal mass convention of the assembly in every port."""
    n = copy(m)
    ratio = np.sqrt(m.mass/(m.mass+dm))
    q = np.argsort(m.f*ratio)
    n.f = (m.f*ratio)[q]
    for name in ('sites','side','front','pull','tail_side','tail_along','along'):
        if hasattr(m,name):
            x = getattr(m,name)
            if x.shape[-1]==len(ratio):
                setattr(n,name,(x*ratio)[:,q].copy())
    for name in ('shape','iron'):
        x = getattr(m,name)
        val = np.empty_like(x)
        np.multiply(x[q],ratio[q,None],out=val,casting='unsafe')
        setattr(n,name,val)
    for name in ('metal_loss','participation','fractions'):
        setattr(n,name,getattr(m,name)[q])
    if hasattr(n,'power'):
        del n.power
    n.report = dict(m.report,air_mass=dict(max_ratio=float((dm/m.mass).max()),
         first_15_Hz=n.f[:15].tolist(),assumption='baffled spruce, diagonal reactance'))
    return n
