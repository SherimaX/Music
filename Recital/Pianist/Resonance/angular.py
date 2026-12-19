"""Fast Rayleigh integral for many modes at distinct frequencies.

Project a surface onto planes perpendicular to each outgoing ray. The
pressure aperture on a ray is the spatial Fourier transform of that
signed distribution. Four cubic weights preserve area. Divide out their
common sinc^4 in the resolved band. Direct quadrature in joint.far is the
independent reference.
"""
import os
import numpy as np
from numba import njit


@njit(fastmath=True,cache=bool(os.environ.get('NUMBA_CACHE_DIR')))
def project(amplitudes,omega,slab,weights,n,real,imag):
    # Process a block of frequencies together. No allocation per point.
    b = amplitudes.shape[-1]
    x = np.cos(omega)
    y = np.sin(omega)
    acc = np.zeros((n,b),np.float32)
    for i in range(len(amplitudes)):
        for j in range(len(slab)):
            acc[:,:] = 0.
            for k in range(amplitudes.shape[1]):
                p = slab[j,k]
                a,c,d,e = weights[j,k]
                for q in range(b):
                    u = amplitudes[i,k,q]
                    acc[p,q] += a*u
                    acc[p+1,q] += c*u
                    acc[p+2,q] += d*u
                    acc[p+3,q] += e*u
            # Complex Horner evaluation in double precision. The grid
            # accumulation itself is single precision like the panel data.
            for q in range(b):
                u,v = 0.,0.
                z,t = x[i,q],y[i,q]
                for k in range(n-1,-1,-1):
                    u,v = u*z-v*t+acc[k,q],v*z+u*t
                real[i,j,q],imag[i,j,q] = u,v


def aperture(omega,position,shape,dirs,step,block=32):
    """Positive phase is a shorter acoustic path. Centre is common to faces."""
    if omega.max()*step>.34:
        raise ValueError('Refine the plane spacing')
    count = len(omega)
    g = (-count)%block
    data = np.pad(shape.astype('f',copy=False),((0,g),(0,0)))
    v = data.reshape(-1,block,len(position)).transpose(0,2,1).copy()
    ray = (position@dirs.T).T.copy()/step
    low = np.floor(ray.min(axis=1))-1
    rx = ray-low[:,None]
    ii = np.floor(rx).astype(np.int32)
    u = rx-ii
    a = 1.-u
    coeff = np.stack([a**3,4.-6.*u*u+3.*u**3,4.-6.*a*a+3.*a**3,u**3],axis=-1)
    coeff = (coeff/6.).astype('f')
    phase = np.pad(omega*step,(0,g)).reshape(-1,block)
    r = np.empty((len(phase),len(dirs),block))
    s = np.empty_like(r)
    project(v,phase,ii-1,coeff,int(ii.max())+3,r,s)
    def view(x):
        return x.transpose(0,2,1).reshape(-1,len(dirs))[:count]
    z = view(r)+1j*view(s)
    return z*np.exp(1j*omega[:,None]*step*low)/np.sinc(omega[:,None]*step/(2*np.pi))**4


def far(modes,unit,step=None):
    dirs = np.asarray(unit,dtype=float)
    centre = modes.xy.mean(axis=0)
    k = np.asarray(2*np.pi*modes.f/343.,float)
    if step is None:
        step = min(.005,.225/k.max())
    result = aperture(k,modes.xy-centre,modes.shape,dirs[:,:2],step)
    # Finite projected area of each soundboard cell.
    x,y = k[:,None]*modes.dx*dirs.T[:2,None,:]/(2*np.pi)
    result *= modes.dx**2*np.sinc(x)*np.sinc(y)
    if hasattr(modes,'front'):
        xyz = modes.top-np.r_[centre,.828]
        metal = (modes.iron*modes.area.astype('f')).astype('f')
        result += aperture(k,xyz,metal,dirs,step)
    return result
