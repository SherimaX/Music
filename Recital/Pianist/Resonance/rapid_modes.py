"""Time-domain hammer contact and fast propagation of free damped modes.

A mode has frequency [Hz], decay [1/s], two real-pressure coefficients
for each of the two state components. The impulse history is in N s.
The summed response is evaluated at the project rate. No recorded audio
is loaded. See direct() for the simple reference recurrence.
"""
import numpy as np
from numba import njit
from scipy import fft

FS = 48000


@njit(cache=True,fastmath=True,nogil=True)
def contact(modes,force,crop):
    # Integrate the entire impact. Continue every oscillator from its actual
    # state at separation, including the phase of any secondary contacts.
    size=len(force)-1-crop
    prefix=np.zeros((size,2))
    state=np.empty((len(modes),4))
    for i in range(len(modes)):
        w=2*np.pi*modes[i,0]/FS
        a=modes[i,1]/FS
        p=np.exp(-a)*np.cos(w)
        q=np.exp(-a)*np.sin(w)
        u=0.; v=0.
        left=modes[i,2];right=modes[i,3]
        sl=modes[i,4];sr=modes[i,5]
        for j in range(len(force)):
            u,v=p*u-q*v+force[j],p*v+q*u
            if j>=crop and j<len(force)-1:
                prefix[j-crop,0]+=left*u+sl*v
                prefix[j-crop,1]+=right*u+sr*v
        state[i,0]=left*u+sl*v
        state[i,1]=right*u+sr*v
        state[i,2]=sl*u-left*v
        state[i,3]=sr*u-right*v
    return prefix,state


@njit(cache=True)
def direct(modes,n,force,crop):
    """Unaccelerated check, independent of the separation algebra and FFT."""
    y=np.zeros((n,2))
    for i in range(len(modes)):
        z=np.exp(complex(-modes[i,1],2*np.pi*modes[i,0])/FS)
        a=0.j
        for j in range(n+crop):
            a=a*z+(force[j] if j<len(force) else 0.)
            if j>=crop:
                y[j-crop,0]+=modes[i,2]*a.real+modes[i,4]*a.imag
                y[j-crop,1]+=modes[i,3]*a.real+modes[i,5]*a.imag
    return y


@njit(cache=True,fastmath=True,nogil=True)
def scatter(modes,state,start,width,oversampling=2,tau=1.64,radius=17):
    """Spread complex angular frequencies onto a Fourier grid.

    The Fourier transform of the normalized Gaussian exp(-x^2/(4*tau))
    multiplies by exp(-tau*theta^2). Only |theta|<=pi/oversampling is
    used. At the default width the nearest periodic image there is below
    exp(-2*pi^2*tau) for an undamped mode. Blocks double in size so that
    very fast decays never require ill-conditioned complex frequencies.
    """
    size=oversampling*width
    z=np.zeros((2,size//2+1),np.complex128)
    midpoint=start+width//2
    normal=.5/np.sqrt(4*np.pi*tau)
    for i in range(len(modes)):
        rate=modes[i,1]/FS
        if rate*start>35.:continue
        freq=modes[i,0]/FS
        real=size*freq
        imag=size*rate/(2*np.pi)
        centre=int(np.rint(real))
        p=-rate*midpoint+imag**2/(4*tau)
        amplitude=np.exp(p)*normal
        phase=2*np.pi*midpoint*freq
        step=imag/(2*tau)
        ang=phase+step*(centre-real)
        g=complex(np.cos(ang),np.sin(ang))*amplitude
        up=complex(np.cos(step),np.sin(step))
        # Walk in both directions from the peak of the Gaussian.
        for sg in (-1,1):
            base=g
            advance=up if sg==1 else np.conj(up)
            for u in range(radius+1):
                if u==0 and sg==1:
                    base*=advance
                    continue
                k=centre+sg*u
                val=base*np.exp(-((real-k)**2)/(4*tau))
                base*=advance
                j=k
                if j<0:j=-j
                if j>size//2:j=size-j
                for h in (0,1):
                    v=val*complex(state[i,h],-state[i,h+2])
                    if k==0 or k==size//2:z[h,j]+=2*v.real
                    elif k<0 or k>size//2:z[h,j]+=np.conj(v)
                    else:z[h,j]+=v
    return z


def render(modes,n,force,crop,cap=16384,start_size=96):
    """Duhamel sum at contact followed by an accelerated free response."""
    prefix,state=contact(modes,force,crop)
    y=np.empty((n,2),np.float64)
    y[:len(prefix)]=prefix
    rest=y[len(prefix):].T
    start=0
    while start<rest.shape[1]:
        width=min(cap,max(start,start_size))
        width=min(width,fft.next_fast_len(((rest.shape[1]-start+1)//2)*2,real=True))
        if width%2:width+=1
        width=max(64,width)
        nfft=2*width
        cut=width//2
        spectrum=scatter(modes,state,start,width)
        w=fft.irfft(spectrum,norm="forward",axis=1)
        weighted=np.hstack((w[:,-cut:],w[:,:cut]))
        weighted*=np.exp(1.64*((np.pi/width)*np.arange(-cut,cut))**2)
        count=min(width,rest.shape[1]-start)
        rest[:,start:start+count]=weighted[:,:count]
        start+=count
    return y
