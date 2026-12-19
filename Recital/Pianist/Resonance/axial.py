"""Leading-order geometric nonlinearity of a stretched string.

For slope sum b_n cos(n*pi*x/L), the extra strain is half its square.
The spatial mean produces a tension change. Higher spatial coefficients
drive axial modes. At the bridge each has alternating sign. Use only
transverse modes below 8 kHz so quadratic products remain below Nyquist.
"""
import os
import math
import numpy as np
from numba import njit
import standard

SR = 48000
BLOCK = 48


def axial_modes(wires,row,freq,enabled,loss,terms=36):
    L,_,mu,f,T,B = row
    d = wires[0]['steel_mm']*.001
    EA = standard.STEEL_E*np.pi*d*d/4
    fundamental = np.sqrt(EA/mu)/(2*L)
    n = np.arange(1,len(freq)+1)
    # Retain the dominant inner bands for the short nonlinear response.
    if terms<2 or terms>224 or int(terms)!=terms:
        raise ValueError('Check transverse terms in the quadratic strain')
    terms = min(int(terms),int((freq<8100).sum())) if enabled else 0
    # From total vertical bridge force of a unison to average modal slope.
    slope = (-1.)**(n[:terms]+1)/(T*(1+B*n[:terms]**2)*len(wires))
    f_axial = np.arange(1,6)*fundamental
    f_axial = f_axial[f_axial<10000.]
    # Prewarped s(s+2*a)/(s^2+2*a*s+w^2), no static axial correction.
    r = np.tan(np.pi*f_axial/SR)
    alpha = np.pi*f_axial*loss+24.
    z = 2*alpha/(2*np.pi*f_axial)*r
    den = 1+r*r+z
    sos = np.stack([(1+z)/den,-2/den,(1-z)/den,
                    2*(r*r-1)/den,(1+r*r-z)/den],axis=1)
    return slope,EA*len(wires),sos


@njit(fastmath=True,cache=bool(os.environ.get("NUMBA_CACHE_DIR")))
def vibrate(x,eq,state,result,start,stiffness):
    n = x.shape[0]
    for j in range(n):
        for i in range(BLOCK):
            result[start+i] += (.25*stiffness)*x[j,i]*x[j,i]
    for m in range(1,len(eq)+1):
        if m>=n:
            break
        strain = np.zeros(BLOCK)
        # spatial sum and difference terms, both polarisations reduced
        # here to the coherent transverse component of the course.
        for j in range(n-m):
            for i in range(BLOCK):
                strain[i] += .5*x[j,i]*x[j+m,i]
        for j in range(m-1):
            for i in range(BLOCK):
                strain[i] += .25*x[j,i]*x[m-2-j,i]
        s0,s1 = state[m-1]
        c = eq[m-1]
        b = -stiffness if m%2 else stiffness
        for i in range(BLOCK):
            out = c[0]*strain[i]+s0
            s0 = c[1]*strain[i]-c[3]*out+s1
            s1 = c[2]*strain[i]-c[4]*out
            result[start+i] += b*out
        state[m-1,0],state[m-1,1] = s0,s1
