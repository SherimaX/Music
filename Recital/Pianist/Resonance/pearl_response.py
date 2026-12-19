"""Identify a single smooth sensitivity per course on the installed scale.
Only trial forces and scalars survive. No pre-rendered notes in the model.
"""
import numpy as np
from scipy import signal
FS=48000
LEVELS=np.arange(3,16)
SPEED=2.**((8.2*(LEVELS-.42)+1.-51.8)/29.85)

def calibration(folder):
    energy=np.zeros((88,13))
    for k in range(21,109):
        with np.load(folder/f'Key-{k:03d}.npz')as a:
            for i,j in enumerate(LEVELS):
                energy[k-21,i]=np.std(a['s'+str(j)][:12000],dtype=float)
    return energy

# Same register scale for foreground and the body.
def target(k,velocity):
    shape=np.interp(velocity,[24,32,40,48,56,64,76,90,105,114,122,127],
               [-40.3,-37.2,-34.6,-32.1,-29.9,-27.7,-24.9,-21.8,-18.6,-16.8,-15.3,-14.3])
    return shape+np.interp(k,[21,26,31,40,49,57,64,71,76,81,85,88,92,96,101,106,108],
                 [1.6,1.5,1.15,.8,.1,0,-.05,-.28,-.65,-1.55,-1.4,-1.55,-2.6,-4.75,-6.2,-7.7,-8])
def sensitivity(energy):
    db=target(np.arange(21,109)[:,None],8.2*(LEVELS-.42)+1.)-20.*np.log10(energy)
    g=np.median(db[:,2:10],axis=1)
    return 10**(g/20.)

def share(k,tilt=0.):
    ratio=np.interp(k,[21,24,26,27,28,29,31,33,35,38,39,40,41,42,44,49,55,65,78,90,97,108],
        [.16,.42,.65,1.05,.62,.52,.83,.73,.88,.98,1.06,.8,.45,.36,.4,.41,.37,.285,.275,.225,.208,.198])
    return ratio*(1.+tilt*np.clip((k-33.)/18.,0.,1.))

def focus(k):
    root=440.*2.**((k-69)/12.)
    return max(126.,root*np.interp(k,[21,33,42,52,64,77,88,98,108],[1.65,1.65,1.88,2.21,2.46,2.48,2.32,2.19,2.07]))
def band(y,k):
    # A unidirectional port, including its group delay. No pre-echo.
    sos=signal.butter(4,focus(k),fs=FS,output='sos').astype(np.float32)
    return signal.sosfilt(sos,y,axis=0)
def radiation(folder,keys,energy,frames):
    slopes=sensitivity(energy)
    bands=np.zeros((4,frames,2),np.float32)
    for k in sorted(keys):
        y=np.load(folder/f'Radiation-{k}.npy',mmap_mode='r')[:frames]
        z=band(y,k)
        g=float(slopes[k-21]*share(k))
        f=float(np.clip((k-33.)/18.,0.,1.))
        bands[0]+=z*(g*(1.-f))
        bands[1]+=z*(g*f)
        bands[2]+=y*float(slopes[k-21])
        bands[3]+=z*float(slopes[k-21])
    return bands
