"""Listening positions. Change only microphone weights and response.
Dry, action and the live bridge field come from one real-time sequence of keys.
No detector follows the score. No level-dependent or time-varying controls.
"""
from dataclasses import replace,asdict
import numpy as np
from scipy.signal import sosfilt
SR=48000
POSITIONS={
    'apron':(-15.95,-13.65,.0265,.0205,(.53,.545,.513,.451,.346,.325,.35,.40,.45)),
    'maple':(-16.1,-14.1,.026,.02,(.49,.49,.48,.446,.344,.321,.342,.39,.45)),
    'seventh':(-12.5,-8.08,.032,.037,(1.08,1.07,.99,.62,.37,.32,.33,.4,.45)),
    'front':(-15.5,-13.2,.028,.021,(.57,.59,.56,.46,.35,.33,.36,.41,.45)),
    'rise':(-15.5,-13.2,.028,.021,(.57,.59,.56,.46,.35,.33,.36,.41,.45)),
    'arch':(-13.9,-11.8,.026,.026,(.54,.57,.53,.48,.35,.32,.35,.39,.44)),
    'stage':(-17.6,-15.5,.024,.017,(.42,.44,.41,.407,.322,.326,.33,.4,.45)),
}
def seat(grand,name):
    early,late,side,far,g=POSITIONS[name]
    return replace(grand.voice,near_db=early,far_db=late,local=side,far=far,stations=g)

# Low shelf, bell and high shelf sections described by frequency, dB and Q.
# H and L have unit shelf slope.
CURVES={
    'apron':(('L',117,-3.78),('P',191,-1.12,1.07),('P',2360,-1.15,1.02),('H',3690,8.28)),
    'maple':(('L',117,-4.23),('P',193,-1.06,1.15),('H',3540,8.64)),
    'seventh':(), 'front':(),
    'rise':(('L',119,-3.1),('P',189,-.84,.95),('H',3480,6.3)),
    'arch':(('P',87,-4.2,1.37),('P',197,-1.03,1.18),('H',3670,8.92)),
    'stage':(('L',115,-4.9),('P',247,-.71,.98),('H',3340,10.5)),
}
def shape(items):
    sos=[]
    for kind,f,g,*qs in items:
        a=10.**(g/40.)
        omega=2*np.pi*f/SR
        c,s=np.cos(omega),np.sin(omega)
        if kind=='P':
            alpha=s/(2*qs[0])
            z=[1+alpha*a,-2*c,1-alpha*a,1+alpha/a,-2*c,1-alpha/a]
        else:
            u,v,h=a+1,a-1,s*np.sqrt(2*a)
            if kind=='H':
                z=[a*(u+v*c+h),-2*a*(v+u*c),a*(u+v*c-h),
                   u-v*c+h,2*(v-u*c),u-v*c-h]
            elif kind=='L':
                z=[a*(u-v*c+h),2*a*(v-u*c),a*(u-v*c-h),
                   u+v*c+h,-2*(v+u*c),u+v*c-h]
            else:raise ValueError(kind)
        sos.append(np.array(z)/z[3])
    return np.array(sos)
def response(y,name):
    if not CURVES[name]:return y
    sos=shape(CURVES[name])
    out=np.empty_like(y)
    zi=np.zeros((len(sos),2,y.shape[1]))
    for start in range(0,len(y),240000):
        block=y[start:start+240000]
        w,zi=sosfilt(sos,block,axis=0,zi=zi)
        out[start:start+len(w)]=w
    return out
