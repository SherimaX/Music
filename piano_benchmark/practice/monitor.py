"""Per-key colour, release timing and pedal noise for the modal instrument."""
import numpy as np
import mechanism as me
from scipy import signal

RATE = sr = 48000


def require(ok, message):
    if not ok:
        raise ValueError(message)

def shelving(f, db, kind="high", q=0.707):
    w = 2 * np.pi * f / sr
    A = 10 ** (db / 40)
    c = np.cos(w)
    a = np.sin(w) / (2 * q)
    if kind == "high":
        b = [
            A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * a),
            -2 * A * ((A - 1) + (A + 1) * c),
            A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * a),
        ]
        d = [
            (A + 1) - (A - 1) * c + 2 * np.sqrt(A) * a,
            2 * ((A - 1) - (A + 1) * c),
            (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * a,
        ]
    elif kind == "low":
        b = [
            A * ((A + 1) - (A - 1) * c + 2 * np.sqrt(A) * a),
            2 * A * ((A - 1) - (A + 1) * c),
            A * ((A + 1) - (A - 1) * c - 2 * np.sqrt(A) * a),
        ]
        d = [
            (A + 1) + (A - 1) * c + 2 * np.sqrt(A) * a,
            -2 * ((A - 1) + (A + 1) * c),
            (A + 1) + (A - 1) * c - 2 * np.sqrt(A) * a,
        ]
    else:
        b = [1 + a * A, -2 * c, 1 - a * A]
        d = [1 + a / A, -2 * c, 1 - a / A]
    return np.array(b + d) / d[0]

def target(k, vel):
    # use a smooth dynamic reference and leave the measured changes in timbre intact
    curve = np.interp(
        vel,
        [24, 32, 40, 48, 56, 64, 76, 90, 105, 114, 122, 127],
        [-40.3, -37.2, -34.6, -32.1, -29.9, -27.7, -24.9, -21.8, -18.6, -16.8, -15.3, -14.3],
    )
    span = np.interp(
        k,
        [21, 26, 31, 40, 49, 57, 64, 71, 76, 81, 85, 88, 92, 96, 101, 106, 108],
        [1.6, 1.5, 1.15, 0.8, 0.1, 0, -0.05, -0.28, -0.65, -1.55, -1.4, -1.55, -2.6, -4.75, -6.2, -7.7, -8],
    )
    return curve + span

def blend(x,key,alignment):
    # Preserve a single real attack if adjacent transients disagree. On
    # most pitches use a continuous change of colour from one take to the next.
    phase,coherence=alignment
    x=np.clip(x,3.,15.)
    lo=x.astype(np.int32)
    mix=x-lo
    rho=coherence[key,lo]
    delta=phase[key,lo]
    mix=np.where(rho<.19,np.rint(mix),mix)
    # Gentle S curve around recorded velocities and exact power normalization.
    mix=mix*(.57+.43*mix*(3.-2.*mix))
    a=1.-mix
    norm=np.sqrt(np.maximum(.4,a*a+mix*mix+2.*rho*mix*a))
    p=-np.rint(mix*delta).astype(np.int32)
    return lo,a/norm,mix/norm,p,p+delta

def filters():
    a=signal.butter(2,26,fs=RATE,btype='highpass',output='sos')
    return np.ascontiguousarray(np.vstack([a,shelving(103,1.64,'low'),shelving(359,-1.7,'bell',.79),
                   shelving(1008,-.88,'bell',.87),shelving(2620,1.18),shelving(5340,1.31),
                   shelving(2970,-.37,'bell',.78)]),np.float64)

def params():
    k=np.arange(21,109)
    a=np.interp(k,[21,30,40,50,58,65,74,80,84,86,88,89,92,108],[.086,.071,.059,.052,.047,.045,.044,.052,.07,.1,.18,4,4,5])
    b=np.interp(k,[21,28,39,50,62,67,77,92,108],[-.54,-.52,-.74,-.55,-.22,-.01,0,-.15,-.4])
    return a,b

class Direct:
    def __init__(self, workers):
        self.workers = int(workers)
        if not 1 <= self.workers <= 64:
            raise ValueError("Expected 1 to 64 audio workers")
        self.n = self.capacity = 0
        self.damp, self.bias = params()

    def buffer(self, n, frames):
        require(1 <= n <= 65000 and 1 <= frames <= RATE * 2400, "Invalid hall length or event count")
        if frames > self.capacity:
            self.pcm = np.empty((frames, 2), np.float32)
            self.capacity = frames

    def notes(self,a,e,effort):
        require(e.ndim==2 and e.shape[1]==32 and np.isfinite(e).all(),'Corrupt mechanical event buffer.')
        k=e[:,me.KEY].astype(np.int32);cmd=e[:,me.CMD].astype(np.int32)
        require(((k>=21)&(k<=108)).all() and np.all(k==e[:,me.KEY]),'Piano range.')
        require((cmd>=-1).all() and (cmd<len(effort)).all(),'Unknown finger command.')
        require((e[:,me.OFF]>e[:,me.AT]).all() and (e[:,me.AT]>=0).all() and np.max(e[:,me.OFF])<=a.seconds+1.,'Invalid sounding gate.')
        rng=np.random.default_rng(61301)
        q=np.empty((len(e),17))
        q[:,0]=k
        lo,q[:,10],q[:,11],q[:,12],q[:,13]=blend(e[:,me.LAYER],k,self.bank.alignment)
        q[:,1]=lo
        q[:,2:4]=np.rint(e[:,[me.AT,me.OFF]]*RATE)
        q[:,4]=np.rint(np.minimum(20000.,e[:,me.NEXT])*RATE)
        q[:,5]=e[:,me.VEL]
        q[:,6]=np.where(cmd<0,0.,effort[cmd,me.COLOUR]) if len(effort) else 0.
        q[:,7]=e[:,me.RELEASE]
        q[:,8]=rng.normal(0.,.68,len(e))
        q[:,9]=np.where(e[:,me.AT]>e[:,me.AT].max()-5.2,1.34,1.)
        q[:,14]=target(k,q[:,5]);q[:,15]=self.damp[k-21];q[:,16]=self.bias[k-21]
        moves=np.empty((len(a.moves),3))
        if len(moves):
            time,kind,wt=a.moves.T
            require(np.isin(kind,[0.,1.]).all() and (wt>=0.).all() and (time>=0.).all() and np.max(time)<a.seconds+1.,'Invalid pedal motion.')
            moves[:,0]=np.rint(time*RATE)
            moves[:,1]=kind*2+((wt>.7)&(rng.random(len(time))<.6))
            vol=np.where(kind>0,-15.5,-10.)
            if np.max(time)>a.seconds-4.1:vol[-1]=-7.
            moves[:,2]=10.**((vol+rng.normal(0.,1.4,len(time)))*.05)*wt**1.8
        require(np.isfinite(q).all() and np.isfinite(moves).all() and np.min(q[:,4])>=0 and np.min(q[:,7])>=0. and np.max(q[:,7])<=1.1,'Unexpected sample control.')
        return q,moves
