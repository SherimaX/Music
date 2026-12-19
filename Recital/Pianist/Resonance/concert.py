"""Concert routing shared between the score player and continuous contact port."""
from pathlib import Path
import os
import sys

LIB = Path(__file__).resolve().parent
ROOT = LIB.parents[2]
CACHE = ROOT / "output" / "cache"
PIANO = Path(os.environ.get("PEARL_MODEL", ROOT / "instruments" / "Pearl88.piano.npz")).expanduser()
TEAM = int(os.environ.get("PEARL_TEAM", "4"))
if not 1 <= TEAM <= 64:
    raise ValueError("PEARL_TEAM must be between 1 and 64")
for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", str(TEAM))
sys.path.insert(0, str(LIB.parent))
import numpy as np
import mechanism as M
import actions as P
from actions import Pedals
from listeningroom import placement as seat, POSITIONS, CURVES
import pearl_concert as engine
from selective_rail import supports
C = sys.modules[__name__]
MS = 1000

ID='a0be208b938e712e2e8be74ea8d4ab8b0a145aa4d895bf61de40a00d3e2d8879'

def start():
    engine.runtime(CACHE)
    import numba
    from numba.np.ufunc.parallel import NUM_THREADS
    if not PIANO.is_file():
        raise FileNotFoundError(f"{PIANO} is missing. Run python get_instrument.py first.")
    grand=engine.Concert.read(PIANO)
    if grand.identity != ID:
        raise ValueError("Unexpected Pearl 88 installation")
    sys.path.insert(0,str(LIB/'FastPearl'))
    import pipelined_mics
    os.environ['NUMBA_NUM_THREADS']=str(NUM_THREADS)
    numba.set_num_threads(min(TEAM,NUM_THREADS))
    print('Recital Pearl 88',grand.identity[:12],len(grand.model.poles),'poles',numba.get_num_threads(),'workers',flush=True)
    return grand

def ease(t):
    t=np.clip(t,0.,1.)
    return (3.-2.*t)*t*t

def keystrokes(x):
    # A scalar action through escapement, aftertouch and independent return.
    e=x.e.copy()
    f=x.eff.copy()
    t=x.t
    travel=np.zeros((len(t),88),'f')
    presses=getattr(x,'presses',{})
    free={}
    for j in reversed(range(len(e))):
        r=x.r[j]
        v=e[j]
        key=r.key
        on,at,off=v[[M.ON,M.AT,M.OFF]]
        speed=v[M.SPEED]
        esc=at-.0039/(speed+np.sqrt(speed**2+2*9.81*.00195))
        up=min(off+.074-.033*r.gate,free.get(key,1e6)+.004)
        # In rapid repeats the double escapement lets the action reset partway.
        if up-off<.037:up=off+.037
        a=max(0,int(on*MS)-1)
        b=min(len(t),int(up*MS)+2)
        z=t[a:b]
        if j in presses:
            s=presses[j]
            # The three-pedal action uses 10 mm as one unit of key motion.
            act=.1*np.interp(z-on,s.path_s,s.depth_mm)
        else:
            down=np.clip((z-on)/(esc-on),0.,1.)
            act=.835*down*(r.touch+(1.-r.touch)*down)
        act=act+.148*ease((z-esc)/(.011+max(0,55-r.velocity)*.00019))
        k=travel[a:b,key-21]
        np.maximum(k,act*ease((up-z)/(up-off)),out=k)
        free[key]=on
        v[[M.SIDE,M.DIGIT,M.DEPTH,M.DEEP,M.ESC,M.LIFT,M.UP,M.GROUP]]=[
            r.hand,r.finger,8.35,9.83,esc,off,up,r.group]
        f[j,[M.ARM,M.ID_F,M.START,M.GOAL,M.FREE,M.INTENT,M.TOUCH,M.LIFT_RATE]]=[
            r.hand,r.finger,on,at,off,r.velocity,r.touch,r.gate]
    return e,f,travel
