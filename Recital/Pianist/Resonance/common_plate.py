"""Shared plate modes for neighbouring frequencies, in energy coordinates.

Each course contributes two coherent velocities plus the individual
unisons. Only the coherent pair exchanges work with the bridge. A retained
structural resonance in a frequency band has ONE state for all its inputs.
The unresolved part uses a positive real two-port matrix. An isolated band
cannot gain energy. Time between communication points is one millisecond.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import linalg
from numba import njit

import wires
import bridge_return


@dataclass(frozen=True)
class Settings:
    residual: float=.55
    resolution: float=1.2
    ceiling: float=5000.
    modes: int=48
    memory: bool=True


def bands(f,cfg):
    """Split at a local gap. Keep close partials together at band edges."""
    seq=np.argsort(f,kind='stable')
    i=0
    while i<len(seq):
        j=i+1
        lo=f[seq[i]]
        width=cfg.resolution*min(23.,3.25+.009*lo)
        while j<len(seq) and f[seq[j]]-lo<width:
            j+=1
        if j<len(seq) and j>i+1:
            # Avoid placing the cut through a very close pair.
            candidates=seq[i:j+1]
            dist=np.diff(f[candidates])
            u=np.minimum(1.,(f[candidates[1:]]-lo)/width)
            cut=np.argmax(dist*(.10+.9*u**2))
            if dist[-1]<max(.52,.28*width) and dist[cut]>max(.8,2.*dist[-1]):
                j=i+1+int(cut)
        if j>i+1:yield seq[i:j]
        i=j


def sqrt_psd(x,invert=False):
    d,q=np.linalg.eigh(x.real)
    if d.min()<-1.e-8:raise ArithmeticError('Non-passive load')
    s=np.sqrt(np.maximum(d,0.))
    if invert:
        floor=max(1.e-17,float(s.max())*1.e-7)
        s=np.divide(1.,s,out=np.zeros_like(s),where=(s>floor))
    return (q*s)@q.T


def port_table(board,voice,cfg,keys):
    import math
    ww,row,_=wires.regulated(voice)
    t=[]
    for key in keys:
        count=len(ww[key])
        length,_,mu,pitch,*_=row[ww[key][0]['member']]
        args,all_hz=wires.modes(key,voice,board.mobility)
        n=min(int(np.searchsorted(all_hz,cfg.ceiling)),int(cfg.modes))
        if not n:continue
        f,y,_=wires.partials(key,voice,np.arange(1,n+1))
        # The original air/termination calculation may depend on the
        # number of retained roots. Keep exactly the solver's frequencies.
        hz=all_hz[:n]
        if not np.allclose(f,hz,rtol=1.e-8):
            raise ValueError('Changed wire roots')
        front=args[-1][:n]
        Y=board.two_axes(key,hz,front)
        rate=count*y*wires.coupling_gain(pitch,hz,voice)
        mass=.5*mu*length
        scale=np.sqrt(mass/count)
        for j,fr in enumerate(hz):
            poles=int(voice.feedback[0]) if j<len(args[-2]) else 0
            t.append((key-21,j,fr,count,scale,front[j],rate[j],Y[:,j],poles))
    return t


def operator(board,voice,cfg,rows):
    """Exponentiate the free, reactive and dissipative parts as one system.

    The string solver has already rotated by its own carrier frequency
    before entry. Remove that phase on the input to this band, restoring
    the centre at output. Internal unison detunings remain in the solver.
    """
    n=len(rows)
    hz=np.array([v[2]for v in rows])
    centre=float(hz.mean())
    w0=2.*np.pi*centre
    alpha=board.alpha
    wr=np.sqrt((2.*np.pi*board.f)**2-alpha**2)
    lever=voice.roll
    shape=[]
    loads=[]
    columns=[]
    for ix,(k,j,f,count,scale,front,rate,Y,num) in enumerate(rows):
        sign=(-1.)**j
        panel=sign*np.stack([board.shape[k]+front*board.front_shape[k],lever*board.side_shape[k]])
        shape.append(panel)
        if num:
            A,R,frac=bridge_return.mode(board,k+21,f,front,lever,rate,Y,num)
            # Identify the same local structural modes as the one-key solver.
            delta=wr-2.*np.pi*f
            rank=np.sum(panel**2,axis=0)*rate/(2.*board.mass)/(alpha**2+delta**2)
            rank[abs(delta)>2.*np.pi*350.]=0.
            addr=np.argpartition(-rank,num-1)[:num]
            addr=addr[np.argsort(-rank[addr])]
            loads.append(-A[:2,:2])
            for m,i in enumerate(addr):
                if not rank[i]:continue
                assert abs(A[2+m,2+m].imag-delta[i])<1.e-6
                tag=(int(i),-1 if cfg.memory else ix)
                columns.append((ix,tag,sign*A[2+m,:2].real))
        else:
            a,b,d=rate*Y
            loads.append(np.array([[a,lever*b],[lever*b,lever*lever*d]]))
    destinations={i:a+2*n for a,i in enumerate(sorted(set(z[1]for z in columns)))}
    size=2*n+len(destinations)
    A=np.zeros((size,size),complex)
    for (pole,private),j in destinations.items():
        A[j,j]=-alpha[pole]+1j*(wr[pole]-w0)
    for ix,i,v in columns:
        j=destinations[i]
        A[j,2*ix:2*ix+2]=v
        A[2*ix:2*ix+2,j]=-v
    # Shared frequency-local loss. Congruence preserves positive
    # semidefiniteness. Each string retains its own driving-point loss.
    P=np.vstack(shape)
    w=1j*w0
    mob=w/(w*w+2*w*alpha+(2*np.pi*board.f)**2)/board.mass
    if destinations:
        # The slow coordinates have their own ports.
        mob[np.array([j for j,_ in destinations],int)]=0.
    # Only the dissipative part of the unresolved transfer is shared.
    # Detuning is included explicitly in the retained states above.
    Y=(P*mob.real)@P.T
    T=np.zeros_like(Y)
    for i,m in enumerate(loads):
        s=slice(2*i,2*i+2)
        T[s,s]=sqrt_psd(m.real)@sqrt_psd(Y[s,s],True)
    scatter=cfg.residual*(T@Y@T.T)
    A[:2*n,:2*n]=-scatter
    for i,m in enumerate(loads):
        s=slice(2*i,2*i+2)
        A[s,s]=-m+2j*np.pi*(hz[i]-centre)*np.eye(2)
    if np.linalg.eigvalsh((A+A.conj().T)/2.)[-1]>1.e-7:
        raise ArithmeticError('Active bridge band')
    dt=.001
    U=linalg.expm(A*dt)
    U[:,:2*n]*=np.repeat(np.exp(2j*np.pi*(centre-hz)*dt),2)
    U[:,2*n:]*=np.exp(1j*w0*dt)
    sn=float(np.linalg.norm(U,ord=2))
    if sn>1.+1.e-9:
        raise ArithmeticError('Spurious work')
    return U,sn


@lru_cache(maxsize=3)
def prepare(board,voice,cfg,keys=tuple(range(21,109))):
    if (not 0.<=cfg.residual<=1. or not .1<=cfg.resolution<=2.
        or not 0<cfg.modes<=160 or not 200.<cfg.ceiling<16000. or not voice.roll):
        raise ValueError('Unsupported shared bridge')
    tab=port_table(board,voice,cfg,keys)
    f=np.array([v[2]for v in tab])
    out=[]
    params=[]
    external=np.zeros((88,224),bool)
    blocks=[(0,0,0)]
    norms=[]
    for ids in bands(f,cfg):
        rows=[tab[i]for i in ids]
        U,norm=operator(board,voice,cfg,rows)
        norms.append(norm)
        for k,j,_,count,s,*_ in rows:
            external[k,j]=True
            params.append((k,j,count,s,1./(s*count)))
        p,q,r=blocks[-1]
        out.append(U.ravel())
        blocks.append((p+len(ids),q+U.size,r+len(U)-2*len(ids)))
    if not out:raise ValueError('No interaction between requested notes')
    params=np.asarray(params,float)
    stats=dict(bands=len(out),partials=len(params),poles=blocks[-1][2],coefficients=blocks[-1][1],
        max_dim=max(round(np.sqrt(len(u)))for u in out),operator_norm=max(norms),
        participating=int(external.any(axis=1).sum()))
    return external,(np.array(blocks,np.int64),params[:,:3].astype(np.int64),
                     np.ascontiguousarray(params[:,3:]),np.concatenate(out)),stats
