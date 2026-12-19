"""Reciprocal hammer, string, plate and damper calculation.

Work on a single 1 ms timeline. At every step the plate acts on each
member of each unison before the next impact. The per-key force buffers
are bounded by the chunk duration, not by the length of the piece.
"""
import numpy as np
from numba import njit,typed
from types import SimpleNamespace

import common_plate as plate
import coherent_key as key
import wires
import piano


@njit(fastmath=True,cache=True)
def exchange(z,awake,storage,block,table,coords,C,pre,post):
    awake[:]=0
    for u in range(len(block)-1):
        first,offset,lower=block[u]
        last,upper=block[u+1,0],block[u+1,2]
        n=2*(last-first)
        size=n+(upper-lower)
        peak=0.
        for i in range(first,last):
            k,j,nw=table[i]
            j0=2*(i-first)
            for a in range(2):
                w=0.j
                for m in range(nw):
                    w+=z[a,k,m,j]
                v=w*coords[i,0]
                pre[j0+a]=v
                peak=max(peak,abs(v.real)+abs(v.imag))
        for i in range(lower,upper):
            v=storage[i]
            pre[n+i-lower]=v
            peak=max(peak,abs(v.real)+abs(v.imag))
        # Avoid subnormals in an empty band. These are normalised square
        # roots of joules, not an audio threshold or a pedal cutoff.
        if peak<1.e-24:
            for i in range(lower,upper):storage[i]=0.j
            continue
        for a in range(size):
            re=0.
            im=0.
            row=offset+a*size
            for b in range(size):
                c=C[row+b]
                v=pre[b]
                re+=c.real*v.real-c.imag*v.imag
                im+=c.real*v.imag+c.imag*v.real
            post[a]=complex(re,im)
        for i in range(lower,upper):
            storage[i]=post[n+i-lower]
        for i in range(first,last):
            k,j,nw=table[i]
            j0=2*(i-first)
            strength=0.
            for a in range(2):
                delta=(post[j0+a]-pre[j0+a])*coords[i,1]
                strength=max(strength,abs(delta.real)+abs(delta.imag))
                for m in range(nw):z[a,k,m,j]+=delta
            if strength>1.e-15:
                awake[k]=max(awake[k],j+1)
            else:
                # Do not resurrect a dormant partial months later.
                for a in range(2):
                    for m in range(nw):
                        w=z[a,k,m,j]
                        if abs(w.real)+abs(w.imag)<2.e-15:z[a,k,m,j]=0.j


@njit(fastmath=True,cache=True,nogil=True)
def steps(start,end,packets,z,awake,storage,block,table,coords,C,pre,post):
    for b in range(start,end):
        for q in range(len(packets)):
            key.approach(b,packets[q])
        if len(block)>1:
            exchange(z,awake,storage,block,table,coords,C,pre,post)
        for q in range(len(packets)):
            key.depart(b,packets[q])


def setup(engine,voice,notes,pedal,controls,cfg=plate.Settings(),soft=None,chunk=4096,
          keys=tuple(range(21,109)),moving_start=True,*,prepared=None,native=False):
    keys=tuple(sorted(set(keys)))
    if any(not 21<=k<=108 for k in keys):raise ValueError('Keyboard range')
    if not (0<len(pedal) and np.isfinite(pedal).all() and np.min(pedal)>=0 and np.max(pedal)<=1):
        raise ValueError('Invalid pedal')
    if controls is not None:
        t,d=controls
        if d.shape!=(len(t),88) or np.any(np.diff(t)<=0):raise ValueError('Key travel clock')
    g=dict(piano.groups(notes,False))
    if not set(g).issubset(keys):raise ValueError('Missing courses')
    chunk=min(len(pedal),int(chunk))
    if not 0<chunk<=12000:raise ValueError('Set 1..12000 ms block')
    # Strided storage gives one compiled array layout for all unison sizes.
    z=np.zeros((2,88,3,448),complex)[:,:,:,::2]
    awake=np.zeros(88,np.int64)
    if cfg is not None:
        if prepared is None:
            mask,op,stats=plate.prepare(engine.board,voice,cfg,keys)
        else:
            mask,op,stats=prepared.operator(engine,voice,cfg,keys)
    else:
        mask=np.zeros((88,224),bool)
        stats=dict(max_dim=1,poles=0,participating=0)
        op=(np.zeros((1,3),np.int64),np.empty((0,3),np.int64),np.empty((0,2)),np.empty(0,complex))
    storage=np.zeros(stats['poles'],complex)
    scratch=np.zeros(stats['max_dim'],complex)
    all_keys=[]
    packets=typed.List()
    for k in keys:
        i=k-21
        handle=key.course(k,g.get(k,[]),pedal,voice,None if controls is None else (t,d[:,i]),engine.board.mobility,
                 z[0,i],z[1,i],mask[i],awake[i:i+1],np.zeros((4,48*(chunk+1))),soft=soft,moving_start=moving_start,native=native)
        all_keys.append(handle)
        packets.append(handle.packet)
    solve=(packets,z,awake,storage,*op,scratch,np.empty_like(scratch))
    return SimpleNamespace(solve=solve,courses=all_keys,ms=len(pedal),chunk=chunk,spec=stats,
        z=z,storage=storage,voice=voice,engine=engine,clock=0)


def blocks(take):
    if take.clock:raise ValueError('This performance already started')
    for a in range(0,take.ms,take.chunk):
        end=min(take.ms,a+take.chunk)
        steps(a,end,*take.solve)
        take.clock=end
        yield a,end
        for q in take.courses:q.ports.fill(0.)


def impulse(q):
    """Check the time integral of the contact force against all wires."""
    v=q.forces/48000.
    if np.min(v,initial=0.)<0. or not np.isfinite(v).all():
        raise ArithmeticError('Invalid normal impulse')
    np.testing.assert_allclose(v.sum(1),q.stats[:,3],rtol=2.e-7,atol=1.e-10)
    np.testing.assert_allclose(v.sum(1),q.loads.sum(1),rtol=2.e-7,atol=1.e-10)
    return v


def total(take):
    """Total energy in resolved wire coordinates and shared plate states.
    Internal hinge, local board memory and longitudinal modes are excluded.
    """
    members,scale,_=wires.regulated(take.voice)
    E=[]
    for q in take.courses:
        L,_,mu,*_=scale[members[q.key][0]['member']]
        E.append(float(mu*L*.25*np.sum(abs(take.z[:,q.key-21])**2)))
    return np.asarray(E),float(.5*np.sum(abs(take.storage)**2))
