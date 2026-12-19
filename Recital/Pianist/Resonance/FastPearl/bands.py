"""Parallelise a reciprocal plate pass only for disjoint modal coordinates.
Keep each row and its summation in shared_piano.exchange. A coupled band
is indivisible. The union of awake indices is a max over integer indices.
"""
import numpy as np
from numba import njit,prange
from coupled import queue
import shared_piano as phys
import coherent_key as key

def layout(core,threads):
    _,z,awake,storage,block,table,_,C,pre,post=core.solve
    if len(block)<threads+1:raise ValueError('Too few disjoint bands')
    if np.any(np.diff(block[:,0])<0) or np.any(np.diff(block[:,2])<0):
        raise ValueError('Check ownership of coordinates')
    if len(set(map(tuple,table[:,:2])))!=len(table):
        raise ValueError('Shared modal rows cannot be scheduled separately')
    # Balance by dense matrix totals with small additional cost per row.
    dims=np.diff(block[:,0])*2+np.diff(block[:,2])
    if not np.array_equal(np.diff(block[:,1]),dims*dims):
        raise ValueError('Check matrix offsets')
    cost=np.r_[0,np.cumsum(dims*(dims+18))]
    edges=np.searchsorted(cost,np.linspace(0,cost[-1],threads+1))
    if (np.diff(edges)<1).any():raise ValueError('Unbalanced bands')
    local=np.zeros((threads,len(awake)),awake.dtype)
    work=np.empty((threads,2,len(pre)),pre.dtype)
    return queue(core,threads),edges,local,work

@njit(nogil=True,cache=True,fastmath=True,parallel=True)
def weave(begin,end,order,edges,local,work,packets,z,awake,storage,block,table,coords,C,pre,post):
    if begin>=end:return
    for k in range(len(packets)):key.approach(begin,packets[k])
    for b in range(begin,end-1):
        for u in prange(len(local)):
            phys.exchange(z,local[u],storage,block[edges[u]:edges[u+1]+1],table,coords,C,work[u,0],work[u,1])
        for i in range(len(awake)):
            high=0
            for u in range(len(local)):
                high=max(high,local[u,i])
            awake[i]=high
        for j in prange(len(order)):
            packet=packets[order[j]]
            key.depart(b,packet)
            key.approach(b+1,packet)
    phys.exchange(z,awake,storage,block,table,coords,C,pre,post)
    for k in range(len(packets)):key.depart(end-1,packets[k])
