"""Keep the exact 1 ms reciprocal plate step, parallelise only disjoint work.
Every course owns a private packet, port history and pair of string rows.
In the gap between two exchanges, the end of b and beginning of b+1 for
one course can be calculated together without consulting the other keys.
"""
import numpy as np
from numba import njit,prange
import shared_piano as physical
import coherent_key as key

@njit(nogil=True,cache=True,fastmath=True,parallel=True)
def interleave(begin,end,order,packets,z,awake,storage,block,table,coords,C,pre,post):
    if begin>=end:return
    for k in range(len(packets)):
        key.approach(begin,packets[k])
    for b in range(begin,end-1):
        if len(block)>1:
            physical.exchange(z,awake,storage,block,table,coords,C,pre,post)
        # One barrier per step. All bridge and local memories are retained.
        for ii in prange(len(order)):
            k=order[ii]
            packet=packets[k]
            key.depart(b,packet)
            key.approach(b+1,packet)
    if len(block)>1:
        physical.exchange(z,awake,storage,block,table,coords,C,pre,post)
    for k in range(len(packets)):
        key.depart(end-1,packets[k])

def queue(core,n):
    # Static serpentine distribution. Spread the many partials of the
    # lower register and the work of sustaining dampers across workers.
    seq=sorted(range(len(core.courses)),key=lambda k:-core.courses[k].full*core.courses[k].count)
    groups=[[] for _ in range(n)]
    for i,k in enumerate(seq):
        groups[(i%n if (i//n)%2==0 else n-i%n-1)].append(k)
    out=np.array([i for g in groups for i in g],dtype=np.int64)
    assert np.array_equal(np.sort(out),np.arange(len(core.courses)))
    return out
