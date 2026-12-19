"""Accumulate reciprocal modal bridge and termination admittances in place."""
import os
import numpy as np
from numba import njit

@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")))
def moments(freq,poles,alpha,weights):
    """Reciprocal plate and support response in a single modal sum.

    For s = i w the scalar mode is s/(s*s + 2*a*s + omega**2).
    Avoid six matrix products and an intermediate complex matrix.
    Two or five additional entries are the cross and self terms.
    """
    size = len(weights)
    out = np.zeros((size,len(freq)),np.complex128)
    for j in range(len(freq)):
        w = 2.*np.pi*freq[j]
        A = B = C = D = E = F = 0.j
        for k in range(len(alpha)):
            a = poles[k]-w*w
            b = 2.*alpha[k]*w
            q = w/(a*a+b*b)
            z = complex(b*q,a*q)
            A += weights[0,k]*z
            if size>=3:
                B += weights[1,k]*z
                C += weights[2,k]*z
            if size==6:
                D += weights[3,k]*z
                E += weights[4,k]*z
                F += weights[5,k]*z
        out[0,j] = A
        if size>=3:
            out[1,j] = B
            out[2,j] = C
        if size==6:
            out[3,j] = D
            out[4,j] = E
            out[5,j] = F
    return out


def port(board,key,freq,other,axes):
    freq = np.atleast_1d(np.asarray(freq,dtype=float))
    if freq.ndim!=1 or not 21<=key<=108:
        raise ValueError('Expected one frequency vector and a piano key')
    if axes and (other is None or not hasattr(board,'front_shape')):
        raise ValueError('Two axes require the relative front support reaction')
    idx = slice(max(0,key-22),min(88,key-19))
    def pair(A,B):
        p = .72*A[key-21]*B[key-21]+.28*(A[idx]*B[idx]).mean(0)
        return p/board.mass
    B = board.shape
    weights = [pair(B,B)]
    if other is not None and hasattr(board,'front_shape'):
        N = board.front_shape
        weights += [pair(B,N),pair(N,N)]
    if axes:
        L = board.side_shape
        weights += [pair(B,L),pair(N,L),pair(L,L)]
    args = moments(freq,(2*np.pi*board.f)**2,board.alpha,np.asarray(weights))
    a = args[0]
    if len(args)>1:
        a = a+other*(2.*args[1]+other*args[2])
    if axes:
        return a,args[3]+other*args[4],args[5]
    return a
