"""Finite build-up of a bridge load acting on a single string group.

Retain nearby structural poles as *energy-normalised* envelope states.
The instantaneous part of the load is the residual two-axis admittance
at the carrier after eliminating these states. This is a rotating-wave
approximation. Motion shared between different keys is dealt with
separately in exchange.py. There is no second path to either microphone.
"""
import os
import numpy as np
from numba import njit
from scipy import linalg


EMPTY = np.empty((0,2,2),complex)


def mode(board,k,hz,bearing,lever,load,Y,count):
    """A passive small realisation, matching Y at frequency hz.

    With the exp(+iwt) convention the positive-frequency term in a
    mass-normalised mobility has residue 1/(2 M) to leading order in
    damping. Account for the residual phase including the neglected
    negative-frequency pole in the static part of the admittance.
    """
    i = k-21
    a,b,d = Y*load
    R = np.array([[a,lever*b],[lever*b,lever**2*d]])
    alpha = board.alpha
    omega = 2.*np.pi*board.f
    delta = np.sqrt(omega**2-alpha**2)-2.*np.pi*hz
    poles = alpha-1j*delta
    q = np.stack((board.shape[i]+bearing*board.front_shape[i],lever*board.side_shape[i]))
    q *= np.sqrt(load/(2.*board.mass))
    # The relative sensitivity of each pole to envelope variation
    # includes its inverse distance squared from the rotating origin.
    rank = (q[0]**2+q[1]**2)/(alpha**2+delta**2)
    rank[abs(delta)>2.*np.pi*350.] = 0.
    ids = np.argpartition(-rank,count-1)[:count]
    ids = ids[np.argsort(-rank[ids])]
    p = poles[ids]
    q = q[:,ids].copy()
    q[:,rank[ids]==0.] = 0.
    slow = (q/p)@q.T
    # A finite bridge footprint and the unresolved line load differ
    # from the chosen site. Only borrow as much as is passive. No boost.
    eig,U = np.linalg.eigh(R.real)
    if eig[0]<-1.e-9:
        raise ArithmeticError("Active bridge")
    s = U/np.sqrt(np.maximum(1.e-15,eig))
    rho = np.linalg.eigvalsh(s.T@slow.real@s)[-1]
    scale = min(1.,.999999/max(1.e-12,rho))
    C = np.sqrt(scale)*q
    residual = R-scale*slow
    A = np.zeros((2+count,2+count),complex)
    A[:2,:2] = -residual
    A[2:,:2] = C.T
    A[:2,2:] = -C
    A[2:,2:] = -np.diag(p)
    if np.linalg.eigvalsh(residual.real)[0]<-1.e-9:
        raise ArithmeticError("Invalid residual damping")
    return A,R,scale


def bank(board,key,freq,other,lever,rate,Y,design):
    count,ceiling = design
    if not (1<=count<=36 and int(count)==count and 60.<=ceiling<=8200.):
        raise ValueError("Check retained bridge modes and frequency limit")
    count = int(count)
    n = np.searchsorted(freq,ceiling)
    if not n:
        return EMPTY
    M = np.empty((n,count+2,count+2),complex)
    for j in range(n):
        A,_,_ = mode(board,key,freq[j],other[j],lever,rate[j],Y[:,j],count)
        M[j] = linalg.expm(.001*A)
        if np.linalg.norm(M[j],2)>1.+1.e-9:
            raise ArithmeticError("Active bridge state")
    return M


def joint(m,advance,prop,hz):
    """Propagate small oscillations including the board for tuning checks."""
    n = advance.shape[0]-2
    A = np.zeros((2*m+n,2+n))
    A[:m,0] = A[m:2*m,1] = 1./np.sqrt(m)
    A[2*m:,2:] = np.eye(n)
    M = np.eye(2*m+n)+A@(advance-np.eye(2+n))@A.T
    return M*np.r_[prop,np.full(n,np.exp(2j*np.pi*hz*.001))]


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")),fastmath=True,inline="always")
def apply(matrix,history,work,index,u,v,unit,unwind):
    # u, v are sums across strings, after the free step. Only the
    # in-phase coordinates couple. The orthogonal ones remain untouched.
    n = matrix.shape[1]
    for j in range(2,n):
        history[index,j] *= unwind.conjugate()
    history[index,0] = u*unit
    history[index,1] = v*unit
    for j in range(n):
        s = 0.j
        for a in range(n):
            s += matrix[index,j,a]*history[index,a]
        work[j] = s
    e = 0.
    for j in range(2,n):
        z = work[j]
        history[index,j] = z
        e = max(e,z.real*z.real+z.imag*z.imag)
    return (u*unit-work[0])*unit,(v*unit-work[1])*unit,e
