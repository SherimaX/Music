"""Loads at the bridges, including a moving rear span for every wire.

Rayleigh-Ritz coordinates are panel modes plus pinned bending modes of
the afterlength. Its moving endpoint contributes a linear ramp to y(x).
The ramp and all sine coordinates share a *consistent* kinetic energy.
No second excitation is applied to the tails. Only the board radiates.
"""
from dataclasses import replace
import numpy as np
from scipy import linalg

import belly_modes
import standard
import wires


def segments(voice):
    """Geometry in metres. The copper stops on the speaking side."""
    # Freeze the load while fine tuning. The small trim adjusts the speaking
    # modes in the string solver without rebuilding the room at each pass.
    keys,scale,_ = wires.regulated(voice,False)
    for key,group in keys.items():
        for w in group:
            L,_,_,_,T,_ = scale[w['member']]
            a,b = np.array(w['front_and_rear_bridge'])*.001
            front = a-np.asarray(w['front_bearing'])*.001
            duplex = w['rear_duplex'] is not None
            rest = w['rear_duplex'] if duplex else w['hitch']['termination_tangent']
            back = b-np.asarray(rest)*.001
            d = np.linalg.norm(back)
            r = .0005*w['steel_mm']
            area = np.pi*r*r
            EA = standard.STEEL_E*area
            EI = EA*r*r/4.
            mu = standard.STEEL_RHO*area
            yield (key-21,duplex,L,d,T,mu,EA,EI,front[2]/np.linalg.norm(front),back[2]/d)


def attach(panel,material,plan,voice):
    """Settings = front and rear transmission, degree of axial stick at
    the pins, then loss factors for plain hitch and duplex respectively.
    The speaking side contributes only its geometric tangent stiffness.
    Its driven vibration is handled separately in the impact solver.
    """
    forward,backward,stick,eta_plain,eta_duplex = plan.returns
    if (not 0.<=min(forward,backward,stick)<=max(forward,backward,stick)<=1.
            or min(eta_plain,eta_duplex)<=0. or not plan.loss_factors):
        raise ValueError('Invalid boundary or loss')
    n = len(panel.f)
    Kg = np.zeros(88)
    Mg = np.zeros(88)
    terms = []
    for k,duplex,L,d,T,mu,EA,EI,s0,s1 in segments(voice):
        Kg[k] += forward/L*(T*(1.-s0*s0)+stick*EA*s0*s0)
        Kg[k] += backward/d*(T*(1.-s1*s1)+stick*EA*s1*s1)
        Mg[k] += backward*(1.-s1*s1)*mu*d/3.
        # The high modes do not materially affect the low resonances.
        if backward:
            for j in range(1,80):
                q = j*np.pi/d
                w2 = (T+EI*q*q)*q*q/mu
                if w2>(2.*np.pi*plan.cutoff*1.40)**2:
                    break
                cross = np.sqrt(backward*(1.-s1*s1))*mu*d/(j*np.pi)
                terms.append((k,w2,mu*d*.5,cross,float(duplex)))
    rows = np.asarray(terms).reshape(-1,5)
    k,ws,mm,cross,duplex = rows.T
    C = panel.sites
    w0 = (2.*np.pi*panel.f)**2
    m = panel.mass
    K = np.diag(np.r_[w0*m,ws*mm])
    M = np.diag(np.r_[np.full(n,m),mm])
    K[:n,:n] += (C.T*Kg)@C
    M[:n,:n] += (C.T*Mg)@C
    M[n:,:n] = C[k.astype(int)]*cross[:,None]
    M[:n,n:] = M[n:,:n].T
    eig,R = linalg.eigh(K,M,driver='gvd',check_finite=False)
    if eig[0]<=0:
        raise ArithmeticError("Unstable string support")
    keep = eig<(2.*np.pi*plan.cutoff)**2
    eig,R = eig[keep],R[:,keep]
    H = K@R
    residual = np.linalg.norm(H-(M@R)*eig)/np.linalg.norm(H)
    if residual>1.e-7:
        raise ArithmeticError("Afterlength residual")
    # R is mass normalised. Ratios of component stiffnesses give the loss
    # factors of each new mode, including near-coincident tail resonances.
    weights = R[:n]**2*m
    P = weights*w0[:,None]/eig
    A = R[n:]**2*(ws*mm)[:,None]/eig
    plate = belly_modes.partitions(panel,material,plan)@P
    tails = np.vstack([1.-duplex,duplex])@A
    stored = ((C@R[:n])**2*Kg[:,None]).sum(axis=0)/eig
    frac = np.vstack([plate,tails])
    error = abs(frac.sum(axis=0)+stored-1.)
    if error.max()>1.e-6 or not np.all(frac>=-1.e-10):
        raise ArithmeticError("Unbalanced modal energy")
    transform = R[:n]*np.sqrt(m)
    result = replace(panel,f=np.sqrt(eig)/(2*np.pi),sites=C@transform,
                     shape=transform.T@panel.shape,mismatch=max(panel.mismatch,residual))
    result.fractions = frac.T
    result.participation = weights.sum(axis=0)
    result.report = dict(modes=len(terms),springs=float(sum(Kg)),ramp_mass=float(sum(Mg)),
                         energy_error=float(error.max()),stored=stored[:12].tolist())
    return result
