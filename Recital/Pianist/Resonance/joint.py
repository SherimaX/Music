"""Coupled spruce, casting and post-bridge wires in mass-normalised bases.

The bridge, agraffe or capo, and the other end of the backscale now move.
A speaking mode applies its reaction at both ends. For the afterlength a
linear interpolation between the moving endpoints plus a sine series makes
the kinetic energy consistent. Only the main span is played by the hammer.
"""
import numpy as np
from dataclasses import replace
from scipy import linalg

import afterlength
import belly_modes


def attach(panel,frame,material,plan,voice,observe=None):
    forward,backward,stick,plain,duplex = plan.returns
    if (not 0.<=min(forward,backward,stick)<=max(forward,backward,stick)<=1.
            or min(plain,duplex)<=0. or not plan.loss_factors):
        raise ValueError('Check joint model')
    data = list(afterlength.segments(voice))
    k,ring,L,d,T,mu,EA,EI,s0,s1 = np.asarray(data).T
    k = k.astype(int)
    count = np.bincount(k,minlength=88)
    if (count==0).any() or len(k)!=len(frame.nut):
        raise ValueError('Frame and wires disagree')
    k0 = forward*(T*(1.-s0*s0)+stick*EA*s0*s0)/L
    k1 = backward*(T*(1.-s1*s1)+stick*EA*s1*s1)/d
    m = panel.mass
    a,b = len(panel.f),len(frame.f)
    n = a+b
    w0 = (2.*np.pi*np.r_[panel.f,frame.f])**2
    B = panel.sites[k]/np.sqrt(m)
    N,R = frame.nut,frame.rear
    C = np.hstack([B,-N])
    D = np.hstack([B,-R])
    r = mu*d*backward*(1.-s1*s1)
    # Resolve extension and transverse motion along the actual string
    # slopes. The front and back unit vectors both point at the bridge.
    axial = bool(plan.membrane)
    if axial:
        if not (plan.rocking and hasattr(panel,'along') and hasattr(panel,'tail_along')):
            raise ValueError('Missing pin displacement for plate stretch')
        c0,c1 = np.sqrt(1.-s0**2),np.sqrt(1.-s1**2)
        X,Z = panel.along/np.sqrt(m),panel.tail_along/np.sqrt(m)
        speaking = B*c0[:,None]-X*s0[:,None]
        B = B*c1[:,None]-Z*s1[:,None]
        N = N*c0[:,None]
        R = R*c1[:,None]
        dx = C*s0[:,None]
        dz = D*s1[:,None]
        dx[:,:a] += X*c0[:,None]
        dz[:,:a] += Z*c1[:,None]
        C = np.hstack([speaking,-N])
        D = np.hstack([B,-R])
        k0,k1 = forward*T/L,backward*T/d
        r = mu*d*backward
    # Include modes a little above the modelled band for compliance.
    j = np.arange(1,81)[None,:]
    q = np.pi*j/d[:,None]
    freq2 = q*q*(T[:,None]+EI[:,None]*q*q)/mu[:,None]
    wire,mode = np.nonzero(freq2<(2.*np.pi*1.4*plan.cutoff)**2)
    ws = freq2[wire,mode]
    side = plan.rocking
    stop = n+len(ws)
    if side:
        # A second transverse set on each backscale. Treat the lateral
        # motion of the far casting attachment as constrained here.
        ws = np.tile(ws,2)
        along = panel.side[k]/np.sqrt(m)
        tail = panel.tail_side[k]/np.sqrt(m)
    J = np.diag(np.r_[w0,ws])
    H = np.eye(len(J))
    spring = (C.T*k0)@C+(D.T*k1)@D
    if axial:
        # Fraction of fixed-pin axial stiffness. No axial spring is also
        # included in k0, k1 when resolving these coordinates explicitly.
        spring += (dx.T*(forward*stick*EA/L))@dx+(dz.T*(backward*stick*EA/d))@dz
    if side:
        spring[:a,:a] += ((along.T*(forward*T/L))@along+
                           (tail.T*(backward*T/d))@tail)
    J[:n,:n] += spring
    H[:a,:a] += (B.T*(r/3.))@B
    H[a:n,a:n] += (R.T*(r/3.))@R
    H[:a,a:n] += (B.T*(r/6.))@R
    # Integral of each sine against 1-x or x. Sine mass = mu*d/2.
    g = np.sqrt(2.*r[wire])/(np.pi*(mode+1))
    H[:a,n:stop] = B[wire].T*g
    H[a:n,n:stop] = R[wire].T*(g*(-1.)**mode)
    if side:
        other = mu*d*backward
        H[:a,:a] += (tail.T*(other/3.))@tail
        H[:a,stop:] = tail[wire].T*(np.sqrt(2.*other[wire])/(np.pi*(mode+1)))
    H[a:n,:a] = H[:a,a:n].T
    H[n:,:n] = H[:n,n:].T
    e,U = linalg.eigh(J,H,driver='gvd',check_finite=False)
    nf = np.searchsorted(e,(2.*np.pi*plan.cutoff)**2)
    if not nf or e[0]<=0.:
        raise ArithmeticError('Unstable joint model')
    e,U = e[:nf],U[:,:nf]
    F = J@U
    residual = np.linalg.norm(F-(H@U)*e)/np.linalg.norm(F)
    if residual>1.e-7:
        raise ArithmeticError('Joint eigenpair residual')
    P = U[:n]**2*w0[:,None]/e
    A = U[n:]**2*ws[:,None]/e
    stored = np.sum(U[:n]*(spring@U[:n]),axis=0)/e
    plate = belly_modes.partitions(panel,material,plan)@P[:a]
    iron = P[a:]
    index = np.tile(wire,2) if side else wire
    back = np.vstack([1.-ring[index],ring[index]])@A
    frac = np.vstack([plate,back])
    error = abs(frac.sum(axis=0)+iron.sum(axis=0)+stored-1.)
    if error.max()>1.e-6 or frac.min()< -1.e-10:
        raise ArithmeticError("Joint energy balance")
    # Same reference modal mass as the spruce subsystem. Average across
    # the adjacent contact points of each entire unison on the casting.
    Q = U[a:n]*np.sqrt(m)
    combined = np.zeros((88,b))
    np.add.at(combined,k,N/count[k,None])
    result = replace(panel,f=np.sqrt(e)/(2.*np.pi),sites=panel.sites@U[:a],
                     shape=U[:a].T@panel.shape,
                     mismatch=max(panel.mismatch,frame.error,float(residual)))
    if observe is not None:
        # Orthogonal coordinates needed for small material perturbations.
        # Modal mass is normalised to one before attachment of the air.
        observe(panel,frame,U[:a],U[a:n],spring,U[:n])
    result.fractions = frac.T
    result.participation = (U[:a]**2).sum(axis=0)
    result.metal_loss = frame.alpha@iron
    result.front = combined@Q
    if axial:
        loc = np.zeros((88,a))
        np.add.at(loc,k,speaking/count[k,None])
        result.sites = loc@(U[:a]*np.sqrt(m))
        if plan.pull:
            # Extra tension pulls the cap toward the capo or agraffe.
            # Use the front slope for its vertical component. For long
            # waves incorporate the opposite vertical load on the casting.
            work = np.zeros((88,n))
            np.add.at(work,k,-dx/count[k,None])
            result.pull = work@(U[:n]*np.sqrt(m))
    result.top = frame.top
    result.area = frame.area
    result.iron = (Q.T@frame.shape).astype('f')
    result.report = dict(modes=len(ws),springs=float(sum(k0+k1)),ramp_mass=float(sum(r/3.)),
             energy_error=float(error.max()),stored=stored[:12].tolist(),cast_modes=b,
             cast_mass=float(frame.mass),cast_low=frame.f[:8].tolist(),bolts=frame.bolts)
    if axial:
        result.report['inplane'] = dict(pitch=plan.membrane[0],axial_fraction=stick,
                 spring_trace=float(np.trace(spring)),wires=len(k))
    if side:
        result.side = panel.side@U[:a]
        result.report['rocking'] = dict(terms=stop-n,
                                         lateral_springs_N_per_m=float(sum(forward*T/L+backward*T/d)),
                                         lateral_ramp_kg=float(sum(other)/3.))
    return result

def far(modes,unit,chunk=5):
    """Radiation of both surfaces with a common phase origin. Effective,
    upper baffled radiation. Ignore near-field shadowing between them.
    """
    centre = np.r_[modes.xy.mean(axis=0),.828]
    xyz = modes.top-centre
    d = (xyz@unit.T).T.astype('f')
    v = (modes.iron*modes.area.astype('f')).astype('f')
    phase = (2.*np.pi*modes.f/343).astype('f')
    direct = []
    for i in range(0,len(v),chunk):
        w = phase[i:i+chunk,None,None]*d[None,:,:]
        a = v[i:i+chunk,None,:]
        direct.append(np.sum(a*np.cos(w),axis=2)+1j*np.sum(a*np.sin(w),axis=2))
    return belly_modes.flux(modes,unit)+np.vstack(direct)
