"""Implicit viscoelastic wool contact for one hammer and its unison.

The monotone part of the Jacobian is a diagonal plus the shared inertia
of the hammer. Each Newton step costs O(number of strings). Units SI.
"""
import math
import os
import numpy as np
from numba import njit


def abel(k,n,scale,tau_scale=1.):
    # A. Stulov, SMAC 2003, section 4, eqs. (12)-(15). Whole crown force
    # in kN vs compression in mm, shared equally by aligned contacts.
    # These are Abel samples, not data provided by the maker of the piano.
    i = k-20
    exponent = 3.7+.015*i
    memory = .9894+.000088*i
    tau = (2.72-.02*i+.00009*i*i)*1.e-6*tau_scale
    K = 15.5*math.exp(.059*i)*1.e3/(.001**exponent)
    return K*scale/n,exponent,memory,tau


def coefficients(dt,eta,tau,recoverable=False):
    """Exact kernel for linearly interpolated x**p. The force used in
    both updates is its average over the current integration interval."""
    if tau<=0 or not 0<=eta<1:
        raise ValueError('Non-passive felt')
    if recoverable:
        b = dt/(dt+tau)
        return np.array([b,b,1.-eta,eta])
    s = tau/dt
    decay = -math.expm1(-dt/tau)
    w = 1.-s*decay
    return np.array([decay,w,.5*(1-eta),eta*s])


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")),inline='always')
def secant(a,b,p):
    """Average positive-part power along a straight compression ramp,
    and its derivative with respect to the final displacement.
    """
    if a<=0. and b<=0.:
        return 0.,0.
    d = b-a
    if abs(d)<1.e-5*max(a,b):
        # Evaluate at the midpoint when the divided difference becomes
        # ill-conditioned. Include the second-order correction.
        x = .5*(a+b)
        u = d/x
        z = x**(p-1.)
        return (z*x*(1.+p*(p-1.)*u*u/24.),
                p*z*(.5+(p-1.)*u/12.+(p-1.)*(p-2.)*u*u/48.))
    f = max(0.,b)**p
    g = max(0.,a)**p
    h = (b*f-a*g)/((p+1.)*d)
    return h,(f-h)/d


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")),inline='always')
def compress(a,b,r,p,relax,fixed,mobile):
    """Two nonlinear branches in parallel, neither carries tension.

    The stored energy per unit stiffness is the weighted sum of the
    positive powers (p+1) of displacement and recoverable deformation,
    divided by p+1. Delayed compression r follows b by backward Euler.
    During motion behind a receding face there is no pulling force. The
    delayed branch can recover without working on the opposing surface.
    """
    f,df = secant(a,b,p)
    # r1 = r + relax*(b-r). When unloading through zero, use r at the
    # point of separation, then allow recovery only in the unloaded part.
    # If r increases, the energy loss equals the average branch pressure
    # times the increase of r. For b<=r the energy loss is zero.
    beta = 1.-relax if b>r else 1.
    g,dg = secant(a-r,beta*(b-r),p)
    return fixed*f+mobile*g, fixed*df+mobile*beta*dg


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")),fastmath=True)
def advance(z,step,response,contact,readback,work,profile,weight,
            hammer_mass,stiff,exponent,core,firm,dense,memory,dt,v,y,bend,basis,compliance,recoverable=False,fast=None,extra=(0.,1.,0.)):
    # Free position at end of interval. F_j moves its string by b_j F_j
    # and the hammer by -a sum(F), so each contact gets a unique load.
    free,old,hist,force,base,ratio,values,depth = work
    decay,w,m,s = memory
    strength,qfast,release = extra
    nw,nn = z.shape
    rigid = dt*dt/(2*hammer_mass)
    a = rigid+compliance
    centre = y+dt*(v-.5*dt*9.80665)
    top = centre
    for l in range(len(bend)):
        bend[l] *= basis[0,l]
        top += bend[l].imag
    total = 0.
    for j in range(nw):
        x = 0.
        for n in range(nn):
            x += (z[j,n]*step[j,n]).real*contact[j,n]
        free[j] = top-x
        total += force[j]
    for iteration in range(16):
        p = q = 0.
        for j in range(nw):
            u = max(0.,(free[j]-a*total-readback[j]*force[j])*40000.)
            i = int(u)
            if i>=240:
                raise ArithmeticError('Outside sampled crown')
            d = profile[j,i+1]-profile[j,i]
            x = max(0.,profile[j,i]+(u-i)*d)
            depth[j] = x
            # Force and tangent stiffness, referred to the contact normal.
            if recoverable:
                values[j] = x
                h,slope = compress(old[j],x,hist[j],exponent,decay,m,s)
                if fast is not None and strength:
                    g,dg = compress(old[j],x,fast[j],qfast,release,0.,1.)
                    h += strength*g
                    slope += strength*dg
            else:
                b = x**(exponent-1)
                e = x*b*(1.+core*x*x)
                deriv = b*(exponent+(exponent+2.)*core*x*x)
                if x>firm and dense>0:
                    r = dense*(x-firm)**1.35
                    e += r*(x-firm)
                    deriv += 2.35*r
                values[j] = e
                change = decay*(old[j]-hist[j])+w*(e-old[j])
                h = (old[j]+e)*m+s*change
                slope = (m+s*w)*deriv
            t = stiff*weight[j]*max(0.,40000*d)
            f = t*max(0.,h)
            df = t*slope*max(0.,40000*d) if h>0. else 0.
            # Solve by eliminating the common hammer displacement first.
            b = df/(1.+readback[j]*df)
            base[j] = (f-force[j])/(1.+readback[j]*df)
            ratio[j] = b
            p += base[j]
            q += b
        if iteration>0 and abs(p)<1.e-9 and q==0.:
            break
        move = a*p/(1+a*q)
        err = total = 0.
        for j in range(nw):
            next_force = max(0.,force[j]+base[j]-ratio[j]*move)
            err = max(abs(force[j]-next_force),err)
            total += next_force
            force[j] = next_force
        if err<.000002:
            break
    peak = 0.
    for j in range(nw):
        hist[j] += decay*(old[j]-hist[j])+w*(values[j]-old[j])
        if fast is not None:
            fast[j] += release*(values[j]-fast[j])
        old[j] = values[j]
        peak = max(peak,depth[j])
        for n in range(nn):
            z[j,n] = z[j,n]*step[j,n]+response[j,n]*force[j]
    for l in range(len(bend)):
        bend[l] -= total*basis[1,l]
    return total,peak,centre-rigid*total,v-dt*(total/hammer_mass+9.80665)


STATIONS = (21,33,45,57,69,81,93,98,101,105,108)


def surface(key,voice):
    """Optional register grading of the short-memory branch.

    Use the static grading stations or specify each hammer. The force
    multipliers are properties of the hammer, independent of velocity,
    microphone, score and the number of strings being contacted.
    """
    if not voice.surface_grade:
        return voice.fast_fibres
    g = voice.surface_grade
    if (len(g) not in (len(STATIONS),88) or not voice.fast_fibres or
            min(g)<0. or not np.all(np.isfinite(g))):
        raise ValueError('Incomplete or invalid recovery grading')
    ratio,p,tau = voice.fast_fibres
    scale = float(g[key-21] if len(g)==88 else np.interp(key,STATIONS,g))
    return (scale*ratio,p,tau) if scale else ()


def graded(key,strings,force,power):
    """Nonlinear crown force divided over the nominal contact count.

    Store whole-crown force at a common displacement, since K changes
    units with exponent. During an action shift do not redistribute the
    missing contact to the other strings. The hammer will move further.
    """
    if (len(power) not in (len(STATIONS),88) or len(force)!=len(power)
            or min(force)<=0. or min(power)<=1. or strings<=0
            or not 21<=key<=108 or not np.isfinite((force,power)).all()):
        raise ValueError('Incomplete or invalid crown grading')
    if len(force)==88:
        p,f = float(power[key-21]),float(force[key-21])
    else:
        p = np.interp(key,STATIONS,power)
        f = np.exp(np.interp(key,STATIONS,np.log(force)))
    return f/(strings*.00035**p),p
