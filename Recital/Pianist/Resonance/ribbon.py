"""Contact distributed along the moving piano wire.

The leading curvature comes from the installed crown. Use a short line of
nonlinear parallel compressions, each with its own wool memory. The weights
preserve the *same* quasistatic whole-crown law on a stationary wire. The
wire and the hammer receive equal and opposite integrated normal forces.
"""
from functools import lru_cache
import math
import os

from numba import njit
import numpy as np

import crown
import felt

CACHE = bool(os.environ.get('NUMBA_CACHE_DIR'))


@lru_cache(88)
def radius(key):
    """Fit the parabolic cap at the apex in the installed striking pose.

    Use the nearest ring on each side of the crown. The installed triangles
    are visibly faceted at this scale. A smooth tangent is needed here.
    """
    from scipy.spatial import ConvexHull
    p = crown.vertices(key)[:,1:3]
    border = p[ConvexHull(p).vertices]
    top = p[p[:,1].argmax()]
    x,d = (border-top).T
    d = -d
    keep = (d>.14)&(d<.56)
    if not (np.any(x[keep]<-1.) and np.any(x[keep]>1.)):
        raise ValueError(('Check felt apex',key))
    return float(.001*np.median(x[keep]**2/(2.*d[keep])))


def section(wires,point,length,count,K,p,mass):
    # d(x)=D - x^2/(2R). The integral of [d(x)]_+^q dx is
    # sqrt(2R) B(1/2,q+1) D^(q+1/2). Hence q=p-1/2.
    if not 7<=count<=81 or count%2!=1 or p<=1.5:
        raise ValueError('Need an odd number of contact sites and p>1.5')
    q = p-.5
    r = radius(wires[0]['midi'])
    curv = r/np.square([m['hammer']['tangent'][1] for m in wires])
    beta = math.sqrt(math.pi)*math.gamma(q+1.)/math.gamma(q+1.5)
    # Choose the grid for a strong 5 m/s strike. Include extra travel for
    # viscoelastic loss and for a shift reducing the active string count.
    upper = 1.28*(.5*mass*25.*(p+1.)/(K*len(wires)))**(1./(p+1.))
    reach = min(.96*point*length,math.sqrt(2.*max(curv)*upper))
    a = np.linspace(-reach,reach,count)
    dx = a[1]-a[0]
    x = point*length+a
    drop = a**2/(2.*curv[:,None])
    force = K*dx/(np.sqrt(2.*curv)*beta)
    return x,drop,force,q


def fibres(power,fast,dt,distributed=True):
    """Optional recoverable branch with its own exponent and relaxation.

    Its strength is the instantaneous whole-hammer load ratio at 0.35 mm
    of compression. No tension or residual load on an idle indenter.
    For the moving wire use the same crown curvature as the slow fibres.
    The ratio is an experimental material parameter, not a measurement.
    """
    if not fast:
        return 0.,1.,0.
    gain,p,tau = fast
    if not (0.<gain and 1.5<p<8. and 0.<tau and np.all(np.isfinite(fast))):
        raise ValueError('Invalid additional fibre branch')
    factor = gain*.00035**(power-p)
    if distributed:
        def beta(a):
            return math.gamma(a+.5)/math.gamma(a+1.)
        factor *= beta(power)/beta(p)
        p -= .5
    return float(factor),float(p),float(dt/(dt+tau))


def build(wires,point,length,mu,modes,omega,step,dt,settings,count,K,p,mass,centres=None):
    import winding
    x,drop,force,q = section(wires,point,length,count,K,p,mass)
    if centres is None:
        x = np.broadcast_to(x,(len(wires),len(x)))
    else:
        x = x[None,:]+np.asarray(centres)[:,None]-point*length
        if np.min(x)<=0.:
            raise ValueError('Overhanging crown on mounted course')
    # Shape functions on the speaking length. The wound strings have
    # nonuniform mass. Retain the complete Ritz expansion in their tails.
    if isinstance(modes,list):
        phi = np.asarray([winding.shape(m.basis,y)[0]@m.transform[:,:omega.shape[1]]
                          for m,y in zip(modes,x)])
    elif settings:
        z = modes
        d = x[:,:,None]
        L = z.L[:,None,:] if np.ndim(z.L) else length
        k,h,a,b,u,r = (v[:,None,:] for v in
                      (z.k,z.q,z.left,z.right,z.parity,z.norm))
        phi = r*(np.sin(k*d-a)+np.sin(a)*np.exp(-h*d)+
                 u*np.sin(b)*np.exp(-h*(L-d)))
    else:
        j = np.arange(1,omega.shape[1]+1)
        phi = np.sin(x[:,:,None]*j*np.pi/length)
    read = phi/omega[:,None,:]
    acc = -1j*dt*2./(mu*length)*(step-1.)/np.log(step)
    push = phi*acc[:,None,:]
    free = np.max(abs(read),axis=1)
    gram = read@push.real.transpose(0,2,1)
    if not np.allclose(gram,gram.transpose(0,2,1),atol=1.e-15):
        raise ArithmeticError('Contact work is not reciprocal')
    return (np.ascontiguousarray(read),np.ascontiguousarray(push),free,
            gram,drop,force,float(q))


EMPTY = (np.empty((0,0,0)),np.empty((0,0,0),np.complex128),
         np.empty((0,0)),np.empty((0,0,0)),np.empty((0,0)),
         np.empty(0),0.)


@njit(cache=CACHE)
def local(n,idx,matrix,gram,b,h):
    # Active set. Solve the symmetric positive definite system
    # (1/tangent + wire compliance) [force, sensitivity] = [rhs, 1].
    # Lower triangular LDL^T with reciprocal pivots on the diagonal.
    for i in range(n):
        a = idx[i]
        x,y = b[a],1.
        diag = matrix[i,i]+gram[a,a]
        for j in range(i):
            v = gram[a,idx[j]]
            for k in range(j):
                v -= matrix[i,k]*matrix[k,j]
            u = v*matrix[j,j]
            diag -= u*v
            matrix[j,i] = v
            matrix[i,j] = u
            x -= u*b[idx[j]]
            y -= u*h[idx[j]]
        matrix[i,i] = 1./diag
        b[a],h[a] = x,y
    s,t = 0.,0.
    for i in range(n-1,-1,-1):
        a = idx[i]
        x,y = b[a]*matrix[i,i],h[a]*matrix[i,i]
        for j in range(i+1,n):
            x -= matrix[j,i]*b[idx[j]]
            y -= matrix[j,i]*h[idx[j]]
        b[a],h[a] = x,y
        s += x
        t += y
    return s,t


@njit(cache=CACHE,inline='always')
def indentation(row,b,s):
    # A piecewise linear gap has a step in the normal force at every
    # 25 um boundary. Use a monotone cubic and its own continuous slope.
    # The projected mesh can overlap the axis by a fraction of a micron at
    # the nominal origin. Subtract that offset before the first compression.
    c = row[b+1]-row[b]
    d = c if b==0 else row[b]-row[b-1]
    e = c if b==len(row)-2 else row[b+2]-row[b+1]
    m0 = 2.*d*c/(c+d) if c*d>0. else 0.
    m1 = 2.*c*e/(c+e) if c*e>0. else 0.
    h = 3.*c-2.*m0-m1
    k = m0+m1-2.*c
    x = row[b]-row[0]+s*(m0+s*(h+s*k))
    dx = m0+s*(2.*h+3.*s*k)
    return max(0.,x),dx


@njit(cache=CACHE,fastmath=True)
def advance(z,step,work,profile,weight,hammer_mass,memory,dt,v,y,
            bend,basis,compliance,data,site,idx,matrix,recoverable=False,extra=(0.,1.,0.)):
    full,old,hist,force,base,sense,values,fast = site
    strength,qfast,release = extra
    read,push,bound,gram,drop,scale,exponent = data
    decay,w,m,s = memory
    nw,nn = z.shape
    count = read.shape[1]
    rigid = dt*dt/(2*hammer_mass)
    a = rigid+compliance
    centre = y+dt*(v-.5*dt*9.80665)
    top = centre
    for l in range(len(bend)):
        bend[l] *= basis[0,l]
        top += bend[l].imag
    total = 0.
    far = True
    for j in range(nw):
        r = top
        total += work[3,j]
        for n in range(nn):
            z[j,n] *= step[j,n]
            r += abs(z[j,n].real)*bound[j,n]
        if r>=0.:
            far = False
    # A lower-bound test removes most of the flight before contact.
    if far and total==0.:
        for j in range(nw):
            for i in range(count):
                hist[j,i] += decay*(old[j,i]-hist[j,i])-w*old[j,i]
                fast[j,i] *= 1.-release
                old[j,i] = 0.
        return 0.,0.,centre,v-dt*9.80665
    for j in range(nw):
        for i in range(count):
            x = top-drop[j,i]
            for n in range(nn):
                x -= read[j,i,n]*z[j,n].real
            full[j,i] = x
    for iteration in range(28):
        sum_base = sum_sensitivity = peak = 0.
        for j in range(nw):
            active = 0
            for i in range(count):
                a0 = 0.
                for l in range(count):
                    a0 += gram[j,i,l]*force[j,l]
                u = max(0.,(full[j,i]-a*total-a0)*40000.)
                values[j,i] = base[j,i] = sense[j,i] = 0.
                if u==0. and old[j,i]==0.:
                    continue
                b = int(u)
                if b>=240:
                    raise ArithmeticError('Felt surface exceeded 6 mm')
                x,d = indentation(profile[j],b,u-b)
                peak = max(x,peak)
                if recoverable:
                    values[j,i] = x
                    h,slope = felt.compress(old[j,i],x,hist[j,i],exponent,decay,m,s)
                    if strength:
                        g,dg = felt.compress(old[j,i],x,fast[j,i],qfast,release,0.,1.)
                        h += strength*g
                        slope += strength*dg
                else:
                    b0 = x**(exponent-1.)
                    e = b0*x
                    values[j,i] = e
                    change = decay*(old[j,i]-hist[j,i])+w*(e-old[j,i])
                    h = (old[j,i]+e)*m+s*change
                    slope = (m+s*w)*exponent*b0
                if h<=0. or d<=0.:
                    continue
                prefactor = scale[j]*weight[j]*40000.*d
                f = prefactor*h
                deriv = prefactor*slope*40000.*d
                if deriv<1.e-10:
                    base[j,i] = f
                    sum_base += f
                    continue
                base[j,i] = f/deriv+a0+a*total
                idx[active] = i
                matrix[active,active] = 1./deriv
                active += 1
            # Account for a site unloading with zero incremental stiffness.
            # These sites contribute a fixed force for this iteration.
            for v0 in range(active):
                i = idx[v0]
                sense[j,i] = 1.
            for i in range(count):
                if sense[j,i]==0. and base[j,i]>0.:
                    for l in range(active):
                        b = idx[l]
                        base[j,b] -= gram[j,b,i]*base[j,i]
            p,q = local(active,idx,matrix,gram[j],base[j],sense[j])
            sum_base += p
            sum_sensitivity += q
        common = a*sum_base/(1.+a*sum_sensitivity)
        err = total = 0.
        for j in range(nw):
            r = 0.
            for i in range(count):
                value = max(0.,base[j,i]-common*sense[j,i])
                err = max(err,abs(force[j,i]-value))
                r += value
                force[j,i] = value
            total += r
            work[3,j] = r
        if err<2.e-7:
            break
    if err>1.e-4:
        raise ArithmeticError('Unresolved distributed normal force')
    for j in range(nw):
        for i in range(count):
            hist[j,i] += decay*(old[j,i]-hist[j,i])+w*(values[j,i]-old[j,i])
            fast[j,i] += release*(values[j,i]-fast[j,i])
            old[j,i] = values[j,i]
            if force[j,i]>0.:
                for n in range(nn):
                    z[j,n] += push[j,i,n]*force[j,i]
    for l in range(len(bend)):
        bend[l] -= total*basis[1,l]
    return total,peak,centre-rigid*total,v-dt*(total/hammer_mass+9.80665)
