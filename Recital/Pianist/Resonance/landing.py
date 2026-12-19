"""Moving damper pads against the two polarisations of one unison.

Use the installed surfaces and the measured vertical clearances of this
model. Each strip can only push. Gravity, felt compression, normal relative
velocity and the support underneath the lever determine the head motion.
Key-released strings use incremental forces relative to a silent return.
A separate absolute-coordinate check covers equilibrium and fall. SI throughout.
"""
from functools import lru_cache
import math
import os

import numpy as np
from numba import njit

import assembly
import dampers
import ribbon

CACHE = bool(os.environ.get('NUMBA_CACHE_DIR'))
DT = 1./48000.


@lru_cache(142)
def normals(key,pad):
    """Principal bearing faces from the transverse projection of the felt.

    In the plane normal to a wire, the nearest edge of a projected triangle
    determines its clearance. Take separate principal directions within 9
    microns of the deepest facet. Ignore the small bevels between faces.
    """
    import wires
    name = f'Damper_{key}_{pad+3:03d}'
    v,ijk = assembly.solid(assembly.parts()[name])
    v = v*1000.+np.array([58.75,0.,-740.])
    sides = ijk[:,[0,1,1,2,2,0]].reshape(-1,2)
    sides = np.unique(np.sort(sides,axis=1),axis=0)
    result = []
    for w in wires.fixed()[0][key]:
        foot = w['wool'][pad]
        t = np.array(w['hammer']['tangent'])
        lateral = np.cross(t,[0.,0.,1.])
        lateral /= np.linalg.norm(lateral)
        up = np.cross(lateral,t)
        p = (v-np.asarray(foot['point']))@np.stack([up,lateral]).T
        x = p[sides[:,0]]
        b = p[sides[:,1]]-x
        f = -np.sum(x*b,axis=1)/np.maximum(1.e-16,np.sum(b*b,axis=1))
        y = x+np.clip(f,0.,1.)[:,None]*b
        r = np.linalg.norm(y,axis=1)
        angles = []
        near = r.min()+.009
        for i in np.argsort(r):
            if r[i]>near:
                break
            n = y[i]/r[i]
            if n[0]>.3 and all(n@a<.9272 for a in angles):
                angles.append(n)
        if not 1<=len(angles)<=2:
            raise ArithmeticError((key,pad,'Inspect damper seating'))
        result.append(sorted(angles,key=lambda a:a[1]))
    return np.array(result)


def support(depth,pedal,contact,clearance):
    """Actual key or tray support, not the free-fall trajectory."""
    y = clearance+(dampers.TRAVEL-clearance)*(pedal-contact)/(1.-contact)
    x = dampers.TRAVEL*(depth-.36)/.64
    return np.clip(np.maximum(x,y),0.,dampers.TRAVEL)


def footprint(centre,width,z,order,index):
    """Uniform motion averaged over one strip of finite width."""
    if isinstance(z,list):
        return z[index].contact(centre,width*z[index].basis.L)[:len(order)]
    if z is not None:
        return z.contact(centre,width*z.L)[index]
    return np.sin(np.pi*centre*order)*np.sinc(.5*order*width)


def seated_operator(a,w,mass,load,vo,seat,c,power,head):
    """Local small-signal return at a seated, unsupported head.

    Group one partial of each wire and polarisation. Eliminate all the
    other partials at their mean frequency, plus the damped head inertia.
    The pad impedance is the derivative of the same spring and dashpot.
    Advance the resulting envelope by a passive midpoint step (one ms).
    No averaging of the *phases* within this little group.
    """
    nw,m,_,nn = a.shape
    frequency = w.mean((0,1))
    count = 2*nw
    G = np.zeros((nn,m*nw,count))
    Y = np.zeros((nn,m*nw,m*nw),complex)
    # Discrete velocity response of a free, impulse-driven oscillator,
    # at the midpoint of the impulse. Leave the resonant block out.
    cs = np.cos(frequency*DT)
    sn = np.sin(frequency*DT)
    idx = np.arange(nn)
    for j in range(nw):
        rows = slice(j*m,(j+1)*m)
        G[:,rows,j] = a[j,:,0].T
        G[:,rows,j+nw] = a[j,:,1].T
        for direction in range(2):
            d = cs[:,None]-np.cos(w[j,direction]*DT)
            d[idx,idx] = 1.
            r = (.5*DT/mass)*sn[:,None]/d
            r[idx,idx] = 0.
            B = a[j,:,direction]
            Y[:,rows,rows] += 1j*((r[:,None]*B)@B.T)
    # The head has only one coordinate. Each face couples through
    # the vertical projection of its normal.
    admittance = (1./head.mass)/(2.5+1j*frequency)
    Y += admittance[:,None,None]*np.outer(vo.ravel(),vo.ravel())
    i = np.arange(m*nw)
    Y[:,i,i] += 1./(c-1j*(power*load/seat.ravel())/frequency[:,None])
    R = np.swapaxes(G,1,2)@np.linalg.solve(Y,G)
    I = np.eye(count)
    Q = .00025/mass*R
    return np.ascontiguousarray(np.linalg.solve(I+Q,I-Q))


@njit(cache=CACHE,fastmath=True)
def seated(z,h,prop,nn,plan,absorb,work):
    kernel = plan[-2]
    shear = plan[-1][8]
    nw = z.shape[0]
    for n in range(nn):
        for j in range(nw):
            work[j] = z[j,n]*prop[0,j,n]
            work[j+nw] = h[j,n]*prop[1,j,n]
        for j in range(nw):
            x = y = 0.j
            for k in range(nw*2):
                x += kernel[n,j,k]*work[k]
                y += kernel[n,j+nw,k]*work[k]
            if shear:
                y *= math.exp(-shear*(absorb[j,0,n]+absorb[j,1,n]))
            z[j,n] = x
            h[j,n] = y


def prepare(key,settings,length,mu,root,n,omega,step):
    # Settings are damping ratio, power, longitudinal subdivisions,
    # fully loaded dwell time in ms and shear loading for a flat pad.
    # A zero dwell requests a reference run without a linear tail.
    zeta,power,slices,limit,side = settings
    if not (0.<zeta<=2.5 and 1.<=power<=3. and int(slices)==slices
            and 1<=slices<=6 and 0<=limit<=5000 and 0<=side<=1):
        raise ValueError('Invalid landing settings')
    slices = int(slices)
    head = dampers.heads()[key]
    normal = np.stack([normals(key,i) for i in range(2)],axis=1)
    nw,_,faces,_ = normal.shape
    m = 2*faces*slices
    a = np.empty((nw,m,2,len(n)))
    seat = np.empty((nw,m))
    vo = np.empty_like(seat)
    for j in range(nw):
        idx = 0
        for pad in range(2):
            d = head.width[pad]/slices
            for i in range(slices):
                point = head.centre[j,pad]+(i+.5-.5*slices)*d
                phi = footprint(point,d,root,n,j)
                for nv in normal[j,pad]:
                    a[j,idx] = nv[:,None]*phi
                    vo[j,idx] = nv[0]
                    seat[j,idx] = nv[0]*head.clear[j,pad]
                    idx += 1
    # Equal normal prestress per strip. The sum of vertical reactions at
    # static compression is the measured weight referred to the damper.
    load = head.weight/vo.sum()
    total_k = np.sum(load*power*vo**2/seat)
    c = (2.*zeta*np.sqrt(total_k*head.mass))/np.sum(vo**2)
    mass = .5*mu*length
    spin = step/abs(step)
    w = 2.*np.angle(spin)/DT
    # Move polarisation to the penultimate axis (wire, axis, partial).
    w = np.ascontiguousarray(w.transpose(1,0,2))
    spin = np.ascontiguousarray(spin.transpose(1,0,2))
    read = a/w[:,None,:,:]
    eq = -DT*load*a.sum(axis=1)/(2.*mass*spin.imag)
    # Deflection under the quiescent load at the midpoint of the step.
    gap = seat-np.einsum('jicn,jcn->ji',read,eq*spin.real)
    D = a.reshape(nw,m,-1)
    gram = (.5*DT/mass)*(D@D.transpose(0,2,1))
    # Solve for the vertical component of each normal reaction, so
    # the head inertia enters as a common rank-one term.
    gram /= vo[:,:,None]*vo[:,None,:]
    stats = np.array([head.mass,head.weight,head.rest,mass,load,c,power,limit,
                      side if faces==1 else 0.])
    operator = seated_operator(a,w,mass,load,vo,seat,c,power,head)
    return a,read,eq,gap,seat,vo,gram,spin,operator,stats


EMPTY = (np.empty((0,0,0,0)),np.empty((0,0,0,0)),np.empty((0,0,0)),
         np.empty((0,0)),np.empty((0,0)),np.empty((0,0)),np.empty((0,0,0)),
         np.empty((0,0,0),np.complex128),np.empty((0,0,0),np.complex128),np.empty(0))

@njit(cache=CACHE,fastmath=True)
def reactions(memory,idx,mat,gram,shared):
    # Each active normal solves a local dashpot implicitly, given the
    # midpoint velocity of the *same* vibrating unison and head. No contact
    # is allowed to pull a string when it oscillates away from the wool.
    rhs,diag,active,F,H = memory[:5]
    nw,count = F.shape
    for it in range(10):
        u = v = 0.
        for j in range(nw):
            m = 0
            for k in range(count):
                if active[j,k]!=0.:
                    mat[m,m] = diag[j,k]
                    idx[m] = k
                    m += 1
                    F[j,k] = rhs[j,k]
                else:
                    F[j,k] = H[j,k] = 0.
            b,c = ribbon.local(m,idx,mat,gram[j],F[j],H[j])
            u += b
            v += c
        mean = shared*u/(1.+shared*v)
        update = False
        total = 0.
        for j in range(nw):
            for i in range(count):
                if active[j,i]:
                    a = F[j,i]-mean*H[j,i]
                    if a< -1.e-12:
                        active[j,i] = 0.
                        update = True
                    F[j,i] = max(0.,a)
                    total += F[j,i]
        if update:
            continue
        for j in range(nw):
            for i in range(count):
                if diag[j,i]<=0. or active[j,i]:
                    continue
                z = rhs[j,i]-mean
                for k in range(count):
                    z -= gram[j,i,k]*F[j,k]
                if z>1.e-10:
                    active[j,i] = 1.
                    update = True
        if not update:
            return total
    raise ArithmeticError('Unresolved damper contact set')


@njit(cache=CACHE,fastmath=True)
def quiet(y,v,lo,hi,plan,force):
    """Reference under the same support motion, strings initially quiet.

    Approximate the unloaded path by a rigid wire at each measured seat.
    The mass still rebounds from the wool. Solve the scalar implicit drag
    law with nonnegative normal forces. Return VERTICAL reactions in N.
    """
    mass,weight,rest,mm,load,c,power,limit,side = plan[-1]
    vo,seat = plan[5],plan[4]
    nw,count = vo.shape
    speed = (hi-lo)/DT
    vh = v-.5*DT*(weight/mass+2.5*v)
    supported = (hi>0. and vh<=speed and
                 (y<=lo+1.e-11 or y+.5*DT*v<.5*(lo+hi)))
    for rep in range(2):
        mid = .5*(lo+hi) if supported else y+.5*DT*v
        w = speed if supported else vh
        shared = 0. if supported else .5*DT/mass
        prev = 0.
        for iteration in range(2+nw*count):
            u = d = 0.
            for j in range(nw):
                for i in range(count):
                    a = vo[j,i]
                    x = max(0.,1.-a*mid/seat[j,i])
                    if x<=0.:
                        force[j,i] = 0.
                        continue
                    b = c*math.sqrt(x)*a*a
                    f = a*load*x**power-b*w
                    force[j,i] = max(0.,f-b*prev)
                    if f>b*prev:
                        u += f
                        d += b
            total = u/(1.+shared*d)
            delta = shared*total
            if abs(delta-prev)<1.e-15:
                break
            prev = delta
        if not supported or vh+.5*DT*total/mass<=speed:
            break
        supported = False
    if supported:
        y,v = hi,speed
    else:
        new = 2.*vh-v+DT*total/mass
        y += .5*DT*(v+new)
        v = new
        if hi>0. and y<hi:
            y,v = hi,max(speed,v)
    if y>=.0065:
        y,v = .0065,min(v,0.)
    return y,v,total


@njit(cache=CACHE,fastmath=True)
def planes(spin):
    # Both polarisations remain independent. Real displacement and velocity
    # coordinates are contiguous along each row during a block of contact.
    nw,_,nn = spin.shape
    z = spin.reshape(nw,2*nn)
    return (np.empty((nw,2*nn)),np.empty((nw,2*nn)),
            np.ascontiguousarray(z.real),np.ascontiguousarray(z.imag))


@njit(cache=CACHE,fastmath=True)
def enter(z,h,layers):
    q,p,_,_ = layers
    for j in range(len(z)):
        n = z.shape[1]
        for k in range(n):
            q[j,k],p[j,k] = z[j,k].real,z[j,k].imag
            q[j,n+k],p[j,n+k] = h[j,k].real,h[j,k].imag


@njit(cache=CACHE,fastmath=True)
def leave(z,h,layers):
    q,p,_,_ = layers
    for j in range(len(z)):
        n = z.shape[1]
        for k in range(n):
            z[j,k] = complex(q[j,k],p[j,k])
            h[j,k] = complex(q[j,n+k],p[j,n+k])


@njit(cache=CACHE,fastmath=True,inline="always")
def rotate(q,p,c,s,j):
    for k in range(q.shape[1]):
        x,y = q[j,k],p[j,k]
        u,v = c[j,k],s[j,k]
        q[j,k],p[j,k] = x*u-y*v,x*v+y*u


@njit(cache=CACHE,fastmath=True)
def contact(layers,y,v,lower,lower_next,plan,memory,idx,mat,B):
    a,read,eq,gap,seat,angle,gram,spin,operator,param = plan
    mass,weight,rest,mm,load,c,power,limit,side = param
    q,p,co,si = layers
    nw,nn = q.shape
    count = a.shape[1]
    basis = a.reshape(nw,count,nn)
    points = read.reshape(nw,count,nn)
    rhs,diag,active,F,_,base = memory
    if B>=0.:
        gap = seat
    # Free string rotation on the two sides of an impulse. In the middle
    # apply the nonlinear elastic reaction and the implicit viscous force.
    for j in range(nw):
        rotate(q,p,co,si,j)
    speed = (lower_next-lower)/DT
    supported = lower_next>0. and (y<=lower+1.e-11 or y+.5*DT*v<.5*(lower+lower_next))
    vh = v-.5*DT*(weight/mass+2.5*v)
    if supported and vh>speed:
        supported = False
    total = grip = 0.
    for test in range(2):
        shared = 0. if supported else .5*DT/mass
        mid = .5*(lower+lower_next) if supported else y+.5*DT*v
        vh0 = speed if supported else vh
        grip = 0.
        for j in range(nw):
            for i in range(count):
                l = angle[j,i]
                d = gap[j,i]-l*mid
                vel = -l*vh0
                for k in range(nn):
                    d += points[j,i,k]*q[j,k]
                    vel -= basis[j,i,k]*p[j,k]
                if d<=0.:
                    active[j,i] = diag[j,i] = 0.
                    continue
                ratio = d/seat[j,i]
                g = math.sqrt(ratio)
                grip += g
                diag[j,i] = 1./(c*g*l*l)
                rhs[j,i] = (load*ratio**power/(c*g)+vel)/l
                if B>0.:
                    # Impulse is proportional to F - base. Shift the
                    # mobility of the reference force to the RHS.
                    for k in range(count):
                        rhs[j,i] += gram[j,i,k]*base[j,k]
                active[j,i] = 1. if rhs[j,i]>0. else 0.
        if grip:
            total = reactions(memory,idx,mat,gram,shared)
        else:
            total = 0.
        # The tray underneath can only push. A rising string can lift
        # the head off the cushion including during partial pedalling.
        if not supported or vh+.5*DT*total/mass<=speed:
            break
        supported = False
    if supported:
        y,v = lower_next,speed
    else:
        new = 2.*vh-v+DT*total/mass
        y += .5*DT*(v+new)
        v = new
        if lower_next>0. and y<lower_next:
            y,v = lower_next,max(speed,v)
    if y>=.0065:
        y,v = .0065,min(v,0.)
    for j in range(nw):
        if total>0. or B>0.:
            for i in range(count):
                f = F[j,i] if total>0. else 0.
                J = DT*(f-base[j,i])/(mm*angle[j,i])
                if J!=0.:
                    for k in range(nn):
                        p[j,k] += J*basis[j,i,k]
        rotate(q,p,co,si,j)
    return y,v,total,grip/(nw*count)

def diagnostics(plan,steps,init=None,release=None):
    """Record a short mechanical experiment at the audio rate, isolated
    from room and bridge. Useful for equilibrium and free-fall checks."""
    a,read,eq,gap,seat,angle,gram,spin,operator,param = plan
    nw,count,_,nn = a.shape
    if init is None:
        s = eq.astype(complex)
        y,v = 0.,0.
    else:
        y,v,s = init
        s = np.array(s,dtype=complex)
    if release is None:
        release = np.zeros(steps+1)
    return _record(s[:,0].copy(),s[:,1].copy(),y,v,plan,release)


@njit(cache=CACHE)
def _record(z,h,y,v,plan,support):
    a,read,eq,gap,seat,angle,gram,spin,operator,param = plan
    nw,count = angle.shape
    memory = np.zeros((6,nw,count))
    idx = np.empty(count,np.int64)
    mat = np.empty((count,count))
    m = len(support)-1
    out = np.zeros((m,8))
    layers = planes(spin)
    enter(z,h,layers)
    for t in range(m):
        y,v,F,grip = contact(layers,y,v,support[t],support[t+1],plan,memory,idx,mat,-1.)
        leave(z,h,layers)
        out[t,0],out[t,1],out[t,2],out[t,3] = y,v,F,grip
        for j in range(nw):
            for k in range(z.shape[1]):
                a1,b = z[j,k],h[j,k]
                out[t,4] += .5*param[3]*(abs(a1)**2+abs(b)**2)
                out[t,5] += .5*param[3]*(abs(a1-eq[j,0,k])**2+abs(b-eq[j,1,k])**2)
        out[t,6] = .5*param[0]*v*v+param[1]*y
        for j in range(nw):
            for i in range(count):
                d = gap[j,i]-angle[j,i]*y
                for k in range(z.shape[1]):
                    d += read[j,i,0,k]*z[j,k].real+read[j,i,1,k]*h[j,k].real
                out[t,7] += param[4]*seat[j,i]*max(0.,d/seat[j,i])**(param[6]+1.)/(param[6]+1.)
    return out

@njit(cache=CACHE,fastmath=True)
def activate(active,hit,b,reference,motion,lower,live,state,plan):
    if not active:
        state[0] = state[5] = 0.
        return False
    # Enter the sample-rate solver just before the nominal landing.
    # Return to the modal tail once the support is clear or stationary.
    h = reference[b]
    if hit:
        state[0] = state[5] = 0.
        return False
    if state[0]<0.:
        if lower[b]<=0. or not live:
            return False
        state[0] = state[5] = 0.
    if h>.0014 and lower[b]>.0013:
        state[0] = state[5] = 0.
        return False
    if state[0]==0. and b and h<.0013 and live:
        state[1],state[2] = motion[b-1,0],motion[b-1,1]
        state[3],state[4] = state[1],state[2]
        state[0] = 1.
    return state[0]>0.


@njit(cache=CACHE,fastmath=True)
def above_strings(z,h,y,v,y0,v0,low,high,plan):
    """Sufficient clearance for the next 48 samples, never a level gate.

    The head cannot pass through a raised support. Allow also for a
    half sample of free fall at the fastest possible incoming speed.
    In free rotation each complex amplitude is constant. Bound absolute
    displacement at each felt face by the norm of all modes on its wire.
    """
    p = plan[-1]
    gravity = p[1]/p[0]
    speed = max(0.,-v,-v0)+.001*gravity
    rail = min(low,high,y,y0)
    # With no reaction the largest possible downward acceleration is g
    # while descending. Drag opposes the fall. Clip any upward velocity
    # in the bound in case the head meets the fixed upper stop.
    ball = min(y+.001*min(v,0.),y0+.001*min(v0,0.))-.5e-6*gravity
    margin = max(rail,ball)-.5*DT*speed-1.e-10
    if margin<=0.:
        return False
    read,seat,angle = plan[1],plan[4],plan[5]
    for j in range(z.shape[0]):
        energy = 0.
        for n in range(z.shape[1]):
            a,b = z[j,n],h[j,n]
            energy += a.real*a.real+a.imag*a.imag+b.real*b.real+b.imag*b.imag
        for i in range(seat.shape[1]):
            gap = angle[j,i]*margin-seat[j,i]
            if gap<=0.:
                return False
            norm = 0.
            for n in range(z.shape[1]):
                norm += read[j,i,0,n]**2+read[j,i,1,n]**2
            if energy*norm>=gap*gap:
                # Sharper per-mode triangle bound near the wool. Once
                # the sum reaches the clearance no more work is needed.
                reach = 0.
                for n in range(z.shape[1]):
                    u,w = z[j,n],h[j,n]
                    reach += (abs(read[j,i,0,n])*math.sqrt(u.real*u.real+u.imag*u.imag)
                             +abs(read[j,i,1,n])*math.sqrt(w.real*w.real+w.imag*w.imag))
                    if reach>=gap:
                        return False
    return True


@njit(cache=CACHE,fastmath=True,inline='always')
def airborne(y,v,lo,hi,g):
    speed = (hi-lo)/DT
    vh = v-.5*DT*(g+2.5*v)
    if vh<=speed and (y<=lo+1.e-11 or y+.5*DT*v<.5*(lo+hi)):
        y,v = hi,speed
    else:
        new = 2.*vh-v
        y += .5*DT*(v+new)
        v = new
        if y<hi:
            y,v = hi,max(speed,v)
    if y>=.0065:
        y,v = .0065,min(v,0.)
    return y,v


@njit(cache=CACHE,fastmath=True)
def block(b,z,h,prop,plan,state,lower,motion,workspace,indices,mat,load,
          wave,nut,slopes,slope,end_ratio,h_out,absorb,lateral,layers):
    # Work in the difference from the same moving action on unplayed
    # wires. No previous strike must mean no new note on the next pedal.
    par = plan[-1]
    nw,nn = z.shape
    steps = 48
    prev = lower[b-1]
    inc = (lower[b]-prev)/steps
    y,v,y0,v0 = state[1],state[2],state[3],state[4]
    grip = Force = 0.
    clear = above_strings(z,h,y,v,y0,v0,prev,lower[b],plan)
    spin = plan[7]
    # Free flight with the tray down never spends the loaded dwell.
    enter(z,h,layers)
    q0,p0,co,si = layers
    seated_now = not clear and prev<=0. and inc==0.
    for i in range(steps):
        at = steps*b+i
        main = cap = side = 0.
        for j in range(nw):
            for n in range(nn):
                p = load[j,n]*(q0[j,n]+h_out*q0[j,nn+n])
                main += p
                if len(lateral):
                    side += load[j,n]*q0[j,nn+n]
                if len(nut):
                    cap += end_ratio[n]*p
                if n<len(slope):
                    slopes[n,i] += p*slope[n]
        wave[at] = main
        if len(lateral):
            lateral[at] += side
        if len(nut):
            nut[at] = cap
        if clear:
            y,v = airborne(y,v,prev,prev+inc,par[1]/par[0])
            y0,v0 = airborne(y0,v0,prev,prev+inc,par[1]/par[0])
            for j in range(nw):
                rotate(q0,p0,co,si,j)
                rotate(q0,p0,co,si,j)
            prev += inc
            continue
        y0,v0,B = quiet(y0,v0,prev,prev+inc,plan,workspace[5])
        y,v,F,g = contact(layers,y,v,prev,prev+inc,plan,workspace,indices,mat,B)
        Force += F
        # Only change solvers after *every* bearing face has remained
        # loaded. A quiet head can conceal an intermittently bouncing
        # strand, in particular in the low trichords.
        if seated_now:
            if F<=0. or abs(y)>.42*par[2] or abs(v)>.02:
                seated_now = False
            else:
                for j in range(nw):
                    for l in range(workspace.shape[2]):
                        q = workspace[3,j,l]/(plan[5][j,l]*par[4])
                        if q<.08 or q>1.92:
                            seated_now = False
        grip += g
        prev += inc
    leave(z,h,layers)
    grip /= steps
    for j in range(nw):
        for n in range(nn):
            z[j,n] *= abs(prop[0,j,n])
            h[j,n] *= abs(prop[1,j,n])
            if par[8]:
                # Flat pads have no transverse wedging. Retain only a
                # small linear tangential shear during contact.
                h[j,n] *= math.exp(-par[8]*grip*(absorb[j,0,n]+absorb[j,1,n]))
    state[1],state[2],state[3],state[4] = y,v,y0,v0
    motion[b,0],motion[b,1],motion[b,2] = y,v,Force/steps
    if seated_now:
        state[5] += 1.
    else:
        state[5] = 0.
    if par[7] and state[5]>=par[7]:
        state[0] = -1.
    else:
        state[0] += 1.
    return grip
