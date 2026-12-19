"""Two transverse polarisations of stiff unisons driven by one wool crown.
Coordinates are omega*displacement - i*velocity in SI. The real component,
multiplied by the characteristic impedance, gives the transverse bridge force.
Modal envelopes use 1 ms steps. Resolve each impact at 96 kHz.
"""
from dataclasses import dataclass
import os
from functools import lru_cache
import math

import numpy as np
from numba import njit

import dampers
import axial
import felt
import ribbon
import landing
import bridge_return
import piano
import standard
import stretch

SR = 48000
BLOCK = 48
SUB = 2
DT = 1./(SUB*SR)


@dataclass(frozen=True)
class Voice:
    # Multipliers relative to the felt measurements at C2, C4 and C7.
    felt: tuple = (1.,1.,1.)
    memory: float = .30
    recovery: float = .00022
    width: float = .009
    shift: float = 0.
    freshness: float = .32
    spread: float = .75
    split: float = .65
    angle: float = .18
    loss: float = 1.
    mobility: float = 1.
    contact: float = 1./3
    wool: float = 1.
    sideways: float = .45
    # Optional projected point for a separate treble regulation experiment.
    # The fixed study remains available by leaving this tuple empty.
    upper: tuple = ()
    longitudinal: float = 0.
    axial_loss: float = .014
    glide: float = 0.
    voicing: tuple = ()
    core: float = 0.
    compact: float = 0.
    layer: float = 1.
    # Separate the direction of force sensitivity from the mobile axis.
    horizontal: float | None = None
    upper_mobility: float = 1.
    tilt_loss: float = 0.
    centre: float = 0.
    # 0 applies the extra conductance to every high-frequency partial.
    # 1 applies it to the short strings on the treble bridge alone.
    station: float = 0.
    bottom_loss: float = 1.
    transition: tuple = (224.,975.)  # effective bridge loading regions, Hz
    h_ratio: float = .065
    abel: bool = False
    implicit: bool = False
    tau_scale: float = 1.
    # Endpoint values at the long bass bridge, with a smooth transition
    # through the lower tenor. Tuple = angle, projection, detune, split.
    bass_axes: tuple = ()
    bass_damping: float = 1.
    bass_power: float = 1.
    # Fraction between the dotted and solid contemporary examples
    # in H.A. Conklin's Fig. 11. None keeps the earlier regulation.
    striking_line: float | None = None
    # Residual bedding of each string into the felt, metres rms.
    bedding: float = 0.
    treatment: float = 0.
    # Optional actual rotating assembly. Nominal pressed wool in kg/m3.
    pressed_density: float = 0.
    wood_density: float = 780.
    shear_drive: float = 0.
    # Optional elastic path from the agraffe or capo to the rim.
    # Transmissibility, corner (Hz), damping ratio, delay (ms).
    bearing: tuple = ()
    # Unresolved action-to-case force, fraction of the hammer force.
    case: float = 0.
    restraint: tuple = ()  # agraffe, capo, bridge. Empty uses simple hinges.
    winding: tuple = ()    # helical packing and bending contribution
    trim: tuple = ()       # loaded tuning adjustment, cents
    shank: tuple = ()      # bending modulus, loss factor, upper mode frequency
    crown_force: tuple = ()  # whole hammer at 0.35 mm compression, N
    crown_power: tuple = ()  # dimensionless power of compression
    # Weight given to the installed strike along the fixed effective scale.
    # Empty preserves the first regulation. One constant or nine stations.
    strike_blend: tuple = ()
    # Optional model for neighbouring grooves under a single felt.
    # Fraction of elastic correction, footprint radius (mm) on a 1 mm wire.
    footprint_spread: tuple = ()
    # Odd site count on the parabolic crown. Zero selects uniform contact.
    contact_sites: int = 0
    roll: float = 1.  # ratio of installed horizontal lever arm when available
    landing: tuple = ()  # damping ratio, force exponent, strips, dwell ms, shear
    axial_terms: int = 36
    recoverable: bool = False  # delayed fibre compression, unilateral branches
    mounted: bool = False  # independent lengths and strike points from Members.json
    fast_fibres: tuple = ()  # force ratio at 0.35 mm, exponent, relaxation (s)
    surface_grade: tuple = ()  # short-memory force multipliers at felt.STATIONS
    feedback: tuple = ()  # retained poles per carrier, frequency ceiling in Hz
    # Optional acoustic scale experiment. Leave both empty to follow the
    # original assembly exactly. Each nonempty tuple has one value per key.
    length_ratio: tuple = ()  # ratio of free span to installed free span
    strike_offset: tuple = ()  # metres towards bridge, after length change


def hammer(key,voice):
    # Chaigne & Askenfelt examples (C2,C4,C7), per string. Interpolate the
    # FORCE at 0.25 mm. K itself has different units for different exponents!
    p = np.array([2.3,2.5,3.0])
    knots = [36,60,96]
    K = np.array([4.e8,4.5e9,1.e12])
    exponent = np.interp(key,knots,p)
    reference = .00025
    load = np.exp(np.interp(key,knots,np.log(K*reference**p*np.array(voice.felt))))
    if voice.voicing:
        load *= np.exp(np.interp(key,[21,36,48,60,69,76,84,91,96,108],np.log(voice.voicing)))
    mass = standard.hammer(key)[0]
    if voice.pressed_density:
        from assembly import inertia
        mass = inertia(key,voice.pressed_density,voice.wood_density)[2]
    if voice.crown_force or voice.crown_power:
        if voice.abel or voice.voicing or not voice.implicit:
            raise ValueError('Choose a single dynamic hardness law')
        from felt import graded
        K,p = graded(key,len(fixed()[0][key]),voice.crown_force,voice.crown_power)
        return mass,K,p
    return mass,load/reference**exponent,exponent


@lru_cache(1)
def fixed():
    keys = piano.strings()
    rows = standard.fit(keys)
    tuning = stretch.estimate(keys,rows)
    return keys,stretch.retension(keys,rows,tuning),tuning


@lru_cache(12)
def scale_for(restraint,winding=(),trim=(),mounted=False,ratios=(),offsets=()):
    if mounted:
        from spans import tune
        return tune(fixed()[0],restraint,winding,trim,ratios,offsets)
    if ratios or offsets:
        raise ValueError('Length and strike deltas require mounted strings')
    if not trim and not winding and not any(restraint):
        return fixed()
    from terminations import retune
    return retune(fixed()[0],restraint or (0.,0.,0.),winding,trim)


def regulated(voice,trim=True):
    if voice.mounted and (not voice.restraint or voice.upper or
                          voice.striking_line is not None or voice.strike_blend):
        raise ValueError('Use only installed strike points with restrained, mounted wires')
    return scale_for(voice.restraint,voice.winding,voice.trim if trim else (),voice.mounted,
                     voice.length_ratio,voice.strike_offset)


def partials(k,voice,n):
    """Centre frequencies, stiffness and loss factors at a bridge port."""
    keys,rows,_ = regulated(voice)
    m = keys[k][0]
    row = rows[m['member']]
    L,p,mu,f,T,B = row
    if voice.mounted:
        import spans
        rows = spans.course(keys[k],rows)
        if m['wrap_mm'] is None:
            z = spans.uniform(rows,m['front_kind']=='capo',voice.restraint,len(n),
                              (0.,)*len(rows))
            freq = z.omega.mean(0)/(2*np.pi)
            return freq,(z.impedance**2).mean(0)/(mu*L),z
        fields = spans.wound(keys[k],rows,voice)
        omega = np.mean([u.omega[:len(n)] for u in fields],axis=0)
        force = np.mean([u.impedance[:len(n)]**2 for u in fields],axis=0)
        return omega/(2.*np.pi),force/(mu*L),fields
    if voice.winding and m['wrap_mm'] is not None:
        from winding import get
        fields = [get(w,rows[w['member']],voice.restraint or (0.,0.,0.),voice.winding)
                  for w in keys[k]]
        omega = np.mean([u.omega[:len(n)] for u in fields],axis=0)
        force = np.mean([u.impedance[:len(n)]**2 for u in fields],axis=0)
        return omega/(2.*np.pi),force/(mu*L),fields
    if voice.restraint:
        from terminations import centre
        z = centre(m['member'],tuple(row),m['front_kind']=='capo',voice.restraint,len(n))
        return z.omega[0]/(2*np.pi),z.impedance[0]**2/(mu*L),z
    return f*n*np.sqrt((1.+B*n*n)/(1.+B)),T/L*(1.+B*n*n),None


@lru_cache(1)
def verify_geometry():
    keys,rows,tuning = fixed()
    for a,b in zip(standard.fit(keys),rows):
        assert a[:3]==b[:3] and math.isclose(a[4]*a[5],b[4]*b[5],rel_tol=1.e-12)
    assert tuning[48]==0 and len(rows)==243
    return True


@njit(fastmath=True,cache=bool(os.environ.get("NUMBA_CACHE_DIR")))
def _sum_tone(dst,nut,at,basis,start,change,limit,end_ratio):
    # Interpolate the rotating envelope once for both end reactions.
    # Even partials have opposite signs at the two supports.
    for n in range(limit):
        z,d = start[n],change[n]
        if abs(z.real)+abs(z.imag)+abs(d.real)+abs(d.imag)<1.e-10:
            continue
        sign = end_ratio[n]
        if len(nut):
            for s in range(BLOCK):
                a = s*(1./BLOCK)
                w = ((z.real+a*d.real)*basis[0,n,s]-(z.imag+a*d.imag)*basis[1,n,s])
                dst[at+s] += w
                nut[at+s] += sign*w
        else:
            for s in range(BLOCK):
                a = s*(1./BLOCK)
                dst[at+s] += ((z.real+a*d.real)*basis[0,n,s]
                              -(z.imag+a*d.imag)*basis[1,n,s])


@njit(fastmath=True,nogil=True,cache=bool(os.environ.get("NUMBA_CACHE_DIR")))
def _simulate(height,arrivals,speeds,runup,profiles,weights,choice,hammer_mass,stiff,exponent,
              memory,relaxation,core,firm,dense,prop,step,coupling,contact,push,
              load,basis,unwind,points,gaps,absorb,h_loss,h_out,slope,ea,ax_modes,glide,return_map,end_ratio,
              implicit,response,readback,visco,bearing,exchange,interval,flex,compliance,surface,headpath,support,damper,rock,recoverable,extra):
    m = len(height)
    long = np.zeros(BLOCK*m)
    nut = np.zeros(BLOCK*m if bearing else 0)
    lateral = np.zeros(BLOCK*m if rock else 0)
    noop = np.empty(0)
    bending = np.zeros(flex.shape[1],np.complex128)
    axial_state = np.zeros((len(ax_modes),2))
    slopes = np.zeros((len(slope),BLOCK))
    long_stop = 0
    nw,nn = load.shape
    storage = np.zeros(return_map.shape[:2],np.complex128)
    scratch = np.empty(return_map.shape[1],np.complex128)
    unit = 1./math.sqrt(nw)
    z = np.zeros((nw,nn),np.complex128)
    h = np.zeros_like(z)
    wave = np.zeros(BLOCK*m)
    impulse = np.zeros(BLOCK*m)
    history = np.zeros(nw)
    work = np.zeros((8,nw))
    stats = np.zeros((len(arrivals),6))
    delivered = np.zeros((len(arrivals),nw))
    profile = profiles[0]
    weight = weights[0]
    first = np.zeros(nn,np.complex128)
    delta = np.zeros_like(first)
    side = np.zeros_like(first)
    initial_side = np.zeros_like(first)
    increment = np.zeros_like(first)
    grip = np.zeros((nw,2))
    trace = np.zeros((m,4))
    count = surface[0].shape[1]
    site = np.zeros((8,nw,count))
    matrix = np.empty((count,count))
    idxs = np.empty(count,np.int64)
    pads = damper[4].shape[1]
    layers = landing.planes(damper[7])
    mixing = np.zeros(2*nw,np.complex128)
    state = np.zeros(6)
    cell = np.zeros((6,nw,pads))
    indices = np.empty(pads,np.int64)
    local_matrix = np.empty((pads,pads))
    hit = 0
    active = False
    hammer = False
    v = y = 0.
    stop = 0
    full = nn
    for b in range(m):
        at = b*BLOCK
        collision = hammer or (hit<len(arrivals) and arrivals[hit]<at+BLOCK)
        land = pads>0 and landing.activate(active,collision,b,height,headpath,support,
                                            b>0 and trace[b-1,0]>1.e-10,state,damper)
        if not active and not collision:
            if b<long_stop:
                slopes[:,:] = 0.
                axial.vibrate(slopes,ax_modes,axial_state,long,at,ea)
            continue
        # A new hammer can excite every mode, including retired ones.
        if collision or land:
            nn = full
        # At the block start retain each partial's complex coherent amplitude.
        first[:] = 0.
        if rock:
            initial_side[:] = 0.
        for j in range(nw):
            for n in range(nn):
                first[n] += (z[j,n]+h_out*h[j,n])*load[j,n]
                if rock:
                    initial_side[n] += h[j,n]*load[j,n]
        if len(exchange) and b%interval==interval//2:
            # Complex bridge forces at the midpoint of a scattering step.
            for n in range(min(nn,len(exchange))):
                exchange[n,b//interval] = first[n]
        bend = 0.
        if glide[0]!=0.:
            for n in range(len(slope)):
                r = first[n]*slope[n]
                bend += r.real*r.real+r.imag*r.imag
        if collision:
            active = True
            slopes[:,:] = 0.
            for idx in range(at,at+BLOCK):
                if hit<len(arrivals) and idx==arrivals[hit]:
                    hammer = True
                    # The action can shift between blows, including two
                    # strikes on a still vibrating unison.
                    profile = profiles[choice[hit]]
                    weight = weights[choice[hit]]
                    bending[:] = 0.
                    history[:] = 0.
                    work[:,:] = 0.
                    site[:,:,:] = 0.
                    # Arrive at y=0 with the requested speed on an idle
                    # wire. A vibrating unison is free to meet us earlier
                    # or later. Never start a restrike inside the wool.
                    t = runup[hit]/SR
                    v = speeds[hit]+9.80665*t
                    y = -t*(speeds[hit]+.5*9.80665*t)
                    stop = idx+runup[hit]+576
                    hit += 1
                for sub in range(SUB):
                    if hammer and (idx>=stop or (v<0. and y<-.0015)):
                        hammer = False
                    bridge = total = cap = 0.
                    if implicit and hammer:
                        for j in range(nw):
                            for n in range(nn):
                                if sub==0:
                                    part = (z[j,n].real+h_out*h[j,n].real)*load[j,n]
                                    bridge += part
                                    if rock:
                                        lateral[idx] += h[j,n].real*load[j,n]
                                    if bearing:
                                        cap += end_ratio[n]*part
                                    if n<len(slope):
                                        slopes[n,idx-at] += part*slope[n]
                                h[j,n] *= step[1,j,n]
                        if sub==0:
                            wave[idx] = bridge
                            if bearing:
                                nut[idx] = cap
                        if count:
                            total,x,y,v = ribbon.advance(z,step[0],work,profile,weight,
                                hammer_mass,visco,DT,v,y,bending,flex,compliance,surface,
                                site,idxs,matrix,recoverable,extra)
                        else:
                            total,x,y,v = felt.advance(z,step[0],response,contact,readback,work,
                                profile,weight,hammer_mass,stiff,exponent,core,firm,dense,visco,DT,v,y,bending,flex,compliance,recoverable)
                        impulse[idx] += total/SUB
                        for j in range(nw):
                            delivered[hit-1,j] += DT*work[3,j]
                        stats[hit-1,0] = max(stats[hit-1,0],total)
                        if total>1.e-3:
                            stats[hit-1,1] = (idx-arrivals[hit-1]+(sub+1.)/SUB)/SR
                        stats[hit-1,2] = max(stats[hit-1,2],x)
                        stats[hit-1,3] += DT*total
                        stats[hit-1,4] = v
                        stats[hit-1,5] += DT*total*y
                        continue
                    for j in range(nw):
                        x = 0.
                        if hammer:
                            for n in range(nn):
                                x += z[j,n].real*contact[j,n]
                        force = 0.
                        if hammer:
                            u = max(0.,(y-x)*40000.)
                            i = int(u)
                            if i>=240:
                                raise ArithmeticError("Hammer leaves the projected wool range")
                            d = profile[j,i+1]-profile[j,i]
                            compression = profile[j,i]+(u-i)*d
                            # The denser inner layer supports a larger share
                            # at strong strokes. Exponent increases gradually.
                            elastic = compression**exponent*(1.+core*compression**2)
                            if compression>firm:
                                # Unilateral compression of the previously
                                # slack, more densely packed inner fibres.
                                elastic += dense*(compression-firm)**2.35
                            force = (stiff*weight[j]*max(0.,elastic-memory*history[j])
                                     *max(0.,40000*d))
                            history[j] += relaxation*(elastic-history[j])
                            stats[hit-1,2] = max(stats[hit-1,2],compression)
                            total += force
                            delivered[hit-1,j] += DT*force
                        for n in range(nn):
                            if sub==0:
                                part = (z[j,n].real+h_out*h[j,n].real)*load[j,n]
                                bridge += part
                                if rock:
                                    lateral[idx] += h[j,n].real*load[j,n]
                                if bearing:
                                    cap += end_ratio[n]*part
                                if n<len(slope):
                                    slopes[n,idx-at] += part*slope[n]
                            z[j,n] = (z[j,n]-1j*force*push[j,n])*step[0,j,n]
                            h[j,n] *= step[1,j,n]
                    if sub==0:
                        wave[idx] = bridge
                        if bearing:
                            nut[idx] = cap
                    if hammer:
                        impulse[idx] += total/SUB
                        v -= DT*(total/hammer_mass+9.80665)
                        y += DT*v
                        stats[hit-1,0] = max(stats[hit-1,0],total)
                        if total>1.e-3:
                            stats[hit-1,1] = (idx-arrivals[hit-1]+(sub+1.)/SUB)/SR
                        stats[hit-1,3] += DT*total
                        stats[hit-1,4] = v
                        stats[hit-1,5] += DT*total*y
        # Head gap is relative to the static seat. Estimate the fraction of
        # a cycle touching each pad from the displacement variance there.
        if land:
            slopes[:,:] = 0.
            trace[b,1] = landing.block(b,z,h,prop,damper,state,support,headpath,cell,
                indices,local_matrix,load,wave,nut,slopes,slope,end_ratio,h_out,absorb,lateral,layers)
        # block() can complete the dwell on this step. It already advanced
        # all modes by 48 samples, so the seated propagator starts *next* ms.
        seated = (not land and pads>0 and state[0]<0. and support[b]<=0. and
                  height[b]<damper[-1][2] and not collision)
        if seated:
            landing.seated(z,h,prop,nn,damper,absorb,mixing)
            trace[b,1] = 1.
        damping = not (land or seated) and height[b]<.003
        delta[:] = 0.
        side[:] = 0.
        for j in range(nw):
            if damping:
                for a in range(2):
                    variance = 0.
                    for n in range(nn):
                        q = z[j,n]
                        variance += (q.real*q.real+q.imag*q.imag)*points[j,a,n]
                    swing = math.sqrt(variance)
                    gap = height[b]-gaps[j,a]
                    # Uniform phase, cos(theta)>gap/amplitude.
                    if gap <= -swing:
                        duty = 1.
                    elif gap >= swing:
                        duty = 0.
                    else:
                        duty = math.acos(gap/swing)/math.pi
                    press = max(0.,swing-gap)/gaps[j,a]
                    grip[j,a] = duty*min(1.25,math.sqrt(press))
                    trace[b,1] += grip[j,a]/(2*nw)
            for n in range(nn):
                if not collision and not land and not seated:
                    z[j,n] *= prop[0,j,n]
                    h[j,n] *= prop[1,j,n]
                if damping:
                    g = grip[j,0]*absorb[j,0,n]+grip[j,1]*absorb[j,1,n]
                    if g>0.:
                        z[j,n] *= math.exp(-g)
                        h[j,n] *= math.exp(-g*h_loss)
                delta[n] += z[j,n]
                side[n] += h[j,n]
        maxvel = 0.
        live = 1
        for n in range(nn):
            # Two passive principal mobilities at the bridge. The coherent
            # part radiates promptly. Opposed phases leave a slower aftersound.
            if n<len(return_map):
                common,cross,stored = bridge_return.apply(return_map,storage,scratch,n,
                                            delta[n],side[n],unit,unwind[n])
                maxvel = max(maxvel,stored)
                if stored>1.e-24:
                    live = n+1
            else:
                common = coupling[0,n]*delta[n]+coupling[1,n]*side[n]
                cross = coupling[1,n]*delta[n]+coupling[2,n]*side[n]
            final = sideways = 0.j
            turn = 1.+0.j
            if bend>1.e-15:
                # Norm-preserving midpoint rotation for mean tension shift.
                a0 = bend*glide[n]*.5
                turn = complex(1.,a0)/complex(1.,-a0)
            for j in range(nw):
                z[j,n] = (z[j,n]-common)*turn
                h[j,n] = (h[j,n]-cross)*turn
                a,c = z[j,n],h[j,n]
                if b%128==0 and (abs(a.real)+abs(a.imag)+abs(c.real)+abs(c.imag))<1.e-21:
                    z[j,n] = 0.j
                    h[j,n] = 0.j
                final += load[j,n]*(a+h_out*c)
                if rock:
                    sideways += load[j,n]*c
                energy = a.real*a.real+a.imag*a.imag+c.real*c.real+c.imag*c.imag
                maxvel = max(energy,maxvel)
                trace[b,0] += energy
                if energy>1.e-24:
                    live = n+1
            delta[n] = final*unwind[n]-first[n]
            if rock:
                increment[n] = sideways*unwind[n]-initial_side[n]
            if n==0:
                trace[b,2],trace[b,3] = final.real,final.imag
        if not collision and not land:
            _sum_tone(wave,nut,at,basis,first,delta,nn,end_ratio)
            if rock:
                _sum_tone(lateral,noop,at,basis,initial_side,increment,nn,end_ratio)
            # At a passive bridge each partial can only lose energy before
            # the next collision. Retire the suffix below 1 pm/s in both
            # polarisations. Leave no stale phasors for the next hammer.
            if live<nn:
                z[:,live:nn] = 0.j
                h[:,live:nn] = 0.j
                nn = live
        if len(slope):
            if maxvel>1.e-7 or collision:
                long_stop = b+180
            if b<long_stop:
                if not collision and not land:
                    for n in range(len(slope)):
                        x0,x1 = first[n]*slope[n],delta[n]*slope[n]
                        for i in range(BLOCK):
                            w0 = i*(1./BLOCK)
                            slopes[n,i] = ((x0.real+w0*x1.real)*basis[0,n,i]
                                         -(x0.imag+w0*x1.imag)*basis[1,n,i])
                axial.vibrate(slopes,ax_modes,axial_state,long,at,ea)
        if not hammer and maxvel<1.e-22:
            active = False
            z[:,:] = 0.
            h[:,:] = 0.
            storage[:,:] = 0.
    return wave,impulse,stats,trace,long,nut,delivered,lateral


def air(omega,mu,d,mode_bend,wrapped):
    # Thin oscillatory boundary layer around a cylindrical wire. Bulk steel
    # hysteresis acts only on the bending fraction of the restoring energy.
    visc = 1.81e-5
    radius = d*.5
    b = np.sqrt(2*visc/(1.2*omega))
    fluid = 2*np.pi*visc*(1+2*radius/b)/mu
    bending = .5*omega*mode_bend/(1+mode_bend)*(.0012 if wrapped else .00032)
    # Dissipation at the two non-ideal bearings, including the copper wrap.
    bearing = .065+(.000038 if wrapped else .000012)*omega
    return fluid+bending+bearing


def reference_mobility(k,f):
    # Nominal conductance while testing the strings without a plate.
    return np.interp(f,[25,65,100,240,900,2500,8000,20000],
                     [.015,.12,.46,.56,.50,.43,.30,.22])*1.e-3


def coupling_gain(f,freq,voice):
    low,high = voice.transition
    hi = (1.-voice.station)/(1.+(high/freq)**4)+voice.station/(1.+(high/f)**4)
    root = 1.+(voice.bass_power-1.)/(1.+(f/low)**4)
    return root*voice.mobility*(1.+(voice.upper_mobility-1.)*hi)


def internal_loss(k,freq,omega,mu,wire,n,B,voice):
    x = air(omega,mu,wire['outside_mm']*.001,B*n*n,wire['wrap_mm'] is not None)
    d = voice.bottom_loss+(1.-voice.bottom_loss)/(1.+(53/k)**12)
    x += voice.tilt_loss*d*(1.-1/n**2)*(omega/(2*np.pi*1450.))**1.35
    return voice.loss*(1.+(voice.bass_damping-1.)/(1.+2**((k-54)/4)))*x


@lru_cache(88)
def installed_strike(k):
    """Longitudinal position along the actual bearing-to-pin chord."""
    group = fixed()[0][k]
    start = np.array([w['front_bearing'] for w in group])
    end = np.array([w['front_and_rear_bridge'][0] for w in group])
    contact = np.array([w['hammer']['point'] for w in group])
    a = end-start
    return float(np.mean(np.sum(a*(contact-start),axis=1)/np.sum(a*a,axis=1)))


def position(k,L,p,voice):
    # Only the experimental effective length coordinate, no mesh changes.
    if voice.striking_line is not None:
        u = voice.striking_line
        if not 0<=u<=1:
            raise ValueError("Contemporary striking ratio outside study")
        z = np.array([21,44,61,69,74,76,81,86,91,96,101,105,108])
        p0 = np.array([.122,.122,.12,.116,.115,.108,.100,.094,.087,.079,.072,.066,.060])
        p1 = np.array([.122,.122,.12,.116,.115,.108,.104,.101,.099,.091,.085,.082,.080])
        p = np.interp(k,z,p0*(1.-u)+p1*u)
    elif voice.upper:
        p = np.interp(k,[76,84,91,96,108],[p,*voice.upper])
    if voice.strike_blend:
        w = np.asarray(voice.strike_blend)
        if w.shape not in ((1,),(9,)) or not ((0.<=w)&(w<=1.)).all():
            raise ValueError("Expected one or nine strike position weights in [0,1]")
        m = w[0] if len(w)==1 else np.interp(k,[21,40,45,55,69,76,88,96,108],w)
        p += m*(installed_strike(k)-p)
    if p*L < .5*voice.width*2**((60-k)/75) or p>=.5:
        raise ValueError("Projected crown overhangs the speaking length")
    return p


def rocking_operator(admittance,rate,count,lever):
    """Exact free envelope advance of a reciprocal, complex 2 by 2 load.

    The same scale acts on lateral excitation and reaction. For lever=1
    the work arm is that of the installed beam section. No axis angle
    or coherence weight is fitted to the resulting pressure.
    """
    if not (0.<lever<=2.):
        raise ValueError('Check lateral motion ratio')
    u,b,d = admittance*(.001*count*rate)
    b = b*lever
    d = d*lever**2
    s = .5*(u+d)
    a = .5*(u-d)
    delta = np.sqrt(a*a+b*b)
    f = np.exp(-s)
    g = f*np.cosh(delta)
    h = f*np.sinc(1j*delta/np.pi)
    return np.ascontiguousarray(np.stack([1.-g+a*h,b*h,1.-g-a*h])/count)


@lru_cache(264)
def modes(k,voice,mobility=reference_mobility,surface_only=False):
    keys,scale,_ = regulated(voice)
    wires = keys[k]
    L,p,mu,f,T,B = scale[wires[0]['member']]
    count = len(wires)
    # A common physical scale with small tension differences in each unison.
    n = np.arange(1,225,dtype=float)
    freq,port,root = partials(k,voice,n)
    n = n[freq<18100]
    freq = freq[:len(n)]
    port = port[:len(n)]
    rng = np.random.default_rng(274000+k)
    unison = np.array({1:[0.],2:[-.55,.55],3:[0.,-.77,.77]}[count])
    angle,output,spread,split_cents = voice.angle,voice.horizontal,voice.spread,voice.split
    if output is None:
        output = math.tan(angle)
    if voice.bass_axes:
        base = np.array([angle,output,spread,split_cents])
        ratio = 1./(1.+(f/242.)**3.1)
        angle,output,spread,split_cents = base+(voice.bass_axes-base)*ratio
    unison *= spread*rng.uniform(.88,1.14)
    if count==3:
        unison[0] = voice.centre*unison[2]
    unison -= unison.mean()
    parity = (-1.)**(n+1)
    wrapped = isinstance(root,list)
    if voice.mounted:
        import spans
        group = spans.course(wires,scale)
    if wrapped:
        def field(name):
            return np.array([getattr(y,name)[:len(n)] for y in root])
        stiff = field('stiffness')
        delta = 2.**(unison[:,None]/600.)-1.
        omega = field('omega')*np.sqrt(1.+delta*stiff[:,:1]/stiff)
        impedance = field('impedance')
        end_ratio = parity*(field('front')/np.maximum(1.e-9,impedance)).mean(0)
    elif voice.restraint:
        if voice.mounted:
            z = spans.uniform(group,wires[0]['front_kind']=='capo',voice.restraint,len(n),
                              tuple(unison))
        else:
            from terminations import solve
            z = solve(wires[0],scale[wires[0]['member']],voice.restraint,n,unison)
        omega,impedance = z.omega,z.impedance
        end_ratio = parity*(z.front/z.impedance).mean(0)
    else:
        dt = T+(T*(1+B))*(2**(unison[:,None]/600)-1)
        impedance = np.sqrt(mu*(dt+T*B*n**2))
        omega = n*np.pi*impedance/(L*mu)
        end_ratio = parity
    # Small difference of the two termination compliances. No pitch LFO.
    split = rng.uniform(.72,1.24,(count,1))*split_cents
    polar = omega*2**(-split/1200)
    modal_mass = mu*L*.5
    loss = internal_loss(k,freq,omega,mu,wires[0],n,B,voice)
    poles = np.stack([1j*omega,1j*polar])-loss
    step = np.exp(DT*poles)
    prop = np.exp(.001*poles)
    board = getattr(mobility,'__self__',None)
    return_map = bridge_return.EMPTY
    if (voice.feedback and not surface_only and
            (not voice.roll or not hasattr(board,'side_shape'))):
        raise ValueError('Retained bridge modes require two-axis mobility')
    if hasattr(board,'side_shape') and voice.roll:
        Y = board.two_axes(k,freq,end_ratio)
        rate = coupling_gain(f,freq,voice)*port
        matrix = rocking_operator(Y,rate,count,voice.roll)
        if voice.feedback and not surface_only:
            return_map = bridge_return.bank(board,k,freq,end_ratio,voice.roll,rate*count,Y,voice.feedback)
        output = 0.
    else:
        y = (mobility(k,freq,end_ratio) if hasattr(getattr(mobility,'__self__',None),'front_shape')
             else mobility(k,freq))
        decay = coupling_gain(f,freq,voice)*np.asarray(y)*port
        if np.any(decay.real<0):
            raise ValueError("Nonpassive bridge")
        gamma = -np.expm1(-decay*.001*count)/count
        slow = -np.expm1(-voice.h_ratio*decay*.001*count)/count
        a,b = np.cos(angle),np.sin(angle)
        matrix = np.stack([a*a*gamma+b*b*slow,a*b*(gamma-slow),b*b*gamma+a*a*slow]).astype(complex)
    p = position(k,L,p,voice)
    centres = np.array([row[0]*row[1] for row in group]) if voice.mounted else None
    if surface_only==2:
        roots = root if wrapped or not voice.restraint else z
        return landing.prepare(k,voice.landing,L,mu,roots,n,omega,step)
    if surface_only:
        if not (voice.implicit and voice.crown_force) or voice.core or voice.compact:
            raise ValueError('Distributed felt needs one simple graded crown')
        mass,K,power = hammer(k,voice)
        roots = root if wrapped or not voice.restraint else z
        return ribbon.build(wires,p,L,mu,roots,omega,step[0],DT,voice.restraint,
                            voice.contact_sites,K,power,mass,centres)
    # Legacy uniform contact. Restrained/wound paths interpret width
    # below as full width. The original hinged path used a half width.
    width = .5*voice.width*2**((60-k)/75)
    if wrapped:
        bound = [row[1] for row in group] if voice.mounted else [p]*len(root)
        shape = np.array([y.contact(x,width)[:len(n)] for y,x in zip(root,bound)])
    elif voice.restraint:
        point = np.array([row[1] for row in group])[:,None] if voice.mounted else p
        shape = z.contact(point,width)
    else:
        shape = np.sin(np.pi*p*n)*np.sinc(width*n/L)
    read = shape/omega
    push = np.broadcast_to(shape*DT/modal_mass,omega.shape).copy()
    load = parity*impedance
    basis = np.exp(2j*np.pi*freq[:,None]*np.arange(BLOCK)/SR)
    basis = np.stack([basis.real,basis.imag])
    unwind = np.exp(-2j*np.pi*freq*.001)
    if k<=dampers.LAST:
        head = dampers.heads()[k]
        if wrapped:
            footprints = np.array([y.pads(x,head.width)[:,:len(n)]
                                   for x,y in zip(head.centre,root)])
        else:
            footprints = z.footprint(head) if voice.restraint else head.footprint(n)
        points = footprints/omega[:,None,:]**2
        gaps = head.clear
        # A linearisation at static load, shared by both pads and all wires.
        # Keep the effective impedance finite as the local felt is stiffened.
        critical = 2*np.sqrt(1.4*head.weight*head.mass/head.rest)
        c = voice.wool*.81*critical/count
        z = impedance[:,None,:]
        c = c/(1+c/(4*z))
        absorb = .001*.5*c*footprints/(mu*L)
    else:
        gaps = np.zeros((count,2))
        points = absorb = np.zeros((count,2,len(n)))
    use_axial = voice.longitudinal!=0. or voice.glide!=0.
    ax = axial.axial_modes(wires,(L,p,mu,f,T,B),freq,use_axial,voice.axial_loss,voice.axial_terms)
    if wrapped:
        # Average winding properties in the weak longitudinal correction.
        stiffness = stiff.mean(0)
        m = len(ax[0])
        ax = (parity[:m]/(count*stiffness[:m]),*ax[1:])
    elif voice.restraint:
        # Coherent slope envelope for the weak axial/glide approximation.
        N = len(ax[0])
        slope = (parity[:N]*root.norm[0,:N]*root.k[0,:N]/
                 (count*root.omega[0,:N]*root.impedance[0,:N]))
        ax = (slope,*ax[1:])
        stiffness = root.rigidity[0,:len(n)]
    else:
        stiffness = T*(1+B*n*n)
    glide = voice.glide*(ax[1]/count)/16.*(2*np.pi*.001*freq)/stiffness
    return (prop,step,matrix,read,push,load,basis,unwind,points,gaps,absorb,
            voice.sideways,output,*ax,glide,return_map,end_ratio),freq


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")))
def _rim_add(y,nut,fraction,corner,zeta,ms):
    # Bilinear transform, direct form II transposed. Avoid denormals in
    # silent blocks and add into the existing pressure excitation buffer.
    if not (0.<corner<SR/2 and zeta>0 and ms>=0):
        raise ValueError("Invalid bearing support")
    w = math.tan(math.pi*corner/SR)
    a,b = w*w,2.*zeta*w
    d = round(.001*ms*SR)
    norm = 1.+a+b
    gain,s,t = a/norm,2.*(a-1.)/norm,(1.+a-b)/norm
    p = q = 0.
    for i in range(0,len(nut)-d,128):
        for n in range(i,min(len(nut)-d,i+128)):
            x = gain*nut[n]
            u = x+p
            p = 2*x+q-s*u
            q = x-t*u
            y[n+d] += fraction*u
        if abs(p)+abs(q)<1.e-36:
            p = q = 0.


def rim(nut,settings):
    # Effective mechanical transmission through a lossy elastic support.
    # Calibrated only as a hypothesis. No second microphone signal here.
    h = np.zeros_like(nut)
    _rim_add(h,nut,*settings)
    return h


def crown(k,wires,voice,shift):
    profile,weight = piano.contact(wires,shift,voice.freshness)
    if len(wires)>1 and (voice.bedding or voice.treatment):
        rng = np.random.default_rng(5100+k)
        height = rng.uniform(-1.,1.,len(wires))
        height = (height.max()-height)*voice.bedding/height.std()
        if voice.bedding:
            d = np.arange(profile.shape[1])
            profile = np.array([np.interp(d-40000*gap,d,z,left=0.)
                                for gap,z in zip(height,profile)])
        if voice.treatment:
            q = rng.uniform(-1.,1.,len(wires))
            weight = weight*np.exp((q-q.mean())*voice.treatment)
    if voice.footprint_spread:
        # The rigid-stop calibration gives the TOTAL force across a flat
        # crown. Indentation by isolated wires is less correlated. Estimate
        # compliance between two narrow contacts by a regularised 1/r
        # influence function, at equal pressure. This is a static estimate,
        # not an elastic FEM or a measurement of a particular hammer.
        fraction,radius = voice.footprint_spread
        if not (voice.crown_force and 0.<=fraction<=1. and 0.<radius<=5.):
            raise ValueError("A footprint requires a graded whole-crown calibration")
        x = np.array([w['hammer']['point'][0] for w in wires])
        a = radius*np.sqrt(wires[0]['outside_mm'])
        h = a/np.sqrt(a*a+(x[:,None]-x)**2)
        weight = weight*(1.+fraction*(len(wires)/h.sum(axis=1)-1.))
    return profile,weight


def crowns(k,voice,times,soft):
    """Evaluate felt profiles only at collisions. The small action travel
    during the short contact itself is neglected. soft is a 1 kHz lane.
    """
    if soft is None:
        positions = np.full(len(times),voice.shift)
    else:
        positions = np.interp(np.asarray(times)*1000.,np.arange(len(soft)),soft)
    variants,choice = np.unique(positions,return_inverse=True)
    members = fixed()[0][k]
    tables = [crown(k,members,voice,s) for s in variants]
    profiles,weights = zip(*tables)
    return np.stack(profiles),np.stack(weights),choice.ravel(),positions


def play(k,events,pedal,voice=Voice(),controls=None,mobility=reference_mobility,paths=None,
         reaction=None,soft=None,audit=None,network=None,rocking=None,traction=None):
    """Simulate the continuous life of one key including overlapping restrikes.
    events contains (impact seconds, hammer m/s, lift seconds) for this key.
    """
    arrivals = np.array([round(t*SR) for t,_,_ in events],np.int64)
    speeds = np.array([v for _,v,_ in events],float)
    if len(arrivals)==0 or arrivals[0]<0 or arrivals[-1]>=BLOCK*len(pedal):
        raise ValueError('Need strikes inside the supplied time range')
    if np.any(np.diff(arrivals)<=0) or np.any(speeds<=0):
        raise ValueError('Require ordered positive strikes')
    if k>dampers.LAST:
        motion = np.zeros((len(pedal),3))
        motion[:,0] = dampers.TRAVEL
    else:
        depth = dampers.key_lane(events,len(pedal),controls)
        motion = dampers.motion(k,depth,pedal,voice.contact)
    wires = fixed()[0][k]
    profiles,weights,choice,positions = crowns(k,voice,[e[0] for e in events],soft)
    args,freq = modes(k,voice,mobility)
    # Smooth estimates of penetration at which inner wool begins to matter.
    seat = np.interp(k,[21,36,60,76,96,108],[.0011,.00082,.00050,.00039,.00027,.00023])
    mass,K,p = hammer(k,voice)
    eta,tau = voice.memory,voice.recovery
    if voice.abel:
        gain = K/hammer(k,Voice())[1]
        K,p,eta,tau = felt.abel(k,len(wires),gain,voice.tau_scale)
    prop,step,_,shape,push = args[:5]
    s = step[0]
    response = -1j*push*(s-1.)/np.log(s)
    readback = (response.real*shape).sum(axis=1)
    # Back up along the flight by 4 mm (at most 9 ms). Leave room for
    # the previous collision and do not alter the given event clock.
    lead = np.ceil(np.minimum(.009,.004/speeds)*SR).astype(np.int64)
    lead = np.minimum(lead,np.maximum(0,np.diff(arrivals,prepend=-576)-576))
    lead[0] = 0  # no residual wave before the first strike
    if network is None:
        exchange,interval = np.zeros((0,0),np.complex64),1
    else:
        exchange,interval = network.input(k,motion)
    import shank
    if voice.shank and not (voice.implicit or voice.abel):
        raise ValueError("Shank bending needs the implicit impact solver")
    bending = shank.advance(k,voice.pressed_density,voice.wood_density,voice.shank,DT)
    if voice.recoverable and (not voice.implicit or voice.abel or voice.core or voice.compact):
        raise ValueError('Use recoverable fibres with a single implicit crown')
    if voice.fast_fibres and not (voice.recoverable and voice.contact_sites):
        raise ValueError('Additional fibres need a recoverable distributed crown')
    extra = ribbon.fibres(p,felt.surface(k,voice),DT)
    patch = modes(k,voice,surface_only=True) if voice.contact_sites else ribbon.EMPTY
    plan,rail = landing.EMPTY,np.empty(0)
    if voice.landing and k<=dampers.LAST:
        rail = landing.support(depth,pedal,voice.contact,dampers.heads()[k].rest)
        plan = modes(k,voice,surface_only=2)
    rock = (rocking is not None and bool(voice.roll) and
            hasattr(getattr(mobility,'__self__',None),'side_shape'))
    wave,impulse,stats,trace,long,nut,delivered,lateral = _simulate(
        np.ascontiguousarray(motion[:,0]),arrivals-lead,speeds,lead,profiles,weights,choice,mass,K,p,
        eta,-math.expm1(-DT/tau),voice.core/seat**2,
        seat*voice.layer,voice.compact/(K*.0001**2.35),*args,
        voice.implicit or voice.abel,response,readback,felt.coefficients(DT,eta,tau,voice.recoverable),
        bool(voice.bearing) or reaction is not None,exchange,interval,*bending,patch,motion,rail,plan,rock,voice.recoverable,extra)
    if voice.landing and network is not None and k<=dampers.LAST:
        network.load(k,motion)
    for i,t in enumerate(arrivals):
        # Keep duration relative to first contact, separately from the
        # nominal time. Include any recontacts up to the final release.
        lo,hi = t-lead[i],min(len(impulse),t+576)
        on = np.flatnonzero(impulse[lo:hi]>.001)
        if len(on):
            stats[i,1] -= on[0]/SR
        else:
            stats[i,1] = 0.
    if audit is not None:
        audit(k,positions,delivered)
    if paths is not None:
        paths(k,wave,long)
    if reaction is not None:
        reaction(k,nut)
    if rock:
        if not np.isfinite(lateral).all():
            raise ArithmeticError('Invalid lateral force')
        if voice.roll!=1.:
            lateral *= voice.roll
        rocking(k,lateral)
    if voice.bearing:
        _rim_add(wave,nut,*voice.bearing)
    if voice.case:
        wave += voice.case*impulse
    if traction is not None:
        # Increased tension pulls toward the nut. A positive tangential
        # blow pushes the bridge away from the nut. Keep the signs distinct.
        long *= voice.longitudinal
    elif voice.longitudinal:
        wave += voice.longitudinal*long
    if voice.shear_drive:
        import slip
        friction = slip.longitudinal(k,events,impulse,stats,voice)
        if friction is not None:
            if traction is not None:
                long -= voice.shear_drive*friction
            else:
                wave += voice.shear_drive*friction
    if traction is not None:
        if not np.isfinite(long).all():
            raise ArithmeticError('Invalid axial load')
        traction(k,long)
    if not (np.isfinite(wave).all() and np.isfinite(stats).all() and np.isfinite(trace).all()):
        raise ArithmeticError('Unstable string contact')
    L,_,mu,*_ = regulated(voice)[1][wires[0]['member']]
    trace[:,0] *= mu*L/4
    return wave,impulse,stats,trace,motion