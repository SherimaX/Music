"""One millisecond of the installed felt, wire and damper model.

The suspension point is after free rotation and pad contact, before the
common bridge update. Cross-key reaction is applied to the actual two
polarizations. The next collision therefore sees the other strings. The
ordinary independent solver stays available in wires.py for null tests.
"""
import os, math
from types import SimpleNamespace
import numpy as np
from numba import njit
import dampers, axial, felt, ribbon, landing, bridge_return, shank
from wires import (BLOCK, SUB, SR, DT, _sum_tone, modes, fixed, crowns, hammer)


def _buffers(height,arrivals,speeds,runup,profiles,weights,choice,hammer_mass,stiff,exponent,
              memory,relaxation,core,firm,dense,prop,step,coupling,contact,push,
              load,basis,unwind,points,gaps,absorb,h_loss,h_out,slope,ea,ax_modes,glide,return_map,end_ratio,
              implicit,response,readback,visco,bearing,flex,compliance,surface,headpath,support,damper,rock,recoverable,extra,
              z,h,external,awaken,ports,impulse,stats,trace,delivered):
    m=len(height)
    wave,nut,lateral,long=ports
    steps=wave.shape[0]//BLOCK-1
    safe_motion=np.zeros((2,3))
    safe_support=np.zeros(2)
    noop = np.empty(0)
    bending = np.zeros(flex.shape[1],np.complex128)
    axial_state = np.zeros((len(ax_modes),2))
    slopes = np.zeros((len(slope),BLOCK))
    long_stop = 0
    nw,nn = load.shape
    storage = np.zeros(return_map.shape[:2],np.complex128)
    scratch = np.empty(return_map.shape[1],np.complex128)
    unit = 1./math.sqrt(nw)
    work = np.zeros((8,nw))
    first = np.zeros(nn,np.complex128)
    delta = np.zeros_like(first)
    side = np.zeros_like(first)
    initial_side = np.zeros_like(first)
    increment = np.zeros_like(first)
    grip = np.zeros((nw,2))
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
    full=nn
    flags=np.zeros(10,np.int64)
    values=np.zeros(4)
    flags[1]=full
    return (m,wave,nut,lateral,long,steps,safe_motion,safe_support,noop,bending,axial_state,slopes,
     nw,storage,scratch,unit,work,first,delta,side,initial_side,increment,grip,count,site,
     matrix,idxs,pads,layers,mixing,state,cell,indices,local_matrix,full,flags,values)


@njit(fastmath=True,cache=True)
def approach(b,packet):
    (height,arrivals,speeds,runup,profiles,weights,choice,hammer_mass,stiff,exponent,
              memory,relaxation,core,firm,dense,prop,step,coupling,contact,push,
              load,basis,unwind,points,gaps,absorb,h_loss,h_out,slope,ea,ax_modes,glide,return_map,end_ratio,
              implicit,response,readback,visco,bearing,flex,compliance,surface,headpath,support,damper,rock,recoverable,extra,
              z,h,external,awaken,ports,impulse,stats,trace,delivered)=packet[0]
    (m,wave,nut,lateral,long,steps,safe_motion,safe_support,noop,bending,axial_state,slopes,
     nw,storage,scratch,unit,work,first,delta,side,initial_side,increment,grip,count,site,
     matrix,idxs,pads,layers,mixing,state,cell,indices,local_matrix,full,flags,values)=packet[1]
    long_stop,nn,hit=flags[0],flags[1],flags[2]
    active,hammer=flags[3]!=0,flags[4]!=0
    stop=flags[5]
    v,y=values[0],values[1]
    profile=profiles[choice[max(0,hit-1)]] if len(choice) else profiles[0]
    weight=weights[choice[max(0,hit-1)]] if len(choice) else weights[0]
    local=b%steps+1
    target=local*BLOCK
    at=b*BLOCK
    collision=hammer or (hit<len(arrivals) and arrivals[hit]<at+BLOCK)
    land=pads>0 and landing.activate(active,collision,b,height,headpath,support,
                                      b>0 and trace[b-1,0]>1.e-10,state,damper)
    flags[6]=collision
    flags[7]=land
    flags[8]=active or collision
    if active or collision:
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
                                        lateral[target+idx-at] += h[j,n].real*load[j,n]
                                    if bearing:
                                        cap += end_ratio[n]*part
                                    if n<len(slope):
                                        slopes[n,idx-at] += part*slope[n]
                                h[j,n] *= step[1,j,n]
                        if sub==0:
                            wave[target+idx-at] = bridge
                            if bearing:
                                nut[target+idx-at] = cap
                        if count:
                            total,x,y,v = ribbon.advance(z,step[0],work,profile,weight,
                                hammer_mass,visco,DT,v,y,bending,flex,compliance,surface,
                                site,idxs,matrix,recoverable,extra)
                        else:
                            total,x,y,v = felt.advance(z,step[0],response,contact,readback,work,
                                profile,weight,hammer_mass,stiff,exponent,core,firm,dense,visco,DT,v,y,bending,flex,compliance,recoverable)
                        impulse[hit-1,480+idx-arrivals[hit-1]-runup[hit-1]] += total/SUB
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
                    # Final part of the millisecond after separation.
                    for j in range(nw):
                        for n in range(nn):
                            if sub==0:
                                part=(z[j,n].real+h_out*h[j,n].real)*load[j,n]
                                bridge+=part
                                if rock:lateral[target+idx-at]+=h[j,n].real*load[j,n]
                                if bearing:cap+=end_ratio[n]*part
                                if n<len(slope):slopes[n,idx-at]+=part*slope[n]
                            z[j,n]*=step[0,j,n]
                            h[j,n]*=step[1,j,n]
                    if sub==0:
                        wave[target+idx-at]=bridge
                        if bearing:nut[target+idx-at]=cap
        if land:
            slopes[:,:]=0.
            # Landing uses global time for the head but a local port buffer.
            if b>0:
                safe_support[0]=support[b-1]
                safe_support[1]=support[b]
                safe_motion[1,:]=headpath[b,:]
                trace[b,1]=landing.block(1,z,h,prop,damper,state,safe_support,safe_motion,
                    cell,indices,local_matrix,load,wave[target-BLOCK:target+BLOCK],
                    nut[target-BLOCK:target+BLOCK],slopes,slope,end_ratio,h_out,absorb,
                    lateral[target-BLOCK:target+BLOCK],layers)
                headpath[b,:]=safe_motion[1,:]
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
        values[2]=bend
    flags[0]=long_stop
    flags[1]=nn
    flags[2]=hit
    flags[3]=active
    flags[4]=hammer
    flags[5]=stop
    values[0],values[1]=v,y


@njit(fastmath=True,cache=True)
def depart(b,packet):
    (height,arrivals,speeds,runup,profiles,weights,choice,hammer_mass,stiff,exponent,
              memory,relaxation,core,firm,dense,prop,step,coupling,contact,push,
              load,basis,unwind,points,gaps,absorb,h_loss,h_out,slope,ea,ax_modes,glide,return_map,end_ratio,
              implicit,response,readback,visco,bearing,flex,compliance,surface,headpath,support,damper,rock,recoverable,extra,
              z,h,external,awaken,ports,impulse,stats,trace,delivered)=packet[0]
    (m,wave,nut,lateral,long,steps,safe_motion,safe_support,noop,bending,axial_state,slopes,
     nw,storage,scratch,unit,work,first,delta,side,initial_side,increment,grip,count,site,
     matrix,idxs,pads,layers,mixing,state,cell,indices,local_matrix,full,flags,values)=packet[1]
    long_stop,nn,hit=flags[0],flags[1],flags[2]
    active,hammer=flags[3]!=0,flags[4]!=0
    stop=flags[5]
    v,y=values[0],values[1]
    local=b%steps+1
    target=local*BLOCK
    collision,land=flags[6]!=0,flags[7]!=0
    if not flags[8]:
        if awaken[0]==0:
            if b<long_stop:
                slopes[:,:]=0.
                axial.vibrate(slopes,ax_modes,axial_state,long,target,ea)
            return
        nn=awaken[0]
        active=True
        bend=0.
        first[:]=0.
        initial_side[:]=0.
        delta[:]=0.
        side[:]=0.
    else:
        bend=values[2]

        nn=max(nn,awaken[0])
    maxvel = 0.
    live = 1
    for n in range(nn):
        # Two passive principal mobilities at the bridge. The coherent
        # part radiates promptly. Opposed phases leave a slower aftersound.
        if external[n]:
            common=cross=0.j
        elif n<len(return_map):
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
        _sum_tone(wave,nut,target,basis,first,delta,nn,end_ratio)
        if rock:
            _sum_tone(lateral,noop,target,basis,initial_side,increment,nn,end_ratio)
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
            axial.vibrate(slopes,ax_modes,axial_state,long,target,ea)
    if not hammer and maxvel<1.e-22:
        active = False
        z[:,:] = 0.
        h[:,:] = 0.
        storage[:,:] = 0.
    flags[0]=long_stop
    flags[1]=nn
    flags[2]=hit
    flags[3]=active
    flags[4]=hammer
    flags[5]=stop
    values[0],values[1]=v,y


def course(k,events,pedal,voice,controls,mobility,z,h,external,awaken,ports,soft=None,
           moving_start=True,*,native=False):
    """One independent action with shared state, including silent keys."""
    if not (voice.implicit and voice.roll and voice.mounted and voice.landing
        and voice.recoverable and voice.contact_sites and not voice.case
        and not voice.bearing and not voice.abel and not voice.core and not voice.compact):
        raise ValueError('Use the mounted two-axis, distributed-crown preset')
    arrivals = np.array([round(t*SR) for t,_,_ in events],np.int64)
    speeds = np.array([v for _,v,_ in events],float)
    if len(arrivals) and (arrivals[0]<0 or arrivals[-1]>=BLOCK*len(pedal)):
        raise ValueError('Need strikes inside the supplied time range')
    if np.any(np.diff(arrivals)<=0) or np.any(speeds<=0):
        raise ValueError('Require ordered positive strikes')
    if k>dampers.LAST:
        motion = np.zeros((len(pedal),3))
        motion[:,0] = dampers.TRAVEL
    else:
        # Only reconstructed levers need the legacy ±3 ms strike guard.
        if native and controls is None:raise ValueError('Missing physical support')
        depth = dampers.key_lane([] if native else events,len(pedal),controls)
        motion = dampers.motion(k,depth,pedal,voice.contact)
    wires = fixed()[0][k]
    profiles,weights,choice,positions = crowns(k,voice,[e[0] for e in events] or [0.],soft)
    args,freq = modes(k,voice,mobility)
    # Smooth estimates of penetration at which inner wool begins to matter.
    seat = np.interp(k,[21,36,60,76,96,108],[.0011,.00082,.00050,.00039,.00027,.00023])
    mass,K,p = hammer(k,voice)
    eta,tau = voice.memory,voice.recovery
    prop,step,_,shape,push = args[:5]
    s = step[0]
    response = -1j*push*(s-1.)/np.log(s)
    readback = (response.real*shape).sum(axis=1)
    # Back up along the flight by 4 mm (at most 9 ms). Leave room for
    # the previous collision and do not alter the given event clock.
    lead = np.ceil(np.minimum(.009,.004/speeds)*SR).astype(np.int64)
    if native:
        # Never back-project the free hammer into the jack-driven stroke.
        from key_press import FLIGHT, GRAVITY
        flight=2*FLIGHT/(speeds+np.sqrt(speeds**2+2*GRAVITY*FLIGHT))
        lead=np.minimum(lead,np.floor(flight*SR).astype(np.int64))
    lead = np.minimum(lead,np.maximum(0,np.diff(arrivals,prepend=-576)-576))
    if len(lead) and not moving_start:lead[0] = 0  # no residual wave before the first strike
    bending=shank.advance(k,voice.pressed_density,voice.wood_density,voice.shank,DT)
    extra=ribbon.fibres(p,felt.surface(k,voice),DT)
    patch=modes(k,voice,surface_only=True)
    plan,rail=landing.EMPTY,np.empty(0)
    if k<=dampers.LAST:
        rail=landing.support(depth,pedal,voice.contact,dampers.heads()[k].rest)
        plan=modes(k,voice,surface_only=2)
    limits=np.zeros((len(events),1104))
    stats=np.zeros((len(events),6))
    trace=np.zeros((len(pedal),4))
    delivered=np.zeros((len(events),len(wires)))
    nw,nn=args[5].shape
    assert memory_ok(z,h,nw,nn)
    args=(np.ascontiguousarray(motion[:,0]),arrivals-lead,speeds,lead,profiles,weights,choice,
                mass,K,p,eta,-math.expm1(-DT/tau),0.,seat*voice.layer,0.,*args,
                True,response,readback,felt.coefficients(DT,eta,tau,voice.recoverable),True,
                *bending,patch,motion,rail,plan,True,voice.recoverable,extra,
                z[:nw,:nn],h[:nw,:nn],external,awaken,ports,limits,stats,trace,delivered)
    return SimpleNamespace(key=k,g=events,ms=len(pedal),packet=(args,_buffers(*args)),arrivals=arrivals,lead=lead,
            forces=limits,stats=stats,trace=trace,head=motion,loads=delivered,pos=positions,
            full=nn,count=nw,ports=ports)


def memory_ok(z,h,nw,nn):
    return all(a.shape[0]>=nw and a.shape[1]>=nn and a.dtype==np.complex128 for a in (z,h))
