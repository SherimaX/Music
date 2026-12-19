"""One-way axial excitation from the sliding component of a hammer blow.

The normal force is the one already solved at 96 kHz. The installed hammer
rotates on its pivot, so its crown also moves along the string. A relaxing
shear spring with a Coulomb limit drives the longitudinal modes of a string
bundle. This test omits the torque reaction on the shank.
"""
import math
import os
import numpy as np
from numba import njit

import standard
import wires

SR = wires.SR


def angle(w):
    c = w['hammer']
    r = np.array(c['point'])-c['pivot']
    return np.dot([0.,-r[2]/r[1],1.],c['tangent'])


@njit(cache=bool(os.environ.get("NUMBA_CACHE_DIR")),fastmath=True)
def integrate(normal,output,at,end,stop,speed,mass,x_max,f_max,arc,friction,
              shear,relax,advance,drive,z_in,z_out,dyn,static):
    z = np.zeros(len(advance),np.complex128)
    v = speed
    u = 0.
    base = shear*f_max/max(.00001,x_max)
    for i in range(at,stop):
        movement = force = 0.
        if i<end:
            f = normal[i]
            move = (v-.5*f/(SR*mass))*(arc/SR)
            v -= f/(SR*mass)
            if f>.0001:
                for j in range(len(z)):
                    movement += z_in[j]*(z[j]*(advance[j]-1.)).real
                spring = base*math.sqrt(f/f_max)
                trial = (u*relax+move-movement)*spring/(1+spring*dyn)
                force = max(-friction*f,min(friction*f,trial))
                u = force/spring
            else:
                u = 0.
        load = force*static
        for j in range(len(z)):
            z[j] = z[j]*advance[j]+force*drive[j]
            load += z_out[j]*z[j].real
        output[i] += load


def longitudinal(k,events,normal,stats,voice,friction=.24,shear=.58,tau=.00029,loss=.027):
    members,scale,_ = wires.regulated(voice)
    m = members[k]
    L,p,mu,f,T,B = scale[m[0]['member']]
    arc = angle(m[0])
    c = np.sqrt(standard.STEEL_E*np.pi*(m[0]['steel_mm']*.0005)**2/mu)
    n = np.arange(1,min(21,int(18100.*2*L/c)+1))
    if not len(n):
        return None
    p = wires.position(k,L,p,voice)
    omega = np.pi*n*c/L
    rate = 37.+.5*omega*loss
    s = np.sin(np.pi*p*n)*np.sinc(n*voice.width/(2*L))
    z_in = s/omega
    z_out = (-1.)**(n+1)*(mu*c*len(m))
    poles = (1j*omega-rate)/SR
    advance = np.exp(poles)
    drive = -1j*np.expm1(poles)/poles*s*(2./(SR*mu*L*len(m)))
    dyn = float(np.sum(z_in*drive.real))
    static = p-np.sum(2*s*(-1.)**(n+1)/(np.pi*n))
    out = np.zeros_like(normal)
    hammer = wires.hammer(k,voice)[0]
    for e,st in zip(events,stats):
        t,v,_ = e
        i = round(t*SR)
        window = max(0,i-432)
        onset = np.flatnonzero(normal[window:i+576]>.0001)
        if len(onset):
            j = window+int(onset[-1])+1
            stop = min(len(out),j+int(SR*min(.24,10/rate[0])))
            integrate(normal,out,window+int(onset[0]),j,stop,v,hammer,st[2],st[0],
                      arc,friction,shear,math.exp(-1./(tau*SR)),advance,drive,
                      z_in,z_out,dyn,static)
    return out
