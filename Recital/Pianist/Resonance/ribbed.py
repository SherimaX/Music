"""Combine explicitly resolved panel modes with a statistical high band."""
from dataclasses import dataclass
import numpy as np

import belly_modes
import radiation
from wires import fixed


@dataclass(frozen=True)
class Aperture:
    # Material dissipation is dimensionless. Crossover is in Hz.
    start: float = 1050.
    end: float = 1580.
    # 0 is average radiated power, 1 is one unobstructed axis.
    axis: float = 0.
    direction: tuple = (.84,-.03,.54)
    high: float = 1.
    extra_load: float = .0


def assemble(material,plan=belly_modes.Construction(),voice=None,iron=None):
    if plan.pull and not (plan.membrane and plan.rocking):
        raise ValueError('String tension work requires in-plane motion and the rocking cap')
    if plan.rocking and not (plan.lattice and plan.returns and iron is not None):
        raise ValueError('Rocking needs the coupled plate, backscale and casting')
    if plan.air_loading and (not plan.lattice or iron is None or not plan.returns):
        raise ValueError('Air reaction needs the coupled panel and casting')
    modes = belly_modes.solve(fixed()[0],material,plan)
    if iron is not None:
        import joint,casting
        modes = joint.attach(modes,casting.solve(iron),material,plan,voice)
        if plan.air_loading:
            import moving_air
            dm = moving_air.added(modes,plan.radiation_faces)
            modes = moving_air.loaded(modes,dm)
        if plan.lattice:
            import angular
            sky = angular.far(modes,belly_modes.sky(192))
        else:
            sky = joint.far(modes,belly_modes.sky(192))
        return modes,(abs(sky)**2).mean(axis=1)
    if plan.returns:
        from afterlength import attach
        modes = attach(modes,material,plan,voice)
    power = (abs(belly_modes.flux(modes,belly_modes.sky(192)))**2).mean(axis=1)
    return modes,power


class Ribbed(radiation.Soundboard):
    def __init__(self,material,explicit,aperture=Aperture(),plan=None):
        self.timber = material
        self.aperture = aperture
        keys = fixed()[0]
        modes,power = explicit
        stat = radiation.plate(keys,material)
        f,a,mass,sites,m,n,area = stat
        if not 0.<aperture.start<aperture.end<modes.f.max():
            raise ValueError("Uncovered transition band")
        def band(f):
            x = np.clip((f-aperture.start)/(aperture.end-aperture.start),0,1)
            return .5-.5*np.cos(x*np.pi)
        # Both ends of the crossfade contribute power. The pins feel the
        # modal velocity of a beam-loaded plate, not a second full beam.
        use = modes.f<aperture.end
        hi = f>aperture.start
        low = modes.f[use]
        u = 1.-band(low)
        v = band(f[hi])
        axis = np.array(aperture.direction)
        if hasattr(modes,'front'):
            from joint import far
        else:
            far = belly_modes.flux
        direct = far(modes,(axis/np.linalg.norm(axis))[None,:])[use,0]
        self.pole_phase = np.angle(direct)+.5*np.pi
        q = np.sqrt((1-aperture.axis)*power[use]+aperture.axis*abs(direct)**2)
        high = radiation.radiation(f[hi],m[hi],n[hi],area)
        attenuation = 1./(1.+radiation.beam(f[hi],material.strength)/740.)
        self.f = np.r_[low,f[hi]]
        self.mass = np.r_[np.full(len(low),modes.mass),mass[hi]]
        self.shape = np.hstack([modes.sites[:,use]*np.sqrt(u),
                                sites[:,hi]*np.sqrt(attenuation*v)])
        self.q = np.r_[q,high*np.sqrt(attenuation)*aperture.high]
        self.ratio = (1.+(self.f/1170.)**2)**(-.5*material.localisation)
        self.decay = belly_modes.decay(modes,power,material,plan)
        self.alpha = np.r_[self.decay[use],a[hi]]
        if hasattr(modes,'front'):
            self.front_shape = np.hstack([modes.front[:,use]*np.sqrt(u),
                                          np.zeros((88,np.count_nonzero(hi)))])
            shape,self.shape = self.shape,self.front_shape
            self.finish(keys)
            self.front_ir,self.shape = self.ir,shape
        if hasattr(modes,'side'):
            self.side_shape = np.hstack([modes.side[:,use]*np.sqrt(u),
                                         np.zeros((88,np.count_nonzero(hi)))])
            shape,self.shape = self.shape,self.side_shape
            self.finish(keys)
            self.side_ir,self.shape = self.ir,shape
        if hasattr(modes,'pull'):
            self.pull_shape = np.hstack([modes.pull[:,use]*np.sqrt(u),
                                         np.zeros((88,np.count_nonzero(hi)))])
            shape,self.shape = self.shape,self.pull_shape
            self.finish(keys)
            self.pull_ir,self.shape = self.ir,shape
        self.finish(keys)

    def line_load(self,freq):
        return self.aperture.extra_load*radiation.beam(freq,self.timber.strength)

    def two_axes(self,key,freq,other):
        """Reciprocal admittance at both bridge coordinates.

        Each site contributes Y_r b_r b_r^T, including the relative
        vertical reaction on the front support. The high statistical
        band acts vertically. Check the Hermitian part after loading.
        """
        from admittance import port
        a,b,d = port(self,key,freq,other,True)
        r = self.line_load(freq)
        t = a*d-b*b
        f = (1.+(self.timber.low_conductance-1.)/(1.+(freq/530.)**4))
        q = f/(1.+r*(a+d)+r*r*t)
        Y = np.array([a+r*t,b,d+r*t])*q
        Y = Y.real+1j*self.timber.dispersion*Y.imag
        u,w,v = Y.real
        if ((u<0.)|(v<0.)|(u*v<w*w-1.e-18)).any():
            raise ArithmeticError('Non-passive bridge axes')
        return Y

    def mobility(self,key,freq,other=None):
        from admittance import port
        a = port(self,key,freq,other,False)
        a /= 1.+a*self.line_load(freq)
        a *= 1.+(self.timber.low_conductance-1.)/(1.+(freq/530.)**4)
        return a.real+1j*self.timber.dispersion*a.imag
