"""Causal cell selection for reciprocal pressure at the piano.

A step uses only the same cell and its six neighbours. In each tile we
can omit cells outside both the future of the excitation and the past
of every observation. The wave speed used for this selection is one
cell per step, not the more restrictive acoustic speed. Diagonal tiles
reuse the two in-place pressure buffers across successive time steps.
"""
import os
import numpy as np
from numba import njit
CACHE=bool(os.environ.get('NUMBA_CACHE_DIR'))

@njit(cache=CACHE)
def runs(mask):
    n=0
    for i in range(1,len(mask)):
        if mask[i] and not mask[i-1]:
            n+=1
    a=np.empty((n,2),np.int32)
    j=0
    for i in range(1,len(mask)):
        if mask[i] and not mask[i-1]:
            a[j,0]=i
        if mask[i-1] and not mask[i]:
            a[j,1]=i
            j+=1
    return a


@njit(cache=CACHE)
def schedule(size,strides,air,cells,S,R,rad_s,rad_r,blocks,wall,bins):
    nx=size[0]
    ny,nz=strides[0],strides[1]
    j,m,iz,ib=0,0,0,0
    work=0
    for x in range(nx):
        bins[x,0]=iz
        bins[x,1]=ib
        while j<len(air) and air[j,0]<(x+1)*ny:
            origin=air[j,0]//nz*nz
            y=(origin-x*ny)//nz
            a=rad_s-max(0,S[0,0]-x,x-S[0,1])-max(0,S[1,0]-y,y-S[1,1])
            b=rad_r-max(0,R[0,0]-x,x-R[0,1])-max(0,R[1,0]-y,y-R[1,1])
            lo=max(air[j,0],origin+S[2,0]-a,origin+R[2,0]-b)
            hi=min(air[j,1],origin+S[2,1]+a+1,origin+R[2,1]+b+1)
            if a>=0 and b>=0 and lo<hi:
                blocks[iz,0]=lo
                blocks[iz,1]=hi
                work+=hi-lo
                iz+=1
                while m<len(cells) and cells[m]<hi:
                    if cells[m]>=lo:
                        wall[ib]=m
                        ib+=1
                    m+=1
            j+=1
    bins[nx,0]=iz
    bins[nx,1]=ib
    return work


@njit(cache=CACHE,fastmath=True)
def evolve(size,strides,air,S,R,centre,lost,loss,src,weights,taps,order,offsets,r2,density,drive,out,
           height=10,width=3):
    ny,nz=strides[0],strides[1]
    nx=int(size[0])
    N=nx*ny
    u=np.zeros(N,np.float32)
    v=np.zeros(N,np.float32)
    a,b=np.float32(2.-6.*r2),np.float32(r2)
    edge=np.empty(len(centre),np.float32)
    scans=np.empty_like(air)
    wall=np.empty(len(centre),np.int32)
    bins=np.empty((nx+1,2),np.int32)
    work=0
    for start in range(0,len(out),height):
        stop=min(len(out),start+height)
        work+=(stop-start)*schedule(size,strides,air,centre,S,R,stop,len(out)-start,scans,wall,bins)
        for lo in range(0,nx+stop-start,width):
            for t in range(start,stop):
                x=lo-(t-start)
                x0=max(x,0)
                x1=min(nx,x+width)
                if x0>=x1:continue
                q,prev=(u,v) if t%2==0 else (v,u)
                begin,end=bins[x0,1],bins[x1,1]
                for j in range(begin,end):
                    m=wall[j]
                    edge[j]=prev[centre[m]]*loss[m]
                for j in range(bins[x0,0],bins[x1,0]):
                    l=np.int64(scans[j,0])
                    h=np.int64(scans[j,1])
                    for i in range(l,h):
                        prev[i]=(a*q[i]-prev[i]+b*(q[i-ny]+q[i+ny]+q[i-nz]+q[i+nz]+q[i-1]+q[i+1]))
                for j in range(begin,end):
                    m=wall[j]
                    i=centre[m]
                    f=np.float32(0.)
                    for k in range(6):
                        f+=q[i]-q[lost[m,k]]
                    prev[i]=(prev[i]+edge[j]+b*f)/(np.float32(1.)+loss[m])
                if t<len(drive):
                    for i in range(len(src)):
                        if x0*ny<=src[i]<x1*ny:
                            prev[src[i]]+=density*weights[i]*drive[t]
                for i in range(offsets[x0],offsets[x1]):
                    j=order[i]
                    out[t,j]=q[taps[j]]
    return work


def setup(space,src,taps):
    s=space.strides
    def box(idx):
        xyz=(idx[:,None]//s)%space.dims
        return np.array([xyz.min(0),xyz.max(0)]).T.copy()
    if space.fluid[0] or space.fluid[-1] or not space.fluid[taps].all():
        raise ValueError('Unexpected fluid domain')
    if not space.fluid[src].all():
        raise ValueError('Check the microphone support')
    if not (np.diff(space.bound[0])>=0).all():
        raise ValueError('Expected wall indices in ascending order')
    if not hasattr(space,'air_intervals'):
        space.air_intervals=runs(space.fluid)
    order=np.argsort(taps)
    offsets=np.searchsorted(taps[order],s[0]*np.arange(space.dims[0]+1))
    return space.air_intervals,box(src),box(taps),order,offsets


def solve(self,point,taps,duration=None,height=12,width=2):
    pulse=np.array([1,4,6,4,1],np.float32)/16.
    src,w=self.ear(point)
    count=round((duration or self.design.span)*self.rate)
    out=np.full((count,len(taps)),np.nan,np.float32)
    r2=self.courant**2
    air,S,R,order,offsets=setup(self,src,taps)
    evolve(self.dims,self.strides,air,S,R,*self.bound,src,w,taps,order,offsets,r2,
                r2/self.design.step,pulse,out,height,width)
    if not np.isfinite(out).all():
        raise ArithmeticError('Non-finite field')
    return out,pulse
