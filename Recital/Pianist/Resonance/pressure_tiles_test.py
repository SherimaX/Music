"""Compare causal wave propagation against a full-volume time step."""
from types import SimpleNamespace
import numpy as np
import pressure_tiles
import wavefield

def box():
    # No interpolation across a wall. Round trips can reach all faces
    # including the small, partially open partition between two taps.
    shape=np.array([41,34,39],dtype=np.int64)
    s=np.array([shape[1]*shape[2],shape[2],1])
    a=np.zeros(shape,bool)
    a[2:-2,2:-2,2:-2]=True
    a[8:12,4:6,4:9]=False
    f=a.ravel()
    closed=np.zeros((3,len(f)),np.int8)
    for d in range(3):
        closed[d]=(f!=np.roll(f,-s[d]))
    closed[1].reshape(shape)[3:19,13,7:21]=1
    rng=np.random.default_rng(3240)
    beta=rng.uniform(.01,.21,size=closed.shape).astype('f')
    r=.5485
    b=wavefield.boundaries(s,closed,beta,f,r)
    ghosts=np.unique(b[1][~f[b[1]]])
    taps=np.array([[18,17,7],[12,11,10],[5,13,9],[31,25,29],[30,2,2],[6,6,21],[21,28,33],[18,17,7]])@s
    src=(np.array([11,12,12])+np.indices((2,2,2)).reshape(3,8).T)@s
    w=rng.random(8);w/=w.sum()
    space=SimpleNamespace(ear=lambda x:(src,w),dims=shape,strides=s,design=SimpleNamespace(step=.0574),
                          fluid=f,bound=b,courant=r,rate=9600.)
    return space,ghosts,taps.astype(np.int32)


def check():
    space,ghosts,taps=box()
    src,w=space.ear(None)
    result=[]
    for count,h,d in ((1,8,1),(4,1,2),(19,9,4),(34,64,7),(137,12,2),(273,16,5)):
        y,pulse=pressure_tiles.solve(space,None,taps,count/space.rate,h,d)
        expected=np.empty_like(y)
        r2=space.courant**2
        wavefield.propagate(space.dims,space.strides,*space.bound,ghosts,src,w,taps,r2,
                            r2/space.design.step,pulse,expected)
        diff=np.linalg.norm(y-expected)/max(np.linalg.norm(expected),1.e-12)
        if diff>3.e-6:raise AssertionError((count,h,d,diff))
        result.append([count,h,d,float(diff),int(np.count_nonzero(y!=expected))])
    return result


if __name__=='__main__':
    print(check())
