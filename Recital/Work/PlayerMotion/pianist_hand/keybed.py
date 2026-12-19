"""One source of dimensions for solver, verification, and WebGL.
Black-key positions are reconstructed from two measured gap widths.
All physical positions start at the center of C4 at the lip.
"""
import numpy as np
try:
    from numba import njit
except ImportError:
    def njit(**kwargs):return lambda f:f
W=23.5
BW=11.65
TW=9.70
H=12.7
Y=50.
END=149.
# Fit the independently measured sharp locations symmetrically about
# D and G sharp. This preserves every between-sharp centre distance to
# within 0.010 mm while permitting an exact left-handed reflection.
PHOTO=np.array([9.325,37.399,78.757,105.541,132.306])
G2=PHOTO[1]-PHOTO[0]-BW
G3=(PHOTO[4]-PHOTO[2])/2-BW
BLACK_OFFSET=np.array([W-.5*(G2+BW),W+.5*(G2+BW),0.,4.5*W-(G3+BW),4.5*W,4.5*W+(G3+BW),0.])
WHITE_EDGE=.40
CLEAR=.43
COORD=np.array([0.,BLACK_OFFSET[0],W,BLACK_OFFSET[1],2*W,3*W,BLACK_OFFSET[3],4*W,BLACK_OFFSET[4],5*W,BLACK_OFFSET[5],6*W])
KEYX=np.array([7.*W*(k//12-5)+COORD[k%12] for k in range(129)])
DIPS=np.array([9.15,7.8])
PIVOTS=np.array([286.,297.31])
PZ=-40.30
PITCH=np.array([np.arcsin((DIPS[i]-.032)/float(PIVOTS[i]-(Y if i else 0.))) for i in range(2)])
for i in range(2):
    # Exact angle of forward key rotation about its balance pin.
    for j in range(6):
        dx=PIVOTS[i]-(Y if i else 0.);dz=(H if i else 0.)-PZ
        s,c=np.sin(PITCH[i]),np.cos(PITCH[i])
        PITCH[i]-=(dx*s+dz*(1.-c)-DIPS[i])/(dx*c+dz*s)
PROFILE=dict(white_pitch=W,front=0.,back=END,white_width=W-2*WHITE_EDGE,black_front=Y,black_height=H,
             black_width=BW,black_top_width=TW,sharp_centres=BLACK_OFFSET.tolist(),key_tail_clearance=CLEAR,
             gaps_white_mm=[G2,G3,G3],gaps_top_mm=[G2+BW-TW,G3+BW-TW,G3+BW-TW],
             pivot_y=PIVOTS.tolist(),pivot_z=PZ,dips=DIPS.tolist(),angle=PITCH.tolist(),
             label='Grand study 2.1',model='Symmetric fit to a Model D overhead photo. Lengths from D 534141, sharp taper from B 1984.',photo_sharp_x=PHOTO.tolist())
def keyx(k):
    i=int(np.floor(k))
    return float((i//7)*7*W+BLACK_OFFSET[i%7]) if k%1 else k*W
def blackx(x):
    i=np.floor(x/W).astype(int)
    return np.floor_divide(i,7)*(7*W)+BLACK_OFFSET[i%7]
def half(z):return .5*(BW+(TW-BW)*np.clip(z/H,0.,1.))
@njit(cache=True,inline='always')
def sharp(i):
    a=BLACK_OFFSET[i%7]
    return (i//7)*7*W+a if a else -5000.
@njit(cache=True,inline='always')
def hw(z):return .5*(BW+(TW-BW)*min(1.,max(0.,z/H)))
@njit(cache=True,inline='always')
def white_bounds(i,y):
    xl=i*W-W*.5+WHITE_EDGE
    xr=i*W+W*.5-WHITE_EDGE
    if y>=Y-.7:
        p=sharp(i-1);q=sharp(i)
        if p>-4500.:xl=p+.5*BW+CLEAR
        if q>-4500.:xr=q-.5*BW-CLEAR
    return xl,xr
@njit(cache=True,inline='always')
def local(y,z,b,h):
    if h<1.e-9:return y,z
    a=PITCH[b]*h
    s=np.sin(a);c=np.cos(a)
    p=PIVOTS[b]
    return p+(y-p)*c+(z-PZ)*s,PZ-(y-p)*s+(z-PZ)*c
@njit(cache=True,inline='always')
def down(y,b,h):
    a=PITCH[b]*h
    return (PIVOTS[b]-y)*np.tan(a)-((H if b else 0.)-PZ)*(1./np.cos(a)-1.)
def height_at(x,y,z):
    i=np.floor(x/W).astype(int);a=blackx(x)
    return np.where((BLACK_OFFSET[i%7]>0.)&(abs(x-a)<=half(z))&(y>=Y),H,0.)
def field(x,y,z):
    i=np.floor(x/W).astype(int);a=blackx(x)
    s=np.maximum.reduce([abs(x-a)-half(z),Y-y,z-H,y-END])
    return np.minimum(np.maximum.reduce([z,-y,y-END]),np.where(BLACK_OFFSET[i%7]>0.,s,99.))

def give(v,domain,bone,c,spacing):
    """Compress only pad sides that touch a neighbouring sharp.
    v in mm, measured in the keyboard frame. The rigid bone, the
    axial length and the lower support height remain unchanged.
    """
    idx=np.flatnonzero((domain>=bone-1)&(domain<=bone)&(v[:,1]>Y-3.)&(v[:,2]<H+5.))
    if len(idx)==0:return 0.
    x,y,z=v[idx].T
    u=np.maximum(z-H,0.)/4.
    b=np.maximum(Y-y,0.)/3.
    # The obstacle fades above the edge and in front of the black keys.
    radius=.5*spacing-half(z)-.075+3.4*(u*u+b*b)
    r=abs(x-c)
    # Positive derivative throughout. Avoid folding the mesh onto a plane.
    delta=r-radius+.68
    disp=np.minimum(2.29,np.maximum(delta,0.)**2/(np.maximum(delta,0.)+.68))
    v[idx,0]-=np.sign(x-c)*disp
    return float(np.max(disp))
