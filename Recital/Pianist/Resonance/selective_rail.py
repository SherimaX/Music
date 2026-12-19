"""Encode a selective damper rail for the continuous Pearl piano.

The mounted solver takes a common tray and 88 independent supports. It uses
the latter only in dampers.key_lane, dampers.motion and landing.support.
Express the latch floor in the same units as a key-driven underlever. No
hammer, command, key return or common damper motion is added to the action.
Keep the original key travel separately from the *support* file used to play.
"""
import numpy as np


def supports(clock, travel, right, middle, catches, last):
    """Arm at the .5 edge on already lifted levers and let go on the return.

    The sostenuto tab supports just below the lifted height. Taking the higher
    support at each instant preserves key and right pedal control on repeats.
    The latch is a kinematic approximation. After release the original damper
    head dynamics determine the fall. No ringing audio is spliced in.
    """
    if (travel.shape!=(len(clock),88) or right.shape!=middle.shape or
            right.shape!=clock.shape or not np.allclose(np.diff(clock),.001)):
        raise ValueError('Expected all controls on one millisecond clock')
    if any(not np.isfinite(x).all() or x.min()<0 or x.max()>1 for x in (travel,right,middle)):
        raise ValueError('Lever outside the action')
    result=travel.copy()
    edges=np.flatnonzero(np.diff((middle>.5).astype(int)))+1
    if len(edges)!=2*len(catches) or middle[0]>.5 or middle[-1]>.5:
        raise ValueError('Incomplete pedal movement')
    for (lo,hi),catch in zip(edges.reshape(-1,2),catches):
        if (lo,hi)!=(catch['frame'],catch['off_frame']):
            raise ValueError('Different clock for latch and keys')
        if right[lo]>.17:
            raise ValueError('Lift the common tray before selecting dampers')
        chosen=(np.flatnonzero(travel[lo]>.45)+21).tolist()
        if chosen!=catch['keys'] or any(k>last for k in chosen):
            raise ValueError(('Check the actual held keys',chosen,catch))
        for k in chosen:
            j=k-21
            floor=float(travel[lo,j])-.05
            if floor<.68:
                raise ValueError(('Underlever too low to catch',k,lo))
            end=min(len(clock),hi+13)
            lane=np.minimum(1.,np.maximum(0.,(hi+12-np.arange(lo,end))/12.))
            locked=result[lo:end,j]
            np.maximum(locked,floor*lane,out=locked)
    return result
