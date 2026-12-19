"""Accelerate a stable receiver's exact zero-input tail.

Keep every sample. On float32 the finite-precision silent state can repeat.
Use only periods certified by byte equality of the complete state of every
section in a channel. No gate, energy threshold, truncation or noise injection.
"""
from __future__ import annotations
import numpy as np
from scipy import signal


def _zero_channel(sos, z, n):
    x=np.zeros(n, dtype=z.dtype)
    if n<2048:
        return signal.sosfilt(sos,x,zi=z)
    # First allow a short transient to finish. This numerical hint only
    # chooses a search length. A missed cycle falls back to the same filter.
    warm=min(n,8192 if np.max(np.abs(z))>1.e-33 else 64)
    y,st=signal.sosfilt(sos,x[:warm],zi=z)
    if warm==n:
        return y,st
    result=np.empty_like(x)
    result[:warm]=y
    left=n-warm
    if left>=2048:
        probe,_=signal.sosfilt(sos,x[:512],zi=st)
        bits=probe.view(np.int32)
        candidates=np.flatnonzero(bits[1:]==bits[0])+1
        for p in candidates[:10]:
            if not np.array_equal(bits[p:],bits[:-p]):
                continue
            # Never infer a cycle solely from the output sequence.
            one,end=signal.sosfilt(sos,x[:p],zi=st)
            if end.tobytes()!=st.tobytes():
                continue
            count,rest=divmod(left,int(p))
            tail=result[warm:]
            tail[:count*p].reshape(count,p)[:]=one
            if rest:
                tail[-rest:],st=signal.sosfilt(sos,x[:rest],zi=st)
            return result,st
    result[warm:],st=signal.sosfilt(sos,x[:left],zi=st)
    return result,st


def filter_pair(sos, x, *, axis=0, zi):
    if (axis!=0 or x.ndim!=2 or x.shape[1]!=2 or len(x)<4096 or
            x.dtype!=np.float32 or zi.dtype!=np.float32 or sos.dtype!=np.float32):
        return signal.sosfilt(sos,x,axis=axis,zi=zi)
    # The previous nonempty convolution may have left a partial overlap.
    if np.any(x[-2048:]):
        return signal.sosfilt(sos,x,axis=axis,zi=zi)
    start=0
    if x.any():
        start=int(np.flatnonzero(np.any(x,axis=1))[-1])+1
    # Preserve signed zeros on backends that expose them in the tail.
    if np.signbit(x[start:]).any():
        return signal.sosfilt(sos,x,axis=axis,zi=zi)
    out=np.empty_like(x)
    if start:
        out[:start],zi=signal.sosfilt(sos,x[:start],axis=axis,zi=zi)
    state=np.empty_like(zi)
    for ch in range(2):
        out[start:,ch],state[:,:,ch]=_zero_channel(sos,zi[:,:,ch],len(x)-start)
    return out,state
