"""Octave tuning experiment. Relative to un-stretched ET. No geometry edits."""
import numpy as np


def retension(keys,base,cents):
    delta = np.asarray(cents,dtype=float)
    if delta.shape!=(88,) or not np.isfinite(delta).all():
        raise ValueError('Need one finite offset per key')
    out = list(base)
    for key,ms in keys.items():
        for m in ms:
            i = m['member']
            L,x,mu,f,T,B = base[i]
            target = f*2**(delta[key-21]/1200)
            bend = B*T
            new_T = (2*L*target)**2*mu-bend
            if new_T<=0:
                raise ValueError('Invalid tension')
            out[i] = (L,x,mu,target,new_T,bend/new_T)
    return out


def partial(row,n):
    return n*row[3]*np.sqrt((1+n*n*row[5])/(1+row[5]))


def estimate(keys,base):
    def partials(delta):
        adjusted = retension(keys,base,delta)
        rows = [adjusted[keys[k][0]['member']] for k in range(21,109)]
        return np.array([[partial(r,n) for n in range(1,9)] for r in rows])
    return octave_checks(partials)


def octave_checks(partials):
    """Fit octave checks in cents. Smooth the changes across neighboring keys.
    The weights are trial choices for this instrument, not a tuning standard.
    """
    delta = np.zeros(88)
    eye = np.eye(88)
    for _ in range(5):
        hz = partials(delta)
        M,y = [],[]
        for a in range(76):
            b = a+12
            # Put more weight on higher pairs in the bass, 2:1 in the treble.
            center = np.interp(a+21,[21,37,48,57,69,81,96],[4,3.4,2.6,2,1.3,1,1])
            for n in range(1,5):
                w = np.exp(-.5*((n-center)/.65)**2)
                if hz[a,2*n-1]>7500:
                    continue
                diff = 1200*np.log2(hz[a,2*n-1]/hz[b,n-1])
                M.append(w*(eye[b]-eye[a]))
                y.append(w*(diff+delta[b]-delta[a]))
        M.extend(5*np.diff(eye,n=2,axis=0))
        y.extend(np.zeros(86))
        delta = np.linalg.lstsq(M,y,rcond=None)[0]
        delta -= delta[48]
    return delta
