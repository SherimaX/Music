"""Sparse external impulses applied before the 1 ms shared plate step."""
from collections import defaultdict
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WireImpulse:
    ms: int
    key: int
    wire: int
    fraction: float
    vertical_ns: float
    lateral_ns: float = 0.

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.ms,self.key,self.wire))
                or self.ms<0 or not 21<=self.key<=108 or not 0<=self.wire<3
                or not 0<self.fraction<1
                or not 0<np.hypot(self.vertical_ns,self.lateral_ns)<=.002):
            raise ValueError('Check clock, key, member, interior position or impulse (0..2 mN s)')


def schedule(core, rows):
    import wires
    members,scale,_ = wires.regulated(core.voice)
    by_time = defaultdict(list)
    for row in rows:
        p = WireImpulse(**row)
        q = core.courses[p.key-21]
        if q.key!=p.key or p.wire>=q.count or p.ms>=core.ms:
            raise ValueError('Wire or time outside this performance')
        length,_,mu,*_ = scale[members[p.key][0]['member']]
        # Same complex modal velocity convention and effective mass as wires.modes.
        # Approximate the source shape with the ideal pinned-string eigenfunctions.
        order = np.arange(1,q.full+1)
        shape = np.sin(np.pi*p.fraction*order)/(.5*mu*length)
        change = -1j*np.outer([p.vertical_ns,p.lateral_ns],shape)
        by_time[p.ms].append((q,p.wire,change))
    return sorted(by_time.items())


def apply(core, changes):
    for q,wire,change in changes:
        core.z[:,q.key-21,wire,:q.full] += change
        flags = q.packet[1][-2]  # coherent_key._buffers: awake partial count, active
        flags[1],flags[3] = q.full,1
