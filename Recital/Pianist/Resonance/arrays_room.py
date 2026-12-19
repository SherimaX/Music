"""Two or more independent stereo pairs sensing one motion in one room.

Transfer is linear after string contact. Combine the simulated acoustic
paths once before playback, retaining the time of flight to each array.
No audio files are inputs. The direct reference is local to each array.
"""
from copy import copy
from dataclasses import asdict,replace
import numpy as np


def levels(gain):
    """A gain shared by the two capsules, or one setting per channel.

    With [g,0] and [0,h] for two different pairs this is a spaced AB
    pickup. Only the left capsule of the first and the right capsule
    of the second feed the respective ears. No alignment or panning.
    """
    a = np.asarray(gain,dtype=float)
    if (a.shape not in ((),(2,)) or not np.isfinite(a).all() or
            np.min(a)<0. or np.max(a)<=0. or np.max(a)>5.):
        raise ValueError('Expected a positive gain or two nonnegative capsule gains')
    return a.tolist()


def plan(mic,gain):
    info = mic.details
    r = info['paths']
    s = mic.setup
    if info['seat']!='Stage pair' or info.get('additional'):
        raise ValueError('Use a single stage pair as a supplementary pair')
    return dict(position=info['location'],gain=levels(gain),
                air=asdict(s.air),pair=asdict(s.pair),
                wave=asdict(s.wave) if s.wave else None,
                rays=dict(count=r['points'],radius=r['aperture'],
                          range_m=r['length'],seed=r['seed']))


def move(s,cfg):
    from pickup import Array
    from recital_hall import Air
    from wavefield import Wave
    return replace(s,air=Air(**cfg['air']),pair=Array(**cfg['pair']),
                   wave=Wave(**cfg['wave']) if cfg.get('wave') else None)


def combine(primary,others):
    """Use gains relative to the acoustic direct reference at each pair.

    Mix complete pressure responses. Never align arrivals with a delay or
    send one mic through the room again. The unresolved diffuse part at
    different positions has independent phase. Its mean energy is shared.
    """
    if primary.details.get('additional'):
        raise ValueError('Use original positions as inputs')
    e = primary.engine
    out = copy(primary)
    out.engine = copy(e)
    out.details = dict(primary.details,additional=[])
    h = out.engine.hall = copy(e.hall)
    p = out.engine.pickup = copy(e.pickup)
    seeds = {primary.setup.air.seed}
    for mic,gain in others:
        gain = levels(gain)
        if mic.setup.air.seed in seeds:
            raise ValueError('Use independent diffuse-field seeds for distinct pairs')
        seeds.add(mic.setup.air.seed)
        plan_mic = plan(mic,gain)
        s = move(primary.setup,plan_mic)
        if (s.room!=mic.setup.room or s.build!=mic.setup.build or s.iron!=mic.setup.iron
                or s.radiation!=mic.setup.radiation or s.timber!=mic.setup.timber
                or s.voice.restraint!=mic.setup.voice.restraint
                or s.voice.mounted!=mic.setup.voice.mounted
                or s.voice.length_ratio!=mic.setup.voice.length_ratio
                or s.voice.winding!=mic.setup.voice.winding):
            raise ValueError('Expected the same instrument at every location')
        for k in ('humidity','pressure','celsius','absorption'):
            if getattr(primary.setup.air,k)!=getattr(mic.setup.air,k):
                raise ValueError('Room conditions differ')
        np.testing.assert_allclose(e.board.f,mic.engine.board.f,rtol=1.e-8)
        if (s.recoil!=mic.setup.recoil or
                hasattr(e.pickup,'head_ir')!=hasattr(mic.engine.pickup,'head_ir')):
            raise ValueError('Different hammer radiation models')
        if s.recoil is not None:
            a,b = s.voice,mic.setup.voice
            if (a.pressed_density,a.wood_density,a.shank)!=(b.pressed_density,b.wood_density,b.shank):
                raise ValueError('Use the same moving assembly')
        for source,target,names in ((mic.engine.hall,h,['early','late','direct']),
                                    (mic.engine.pickup,p,['ir','front_ir','side_ir','pull_ir','head_ir'])):
            for name in names:
                if hasattr(source,name):
                    inc = getattr(source,name)
                    if isinstance(gain,list):
                        if inc.ndim!=3 or inc.shape[1]!=2:
                            raise ValueError('Expected a pair of pressure responses')
                        g = np.asarray(gain,dtype=inc.dtype)[None,:,None]
                    else:
                        g = gain
                    setattr(target,name,getattr(target,name)+g*inc)
        out.details['additional'].append(plan_mic)
    h.rays = h.direct,h.early
    return out
