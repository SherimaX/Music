"""Small end-to-end pressure study. Use a new destination each time."""
from dataclasses import asdict
from pathlib import Path
import sys

if __package__:
    from .pearl_studio import Studio, score
    from .physical_contacts import Point, Contact, solve
else:
    from pearl_studio import Studio, score
    from physical_contacts import Point, Contact, solve


def press(key, begin, end, force):
    return Contact(key, tuple(Point.polar(t, (0,25), force) for t in (begin,end)))


def study():
    # Lift C4 without sounding it, catch it, answer C3 on the same strings.
    contacts = [
        Contact(60,tuple(Point.polar(t,(0,25),f) for t,f in
                         [(.08,.62),(.43,.62),(.46,.92),(.69,.92)])),
        press(48,.78,.985,2.55),
        Contact(60,(Point.polar(2.,(-4,21),2.,0.,20.,(0,1,-1)),
                    Point(2.036,(0,33),(.3,-.4,-1.8),(0,1,-2)),
                    Point(2.090,(2,46),(0,0,-.8),(0,1,-3))), 'finger'),
        press(60,2.024,2.090,.45),
        press(60,2.124,2.35,3.),
        press(64,2.53,2.89,1.85),
        press(67,2.96,3.44,1.65)]
    pedals = dict(sostenuto=[(.48,0),(.56,1),(1.52,1),(1.61,0)],
                  damper=[(2.39,0),(2.47,.87),(3.68,.87),(3.8,0)],
                  soft=[(2.2,0),(2.49,.85),(3.48,.85),(3.72,0)])
    return contacts,pedals


def run(dest, cache=None):
    out = score.output(dest)
    out.mkdir(parents=True)
    contacts, pedals = study()
    score.save(out/'Input.json',dict(seconds=5.6,contacts=list(map(asdict,contacts)),**pedals,
               intention='Let the silently opened octave answer, then play a close pair into E and G.'))
    studio = Studio(cache or out/'Work')
    import numpy as np
    import soundfile as sf
    action = solve(5.6,contacts,**pedals)
    take = action.take(studio)
    print(action.catches, take.events[:,[0,14,16]])
    def inspect(sensed, info, dry, mechanism, field):
        np.savez_compressed(out/'Delivery.npz', **sensed,arrival=info,travel=action.travel,
                            **action.lanes,**action.feedback[60])
    take.meta['footprint'] = True
    y,report = studio.render(take,footprint=True,inspect=inspect)
    take.meta['gain'] = min(9.,.8/float(np.max(np.abs(y))))
    take.store(out/'Player.keys.npz',studio.grand,reference=y)
    sf.write(out/'Contacts.wav',take.master(y),48000,subtype='PCM_24')
    score.save(out/'Report.json',dict(catches=action.catches,blows=list(map(asdict,action.blows)),
                                     render=report,field=score.digest(y)))


if __name__ == '__main__':
    run(*sys.argv[1:])
