"""End-to-end regressions on the installed Pearl. Writes only to a fresh study."""
from pathlib import Path
import sys
from pearl_studio import Studio, score


def run(dest, cache, original=None):
    out = score.output(dest)
    out.mkdir(parents=True)
    s = Studio(cache)
    from physical_contacts import Contact, Point, WireImpulse, solve
    from contact_example import study, press
    import numpy as np
    import soundfile as sf
    from issue import analyse

    def play(name, contacts, seconds=2.411, **options):
        a = solve(seconds,contacts,**options)
        t = a.take(s)
        audit = {}
        def inspect(sensed,info,dry,mechanism,field):
            audit.update(head=sensed['height'],loads=sensed['by_wire'],
                         impulses=sensed['impulse'],action=mechanism)
        y, r = s.render(t, inspect=inspect)
        assert y.shape == (round(seconds*1000)*48,2) and np.isfinite(y).all()
        assert len(audit['loads'])==len(t.events)
        if len(t.events):
            assert (audit['loads'].sum(1)>0).all() and y.any()
        r.update(field=score.digest(y),keys=t.events[:,0].tolist(),
                 speeds=t.events[:,16].tolist(),times=t.events[:,14].tolist(),
                 by_wire=audit['loads'].tolist(),peak=float(abs(y).max()))
        score.save(out/(name+'.json'),r)
        print(name,r['peak'],r['keys'],flush=True)
        return y,audit

    if original:
        original=Path(original)
        doc=score.load(original/'Performance.json')
        take=s.score(doc)
        C=s.piano.C
        saved=C.engine.Take.read(original/'Piano.keys.npz',s.grand)
        for key in (*C.engine.CONTROL,'soft'):
            np.testing.assert_array_equal(getattr(take,key),getattr(saved,key))
        y,_=s.render(saved)
        other,_=s.render(take)
        raw=sf.read(original/'Room.wav',dtype='float32')[0]
        data=dict(original=score.digest(raw), stored=score.digest(y),studio=score.digest(other),
                  old_max=float(abs(raw-y).max()),studio_max=float(abs(y-other).max()))
        score.save(out/'Compatibility.json',data)
        print(data,flush=True)
        np.testing.assert_allclose(raw,y,rtol=0,atol=2e-7)
        np.testing.assert_allclose(y,other,rtol=0,atol=2e-7)

    contacts,pedals=study()
    silent,audit=play('Silent',contacts[:1])
    assert not silent.any() and audit['head'][530,39]>.003
    # The additional wire port needs no key event and enters the same dampers.
    impulse=WireImpulse(580,60,0,.27,.00032,.00008)
    open_wire,w=play('Open',contacts[:1],impulses=[impulse],sostenuto=pedals['sostenuto'])
    shut_wire,_=play('Seated',[],impulses=[impulse],sostenuto=pedals['sostenuto'])
    norm=np.linalg.norm
    tail=slice(48000,65000)
    print('wire ratio',norm(open_wire[tail]),norm(shut_wire[tail]),flush=True)
    assert norm(open_wire[tail])>norm(shut_wire[tail]) and not w['loads'].size
    path=out/'Wire.wav'
    sf.write(path,open_wire*.65/abs(open_wire).max(),48000,subtype='PCM_24')
    print(analyse(path),flush=True)
    # Same force in two coordinate systems, with a different finger pose and x.
    polar=Point.polar(.18,(0,25),2.,0.,18.)
    a=Contact(60,(polar,Point.polar(.5,(0,25),2.,0.,18.)))
    b=Contact(60,tuple(Point(t,(6,25),polar.force,(1,0,-1)) for t in (.18,.5)))
    y,m=play('Polar',[a])
    z,n=play('Vector',[b])
    np.testing.assert_array_equal(y,z)
    # Same launch and impact, different release.
    longer=Contact(60,(polar,Point.polar(1.32,(0,25),2.,0.,18.)))
    hold,h=play('Later',[longer])
    np.testing.assert_array_equal(h['impulses'],m['impulses'])
    assert norm(hold[tail])>norm(y[tail])
    # All three pedals separately, including sympathetic sound without a C4 hit.
    lower=[press(48,.78,.985,2.55)]
    dry,d=play('Dry',lower)
    caught,c=play('Caught',contacts[:2],sostenuto=pedals['sostenuto'])
    empty,l=play('EmptyCatch',lower,sostenuto=pedals['sostenuto'])
    np.testing.assert_array_equal(c['action'],l['action'])
    assert c['head'][1100,39]>l['head'][1100,39]
    difference=norm((caught-empty)[tail])/norm(empty[tail])
    assert difference>1e-5
    right,r=play('Right',lower,damper=[(.68,0),(.76,.92),(1.51,.92),(1.6,0)])
    left,u=play('Left',lower,soft=[(.48,0),(.62,1),(1.45,1),(1.61,0)])
    assert norm(right[tail])>norm(dry[tail])
    assert not np.array_equal(u['loads'],d['loads'])
    play('Repeat',contacts[2:5],seconds=3.1)
    score.save(out/'Differences.json',dict(sympathetic_relative_rms=float(difference),
               wire_open_over_seated=float(norm(open_wire[tail])/norm(shut_wire[tail])),
               later_over_early=float(norm(hold[tail])/norm(y[tail]))))


if __name__=='__main__':
    run(*sys.argv[1:])
