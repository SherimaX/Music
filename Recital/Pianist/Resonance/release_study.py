"""Same phrase and a short exposed release, EBU R128 matched pairs."""
from pathlib import Path
import sys
from pearl_studio import Studio, score


def compare(studio, doc, out):
    import numpy as np
    import soundfile as sf
    from issue import analyse
    out.mkdir()
    score.save(out/'Input.json', doc)
    take = studio.score(doc)
    reports = {}
    def check(sensed, info, dry, action, field):
        audit = {k:score.digest(np.ascontiguousarray(v)) for k,v in sensed.items()}
        audit.update(action=score.digest(action), stations=score.digest(field.field))
        if reports:
            assert reports['Before']['audit'] == audit
        report_audit.update(audit)
    for name in ('Before','After'):
        report_audit = {}
        y, r = studio.render(take, footprint=name=='After', inspect=check)
        path = out/(name+'-field.wav')
        with sf.SoundFile(path, 'x', 48000, 2, 'FLOAT', format='WAV') as f:
            f.write(y)
        reports[name] = dict(timing=r, raw=analyse(path), field=score.digest(y), audit=report_audit)
        if name=='Before':
            original = y
    target = min(-17., *(v['raw']['integrated_lufs']-v['raw']['true_peak_dbtp']-2
                          for v in reports.values()))
    for name, signal in [('Before',original),('After',y)]:
        r = reports[name]
        gain = target-r['raw']['integrated_lufs']
        path = out/(name+'.wav')
        sf.write(path,signal*10**(.05*gain),48000,subtype='PCM_24')
        r.update(delivery=analyse(path), gain=gain)
        print(name, r['field'], r['delivery'], flush=True)
        assert abs(r['delivery']['integrated_lufs']-target)<.2
        assert r['delivery']['true_peak_dbtp']<0
    score.save(out/'Comparison.json',reports)


if __name__ == '__main__':
    src, dest, cache = sys.argv[1:]
    out = score.output(dest)
    out.mkdir(parents=True)
    studio = Studio(cache)
    compare(studio, score.load(Path(src)), out/'Phrase')
    compare(studio, dict(title='D and its octave', seconds=4.3,
            intention='Hear the pad arrive twice, with and without the tray.',
            notes=[dict(key=k,on=t,end=t+.53,bar=1,beat=i,hand=1,velocity=61)
                   for i,(k,t) in enumerate([(38,.24),(50,1.78)])],
            damper=[[1.82,2.75]]), out/'Lift')
