"""Write a standalone, silent touch desk with the installed key geometry.

Pass a new path in the output folder and, optionally, a short exercise and a voiced
excerpt. Group notes by notated position so the original attack order survives.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from . import key_press as kp
    from . import score_take
else:
    import key_press as kp
    import score_take


def geometry():
    p = kp.bed
    keys = {}
    labels = 'C C♯ D D♯ E F F♯ G G♯ A A♯ B'.split()
    for k in range(21, 109):
        b = int(k%12 in kp.BLACK)
        keys[k] = dict(label=labels[k%12]+str(k//12-1), raised=b, x=float(p.KEYX[k]),
                       caps=kp.surface(k), pivot=float(p.PIVOTS[b]), h=b*p.H-p.PZ,
                       rate=float(p.PITCH[b])/kp.DIP, action=kp.action(k))
    return dict(keys=keys, mu=kp.MU, off=kp.LET_OFF, ratio=kp.RATIO, g=kp.GRAVITY,
                flight=kp.FLIGHT, n=kp.STEPS, tail=kp.TAIL, width=p.W, bw=p.BW,
                sharp=p.Y, height=p.H, white=p.END, pz=p.PZ)


def example(doc):
    """Optional illustration. Verify with the actual three-pedal controls."""
    if not doc:
        return None
    piano = score_take.mechanics()
    x = score_take.plan(doc, piano)
    track = score_take.tracks(piano, x)
    M = piano.C.M
    chords, inputs = {}, {}
    for a in doc['notes']:
        spot = (a['bar'], a['beat'], a['key'])
        if spot in inputs or 'press' not in a:
            raise ValueError('Use one pressure per key at each written beat')
        p = a['press']
        if p['force_n'] > 18:
            raise ValueError('The touch desk supports 0 to 18 N')
        inputs[spot] = p
    for i, note in enumerate(x.r):
        row = track['events'][i]
        chords.setdefault((note.bar, note.beat), []).append(
            dict(key=note.key, t=(row[M.AT]-row[M.ON])*1000,
                 at=row[M.AT]*1000, press=inputs[note.bar, note.beat, note.key]))
    for rows in chords.values():
        first = min(note['at'] for note in rows)
        for note in rows:
            note['at'] -= first
    return dict(title=doc['title'], intention=doc['intention'],
                chords=[dict(bar=bar, beat=beat, rows=rows) for (bar, beat), rows in chords.items()])


def write(path, exercise=None, excerpt=None):
    if path.suffix.lower() != '.html':
        raise ValueError('Give a new .html filename')
    score_take.output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conf = geometry()
    conf['exercise'] = example(exercise)
    conf['excerpt'] = example(excerpt)
    source = Path(__file__).with_name('key_press_lab.html').read_text(encoding='utf8')
    data = json.dumps(conf, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    source = source.replace('/*GEOMETRY*/null', data.replace('<', r'\u003c'))
    with path.open('x', encoding='utf-8', newline='\n') as fp:
        fp.write(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('--exercise', type=Path)
    parser.add_argument('--excerpt', type=Path)
    args = parser.parse_args()
    write(args.target, score_take.load(args.exercise) if args.exercise else None,
          score_take.load(args.excerpt) if args.excerpt else None)
