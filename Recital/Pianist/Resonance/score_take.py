"""A piece-independent, one-take front end for the local three-pedal Recital Pearl 88.

Read the performed score rather than a reference recording. Check action timings
without sounding the piano, play once, and export again from the untouched field
if any codec fails. Use a separate Python process for the piano imports.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VOLUME = Path(os.environ.get('PEARL_OUTPUT', ROOT / 'output')).expanduser().resolve()
SR = 48000
sys.dont_write_bytecode = True


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False,
                  default=lambda n: n.item())
        f.write('\n')


def output(path):
    folder = Path(path).expanduser().resolve()
    if folder == VOLUME or not folder.is_relative_to(VOLUME):
        raise ValueError(f"Use a fresh take folder inside {VOLUME}. Set PEARL_OUTPUT to change the root.")
    return folder


def mechanics():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import concert
    return concert


def plan(doc, piano):
    import numpy as np
    P, C = piano.P, piano.C
    extra = set(doc) - {'title', 'composer', 'intention', 'seconds', 'bars', 'notes',
                        'damper', 'soft', 'sostenuto', 'seat', 'action_db'}
    if extra:
        raise ValueError(f'Unrecognized score controls: {sorted(extra)}')
    for key in ('title', 'intention'):
        if not isinstance(doc.get(key), str) or not doc[key].strip():
            raise ValueError(f'Include {key} in the performance plan.')
    if doc.get('seat', 'salon') not in piano.POSITIONS:
        raise ValueError('Unknown listening position')
    if not math.isfinite(doc.get('action_db', -15.)):
        raise ValueError('Invalid action level')
    ticks = round(doc['seconds'] * 1000)
    if not 0 < ticks < 2_400_000:
        raise ValueError('The Pearl instance accepts less than 40 min including the tail.')
    bars = np.asarray(doc.get('bars', [0.]), dtype=float)
    if (bars.ndim != 1 or not len(bars) or not np.isfinite(bars).all()
            or not (np.diff(bars) > 0).all() or bars[0] < 0 or bars[-1] >= ticks/1000):
        raise ValueError('Give bar starts in ascending seconds within the performance.')
    actions = []
    for index, row in enumerate(doc['notes']):
        stroke = None
        try:
            if 'press' in row:
                if __package__:
                    from .key_press import prepare
                else:
                    from key_press import prepare
                row, stroke = prepare(row)
            note = P.Tone(**row)
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(f'Note {index}: {err}') from err
        vals = [note.velocity, note.on, note.end, note.beat, note.shade, note.touch, note.gate]
        if (not np.isfinite(vals).all() or type(note.key) is not int or not 21 <= note.key <= 108
                or note.hand not in (0, 1) or not 0 < note.on < note.end < ticks/1000
                or not 0 < note.velocity <= 127 or (stroke is None and not 0 < note.touch <= 1)
                or not 0 <= note.gate <= 1):
            raise ValueError(f'Invalid action at note {index} (bar {note.bar}, key {note.key}).')
        actions.append((note, stroke))
    if not actions:
        raise ValueError('Empty score')
    actions.sort(key=lambda pair: (pair[0].on, pair[0].key))
    notes = [note for note, _ in actions]
    presses = {i: s for i, (_, s) in enumerate(actions) if s is not None}
    e, f = P.strikes(notes, C.M, iterations=6, presses=presses)
    t = np.arange(ticks) * .001
    if min(e[:, C.M.ON]) < 0 or max(e[:, C.M.OFF]) + .075 > t[-1]:
        raise ValueError('Leave time for the first key entry and last key return.')
    pedals = piano.Pedals(None)
    for name, method in [('damper', pedals.stroke), ('soft', pedals.colour),
                         ('sostenuto', pedals.catch)]:
        for row in doc.get(name, []):
            if not 0 <= row[0] < row[1] <= t[-1]:
                raise ValueError(f'{name} outside the clock: {row}')
            method(*row)
    feet = pedals.lanes(t, e, C.M, 0.)
    if max(feet.pedal[-1], feet.soft[-1], feet.mid[-1]) > .001:
        raise ValueError('Leave room for the last pedal to rise.')
    return SimpleNamespace(t=t, r=notes, e=e, eff=f, feet=feet, bars=bars, presses=presses)


def tracks(piano, x):
    import numpy as np
    import dampers
    C = piano.C
    e, f, levers = C.keystrokes(x)
    feet = x.feet
    support = C.supports(x.t, levers, feet.pedal, feet.mid, feet.caps, dampers.LAST)
    if not np.isfinite(e).all() or not np.isfinite(f).all():
        raise ValueError('Nonfinite action controls')
    ms = int(np.ceil(feet.seconds * 1000))
    # Some decimal durations occupy one more clock sample in the piano's
    # ceiling convention. Pad controls, never musical time or the waveform.
    tail = ms - len(x.t)
    return dict(events=e, commands=f, pedal=np.pad(feet.pedal, (0, tail)),
                moves=feet.moves, bars=x.bars, t=np.arange(ms)*.001,
                x=np.pad(support, ((0, tail), (0, 0))), soft=np.pad(feet.soft, (0, tail)))


def play(source, destination=None, *, studio=None):
    raw = source.read_bytes()
    doc = json.loads(raw.decode('utf-8-sig'))
    if destination is not None:
        directory = output(destination)
        if directory.exists():
            raise FileExistsError(directory)
    piano = mechanics()
    C = piano.C
    x = plan(doc, piano)
    controls = tracks(piano, x)
    print(doc['title'], len(x.r), 'attacks,', x.feet.seconds, 's, captured',
          [c['keys'] for c in x.feet.caps], flush=True)
    if x.presses:
        strokes = list(x.presses.values())
        delays = [s.duration_s * 1000 for s in strokes]
        print(f'{len(strokes)} pressure inputs, {min(delays):.2f}–{max(delays):.2f} ms '
              f'to the string, {sum(s.limited for s in strokes)} friction-limited estimates.')
    if destination is None:
        return
    seat = doc.get('seat', 'salon')
    if studio is not None and studio.seat != seat:
        raise ValueError('Choose a Studio with the recording position specified in the score')
    directory.mkdir(parents=True)
    with (directory/'Performance.json').open('xb') as f:
        f.write(raw)
    if studio is None:
        cache = directory/'Work'/'Pearl88'
        if __package__:
            from .pearl_studio import Studio
        else:
            from pearl_studio import Studio
        studio = Studio(cache, seat=seat)
    grand = studio.grand
    meta = dict(format=C.engine.ACTION, model=grand.identity, piece=doc['title'],
                instrument='Recital Pearl 88', trial='one', rate=SR, pre=0., gain=1.,
                length=x.feet.seconds, score=digest(raw), begin=0.,
                action_mic_db=doc.get('action_db', -15.), near=grand.voice.near_db,
                far=grand.voice.far_db, selective_rail=x.feet.caps, seat_name=seat,
                curve=piano.CURVES[seat], recording=asdict(grand.voice), continue_held='bounded')
    take = C.engine.Take(meta, **controls).check(grand)
    signature = C.engine.signature(controls)
    save(directory/'Before.json', dict(piano=grand.identity, plan=digest(raw),
         controls=signature, seat=seat, notes=len(x.r), catches=x.feet.caps,
         script=digest(Path(__file__).read_bytes())))
    def progress(i, solving, _record, end):
        if i == end or not i % 40960:
            print(f'Keys {i/1000:.3f} / {end/1000:.3f} s. Solver {solving:.1f} s.', flush=True)
    y, report = studio.render(take, progress=progress)
    import numpy as np
    import soundfile as sf
    if (y.shape != (48*len(x.t), 2) or y.dtype != np.float32 or not np.isfinite(y).all()
            or not np.max(np.abs(y)) > 0):
        raise ValueError('Invalid field')
    with sf.SoundFile(directory/'Room.wav', 'x', SR, 2, 'FLOAT', format='WAV') as f:
        f.write(y)
    save(directory/'Field.json', dict(plan=digest(raw), sha256=digest(y), report=report))
    take.meta['gain'] = min(9., .83 / float(np.max(np.abs(y))))
    take.store(directory/'Piano.keys.npz', grand, reference=y)
    stored = C.engine.Take.read(directory/'Piano.keys.npz', grand)
    if stored.meta['field'] != digest(y):
        raise ValueError('Stored field and action disagree')
    print('Recorded. Exporting this field.', flush=True)
    export(directory, 'Release')

def tags(paths, doc):
    from mutagen.flac import FLAC
    from mutagen.wave import WAVE
    from mutagen.mp3 import MP3
    from mutagen.id3 import TIT2, TPE1, TCOM, COMM
    from issue import COMMENT
    artist = 'Recital · Pearl 88'
    flac = FLAC(paths['flac'])
    flac['TITLE'], flac['ARTIST'], flac['COMMENT'] = doc['title'], artist, COMMENT
    if doc.get('composer'):
        flac['COMPOSER'] = doc['composer']
    flac.save()
    for ext, parser in [('wav', WAVE), ('mp3', MP3)]:
        f = parser(paths[ext])
        if f.tags is None:
            f.add_tags()
        f.tags.add(TIT2(encoding=3, text=[doc['title']]))
        f.tags.add(TPE1(encoding=3, text=[artist]))
        if doc.get('composer'):
            f.tags.add(TCOM(encoding=3, text=[doc['composer']]))
        f.tags.add(COMM(encoding=3, lang='eng', desc='', text=[COMMENT]))
        f.save()


def export(directory, label):
    """Convert one stored floating point field. No calls to the instrument."""
    import subprocess
    import soundfile as sf
    import numpy as np
    from imageio_ffmpeg import get_ffmpeg_exe
    mechanics()
    from issue import analyse
    if not label or label in {'.', '..'} or Path(label).name != label or ':' in label:
        raise ValueError('Use a new release folder name, not a path.')
    dest = directory/label
    if dest.exists():
        raise FileExistsError(dest)
    source = directory/'Performance.json'
    doc = load(source)
    field = load(directory/'Field.json')
    before = load(directory/'Before.json')
    if not field['plan'] == before['plan'] == digest(source.read_bytes()):
        raise ValueError('Score changed after recording')
    room = directory/'Room.wav'
    info = sf.info(room)
    frames = round(doc['seconds']*1000)*48
    if (info.subtype, info.channels, info.samplerate, info.frames) != ('FLOAT', 2, SR, frames):
        raise ValueError('Field length, sample rate, or format changed')
    peak = analyse(room)['true_peak_dbtp']
    if not math.isfinite(peak):
        raise ValueError('Cannot measure the field')
    # Constant gain, preserving large-scale dynamics and the quiet tail.
    gain_db = min(19., -1.6 - peak)
    gain = 10.**(gain_db/20)
    base = directory.parent.name + '-' + directory.name
    dest.mkdir()
    paths = {ext:dest/(base+'.'+ext) for ext in ['wav','flac','mp3']}
    rng = np.random.default_rng(183623)
    original, words = hashlib.sha256(), hashlib.sha256()
    with (sf.SoundFile(room) as raw,
          sf.SoundFile(paths['wav'], 'x', SR, 2, 'PCM_24', format='WAV') as wave,
          sf.SoundFile(paths['flac'], 'x', SR, 2, 'PCM_24', format='FLAC') as flac):
        for block in raw.blocks(blocksize=SR, dtype='float32'):
            original.update(block)
            values = block.astype('float64')*(gain*8388608)
            rounded = np.rint(values+rng.random(values.shape)-rng.random(values.shape))
            if not np.max(np.abs(rounded)) < 8388607:
                raise ValueError('Unexpected clipping')
            codes = rounded.astype('int32') << 8
            words.update(codes)
            wave.write(codes)
            flac.write(codes)
    if original.hexdigest() != field['sha256']:
        raise ValueError('Raw samples changed after recording')
    subprocess.run([get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-xerror', '-n',
                    '-i', str(paths['flac']), '-map', '0:a', '-c:a', 'libmp3lame',
                    '-b:a', '320k', '-ar', str(SR), '-write_xing', '1', str(paths['mp3'])],
                   check=True)
    tags(paths, doc)
    result = dict(title=doc['title'], field=original.hexdigest(), gain_db=gain_db,
                  pcm=words.hexdigest(), frames=frames, rate=SR, channels=2, files={})
    for ext, file in paths.items():
        h = hashlib.sha256()
        count = 0
        with sf.SoundFile(file) as stream:
            if (stream.channels, stream.samplerate) != (2, SR):
                raise ValueError(f'Wrong stream format in {file}')
            for buf in stream.blocks(blocksize=SR, dtype='int32'):
                h.update(buf)
                count += len(buf)
            if ext != 'mp3' and (stream.subtype != 'PCM_24' or h.digest() != words.digest()):
                raise ValueError(f'Lossless round-trip failed for {file}')
        report = analyse(file)
        if count != frames or not math.isfinite(report['true_peak_dbtp']) or report['true_peak_dbtp'] >= 0:
            raise ValueError(f'Check length and peaks in {file}')
        with file.open('rb') as f:
            report['sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
        result['files'][file.name] = report
        print(file, count, 'frames', report['true_peak_dbtp'], 'dBTP', flush=True)
    save(dest/'Master.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('check', 'play'):
        p = commands.add_parser(name)
        p.add_argument('plan', type=Path)
        if name == 'play':
            p.add_argument('take', type=Path)
    p = commands.add_parser('export')
    p.add_argument('take', type=Path)
    p.add_argument('label', nargs='?', default='Release')
    args = parser.parse_args()
    if args.command == 'export':
        export(output(args.take), args.label)
    else:
        play(args.plan, getattr(args, 'take', None))


if __name__ == '__main__':
    main()
