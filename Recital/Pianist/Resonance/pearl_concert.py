"""Build and validate the Pearl installation and saved actions. Use score_take.py to play.

The instrument stores force calibration, resonant poles and a shared acoustic
assembly. A performance supplies all hammer, key and pedal histories. No note
audio bank is built. See PEARL.md for reproducible commands and limitations.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
MUSIC = HERE.parents[2]
FS = 48000
MODEL = 'Recital/CommonGrand/1'
ACTION = 'Recital/ContinuedKeys/1'
MODAL = ('manifest', 'slot', 'instruction', 'phase', 'correlation', 'poles', 'impulses')
CONTROL = ('events', 'commands', 'pedal', 'moves', 'bars', 't', 'x')
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                 'NUMBA_NUM_THREADS', 'PRACTICE_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np


def destination(file):
    root = Path(os.environ.get("PEARL_OUTPUT", MUSIC / "output")).expanduser().resolve()
    path = Path(file).expanduser().resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"Choose a destination inside {root}")
    return path


def runtime(folder):
    path = destination(os.environ.get("PEARL_CACHE", folder))
    path.mkdir(exist_ok=True, parents=True)
    for key in ('TEMP', 'TMP', 'NUMBA_CACHE_DIR', 'RECITAL_RUNTIME_CACHE'):
        os.environ[key] = str(path)
    import numba
    numba.config.CACHE_DIR = str(path)


def signature(data):
    """Checksum numeric data and metadata independent of ZIP encoding."""
    s = sha256()
    for name in sorted(data):
        q = np.asarray(data[name])
        if q.dtype.hasobject:
            raise ValueError('Pickled data is not a piano component')
        header = json.dumps([name, q.dtype.str, q.shape], separators=(',', ':')).encode()
        s.update(len(header).to_bytes(4, 'little'))
        s.update(header)
        s.update(np.ascontiguousarray(q))
    return s.hexdigest()


def text(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def check_force(model, energy, load, split):
    if (energy.shape != (88, 13) or load.shape != (1144, 576) or split.shape != (1144, 3)
            or not all(np.isfinite(v).all() for v in (energy, load, split))
            or energy.min() <= 0. or min(load.min(), split.min()) < 0.
            or load.sum(1).min() <= 0.):
        raise ValueError('Missing physical calibration for a key or speed')
    np.testing.assert_allclose(load.sum(1), split.sum(1), atol=1.e-10, rtol=2.e-7)
    count = 0
    for i in model.roots:
        if i >= 1760 or not 3 <= i % 20 <= 15:
            continue
        force = model.parameters(i)[1]
        stored = load[(i // 20)*13 + i % 20 - 3]
        if not np.array_equal(stored[:len(force)], force) or stored[len(force):].any():
            raise ValueError(f'Wrong hammer grade at calibrated slot {i}')
        count += 1
    if count != 390:
        raise ValueError('Incomplete D calibration')


def build(physical, calibrated, crown, output, *, voice=None, plate=None, balance=None):
    import registration
    import common_plate
    import pearl_room
    import measured_d
    import voiced_d
    piano = registration.Instrument.read(physical)
    model = measured_d.Model.read(calibrated)
    wool = model.meta['calibration']['grading']
    changed = voiced_d.regulate(piano.setup.voice, **wool)
    if balance is not None:
        desc = json.loads(Path(balance).read_text(encoding='utf8'))
        if (voice is not None or desc['version'] != 'Recital/PearlBalance/1'
                or desc['radiation'] != model.fingerprint()):
            raise ValueError('Use a balance for this radiation model')
        voice = restore(pearl_room.Voice, desc['voice'])
    voice = voice or pearl_room.Voice()
    voice.check()
    plate = plate or common_plate.Settings()
    with np.load(physical, allow_pickle=False) as f:
        data = dict(f)
    instrument = json.loads(str(data['manifest']))
    instrument['setup']['voice'] = asdict(changed)
    data['manifest'] = text(instrument)
    with np.load(calibrated, allow_pickle=False) as f:
        data.update({'mode_'+k: f[k] for k in MODAL})
    with np.load(crown, allow_pickle=False) as f:
        check_force(model, f['energy'], f['impulse'], f['by_wire'])
        data.update({'trial_'+k: f[k] for k in ('energy', 'impulse', 'by_wire')})
    data['concert'] = text(dict(format=MODEL, name='Recital Pearl 88', rate=FS,
        radiation=model.fingerprint(), plate=asdict(plate), voice=asdict(voice),
        keys=88, wires=243, grade=wool, calibration=model.meta['calibration'],
        credit=model.meta['source'], changes=model.meta.get('modification', '')))
    digest = signature(data)
    with destination(output).open('xb') as f:
        np.savez(f, **data, identity=digest)
    return digest


def restore(cls, args):
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in args.items()})


@dataclass
class Concert:
    piano: object
    model: object
    energy: np.ndarray
    plate: object
    voice: object
    identity: str

    @classmethod
    def read(cls, file):
        import registration
        import common_plate
        import pearl_room
        import measured_d
        with np.load(file, allow_pickle=False) as f:
            desc = json.loads(str(f['concert']))
            if desc['format'] != MODEL or desc['rate'] != FS:
                raise ValueError('Wrong piano')
            digest = str(f['identity'])
            if signature({k: f[k] for k in f if k != 'identity'}) != digest:
                raise ValueError('Modified instrument')
            model = measured_d.Model({k: f['mode_'+k] for k in MODAL})
            if model.fingerprint() != desc['radiation']:
                raise ValueError('Wrong radiating body')
            voice = restore(pearl_room.Voice, desc['voice'])
            voice.check()
            plate = common_plate.Settings(**desc['plate'])
            energy = f['trial_energy']
            check_force(model, energy, f['trial_impulse'], f['trial_by_wire'])
        piano = registration.Instrument.read(file)
        return cls(piano, model, energy, plate, voice, digest)


@dataclass
class Take:
    meta: dict
    events: np.ndarray
    commands: np.ndarray
    pedal: np.ndarray
    moves: np.ndarray
    bars: np.ndarray
    t: np.ndarray
    x: np.ndarray
    soft: np.ndarray | None = None

    def descriptor(self):
        return SimpleNamespace(seconds=self.meta['length'], pedal=self.pedal, moves=self.moves)

    def check(self, instrument):
        m, e, c = self.meta, self.events, self.commands
        if (m['format'] != ACTION or m['rate'] != FS or m['model'] != instrument.identity
                or not 0. < m['length'] < 2400. or not 0. <= m['pre'] <= 30.
                or not 0. < m['gain'] <= 10.):
            raise ValueError('Incompatible piano, clock or gain')
        ms = int(np.ceil(m['length']*1000))
        if (e.ndim != 2 or e.shape[1] != 32 or (not len(e) and m.get('physical_contacts') != 1)
                or c.ndim != 2 or c.shape[1] != 15
                or self.moves.ndim != 2 or self.moves.shape[1] != 3
                or self.bars.ndim != 1 or self.pedal.ndim != 1 or self.t.ndim != 1
                or self.x.shape != (len(self.t), 88) or min(len(self.t), len(self.pedal)) < ms
                or not all(np.isfinite(getattr(self, k)).all() for k in CONTROL)):
            raise ValueError('Missing or invalid mechanical tracks')
        if self.soft is not None and (self.soft.ndim != 1 or len(self.soft) < ms
                or not np.isfinite(self.soft).all() or self.soft.min() < 0. or self.soft.max() > 1.):
            raise ValueError('Check the continuous una corda lane')
        if (np.min(self.t) != 0. or not np.allclose(np.diff(self.t), .001)
                or min(self.pedal.min(), self.x.min()) < 0.
                or max(self.pedal.max(), self.x.max()) > 1.
                or not np.isin(e[:, 0], np.arange(21, 109)).all()
                or not np.isin(e[:, 10], np.arange(-1, len(c))).all()
                or np.any(e[:, 14] < 0.) or np.any(np.diff(e[:, 14]) < 0.)
                or np.any(e[:, 14] >= m['length']) or np.any(e[:, 15] <= e[:, 14])
                or np.any(e[:, 16] <= 0.)):
            raise ValueError('Wrong range, timing or velocity')
        return self

    def master(self, wave):
        if (wave.shape != (round(self.meta['length']*FS), 2)
                or wave.dtype != np.float32 or not np.isfinite(wave).all()):
            raise ValueError('Incorrect field length or sample type')
        pre = np.zeros((round(self.meta['pre']*FS), 2), 'f')
        out = np.vstack((pre, wave))*float(self.meta['gain'])
        if not np.max(np.abs(out)) < 1.:
            raise ValueError('Choose a smaller constant gain')
        return out

    def store(self, file, instrument, reference=None):
        self.check(instrument)
        a = {k: getattr(self, k) for k in CONTROL}
        if self.soft is not None:
            a['soft'] = self.soft
        m = dict(self.meta, field='', master='')
        if reference is not None:
            y = self.master(reference)
            m.update(field=sha256(np.ascontiguousarray(reference)).hexdigest(),
                     master=sha256(np.ascontiguousarray(y)).hexdigest())
        a['manifest'] = text(m)
        with destination(file).open('xb') as f:
            np.savez_compressed(f, **a, checksum=signature(a))

    @classmethod
    def join(cls, performance, levers, instrument, gain=1.):
        with np.load(performance, allow_pickle=False) as a, np.load(levers, allow_pickle=False) as b:
            data = {k: (b if k in ('t', 'x') else a)[k] for k in CONTROL}
            if 'soft' in a:
                data['soft'] = a['soft']
            m = json.loads(str(a['manifest']))
        m.update(format=ACTION, instrument='Recital Pearl 88', model=instrument.identity,
                 gain=gain, near=instrument.voice.near_db, far=instrument.voice.far_db)
        return cls(m, **data).check(instrument)

    @classmethod
    def read(cls, file, instrument):
        with np.load(file, allow_pickle=False) as f:
            data = dict(f)
        if str(data.pop('checksum')) != signature(data):
            raise ValueError('Modified player movements')
        return cls(json.loads(str(data.pop('manifest'))), **data).check(instrument)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='job', required=True)
    command = commands.add_parser('compile')
    for key in ('physical', 'calibrated', 'crown', 'piano'):
        command.add_argument(key, type=Path)
    command.add_argument('--balance', type=Path)
    for job in ('join', 'check'):
        command = commands.add_parser(job)
        command.add_argument('piano', type=Path)
        if job == 'join':
            command.add_argument('performance', type=Path)
            command.add_argument('levers', type=Path)
            command.add_argument('--gain', type=float, default=1.)
        command.add_argument('keys', type=Path)
    parser.add_argument('--cache', type=Path)
    a = parser.parse_args()
    runtime(a.cache or Path(os.environ.get('PEARL_OUTPUT', MUSIC/'output'))/'InstrumentCache')
    if a.job == 'compile':
        digest = build(a.physical, a.calibrated, a.crown, a.piano, balance=a.balance)
        grand = Concert.read(a.piano)
        if digest != grand.identity:
            raise RuntimeError('Instrument did not round-trip')
        print(text(dict(model=digest, bytes=a.piano.stat().st_size)))
        return
    grand = Concert.read(a.piano)
    if a.job == 'join':
        Take.join(a.performance, a.levers, grand, a.gain).store(a.keys, grand)
    performance = Take.read(a.keys, grand)
    print(text(dict(model=grand.identity, events=len(performance.events),
                    length=performance.meta['length'], duration=performance.meta['pre']+performance.meta['length'])), flush=True)


if __name__ == '__main__':
    main()
