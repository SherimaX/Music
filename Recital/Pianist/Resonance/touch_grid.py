"""Calibrate the operating points from the installed hammer, wool and wire model."""
import numpy as np

FS = 48000


def speed(layer):
    """Inverse nominal action law, neutral colour, standard impulse, no retrigger."""
    return 2.**((8.2 * (layer - .42) + 1. - 51.8) / 29.85)


def impact(instrument, key, layer, shift=0., velocity=None, voice=None):
    import wires
    v = speed(layer) if velocity is None else velocity
    by_wire = []
    def record(k, p, impulse):
        by_wire.extend(impulse[0])
    if not 0. <= shift <= 1. or not 0. < v <= 9.:
        raise ValueError("Expected normalized shift and hammer velocity in m/s")
    _, f, stats, _, _ = wires.play(key, [(.010, v, .040)], np.zeros(50),
        instrument.setup.voice if voice is None else voice,
        mobility=instrument.engine.board.mobility, soft=np.full(50, float(shift)), audit=record)
    force = f[480:]
    mask = np.flatnonzero(force > 0.)
    if not len(mask) or mask[-1] >= 576 or np.min(f) < 0. or not np.isfinite(f).all():
        raise ValueError(f"Invalid contact at MIDI {key}, velocity {v}")
    force = force[:mask[-1]+1].copy()
    np.testing.assert_allclose(force.sum()/FS, [sum(by_wire), stats[0,3]], atol=1.e-10, rtol=2.e-7)
    return force, np.array(by_wire), stats[0]


def grid(instrument, keys=range(21,109,3), shift=0.):
    """Force in N at 48 kHz, group impulses in N s."""
    result = {}
    for key in keys:
        for j in range(3,16):
            force, impulse, stats = impact(instrument, key, j, shift)
            result[f'h{20*(key-21)+j}'] = force
            result[f'j{20*(key-21)+j}'] = impulse
    return result
