"""Isolated Pearl auditions. Launch in a fresh process, as for score_take."""
from dataclasses import replace
from time import perf_counter

if __package__:
    from . import score_take as score
else:
    import score_take as score


class Studio:
    def __init__(self, cache, *, seat='salon'):
        self.piano = score.mechanics()
        if seat not in self.piano.POSITIONS:
            raise ValueError('Unknown recording position')
        self.seat = seat
        C = self.piano.C
        C.CACHE = score.output(cache)
        grand = C.start()
        self.grand = replace(grand, voice=self.piano.seat(grand, seat))
        import pipelined_mics
        self.prepared = pipelined_mics.Prepared(self.grand)

    def take(self, seconds, controls, native=False):
        C = self.piano.C
        meta = dict(format=C.engine.ACTION, model=self.grand.identity, rate=48000,
                    length=seconds, pre=0., gain=1., physical_contacts=int(native),
                    seat_name=self.seat, action_mic_db=-15., continue_held='bounded')
        return C.engine.Take(meta, **controls).check(self.grand)

    def score(self, doc):
        if doc.get('seat', 'salon') != self.seat:
            raise ValueError('Use the recording position specified in the score')
        x = score.plan(doc, self.piano)
        take = self.take(x.feet.seconds, score.tracks(self.piano, x))
        take.meta['action_mic_db'] = doc.get('action_db', -15.)
        return take

    def render(self, take, *, footprint=None, inspect=None, progress=None):
        import pipelined_mics as pm
        import pearl_room
        import pearl_field
        import numba
        import numpy as np
        from air import response
        if take.meta.get('seat_name','salon') != self.seat:
            raise ValueError('Check the saved recording position')
        start = perf_counter()
        if footprint is None:
            footprint = take.meta.get('footprint',False)
        g = self.grand
        threads = numba.get_num_threads()
        workers = min(threads, 6)
        core, field, report = pm.start(g, take, threads, max(3, workers),
                                       prepared=self.prepared, progress=progress)
        e = take.events
        sensed = pearl_field.measured(core, e)
        wires = sum(q.count for q in core.courses)
        if len(core.courses)!=88 or wires!=243 or not all(np.isfinite(v).all() for v in sensed.values()):
            raise ArithmeticError('Incomplete installation or invalid physical state')
        del core
        before_reference = perf_counter()
        neutral = pearl_room.reference(g.piano, g.piano.setup.voice, e)
        report['reference'] = perf_counter()-before_reference
        d = take.descriptor()
        with pearl_room.Room(g.model, score.ROOT) as room:
            extra = dict(footprint=True) if footprint else {}
            before_colour = perf_counter()
            dry, action, info = room.colour(d, e, take.commands, sensed, neutral,
                                           g.voice, continue_held='bounded', workers=workers, **extra)
            report['colour'] = perf_counter()-before_colour
            gain = 10**(.05*take.meta['action_mic_db'])
            y = response(room.finish(d, dry, action*gain, field, g.voice), self.seat)
        energy = sensed['impulse'].sum(1)
        report.update(keys=88,wires=wires,impulses=len(e),instrument=g.identity,
                      weakest=float(energy.min()) if len(e) else None,
                      strongest=float(energy.max()) if len(e) else None,
                      max_arrival_shift=int(np.max(abs(info[:,2]))) if len(e) else 0)
        report.update(render=perf_counter()-start, footprint=footprint)
        if inspect:
            inspect(sensed, info, dry, action, field)
        return y, report
