"""Fast, independent CPU experiments. Keep the action data outside this solver."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[var] = '1'

from dataclasses import dataclass
from time import perf_counter
import numpy as np

import piano
from wires import Voice, fixed, verify_geometry, play, SR
from radiation import Timber, Room, Soundboard, Hall


@dataclass
class Recording:
    audio: np.ndarray
    elapsed: float
    strikes: list
    dry: np.ndarray | None
    response: np.ndarray | None
    direction: np.ndarray | None = None


def ordered(groups,compute,workers):
    """Only the independent lifetimes overlap. Return them in score order.

    Bound work in flight, including completed buffers waiting for pressure
    accumulation. One worker is the default. No audio device is needed.
    """
    if not isinstance(workers,int) or workers<1:
        raise ValueError("Require at least one CPU worker")
    if workers==1:
        yield from map(compute,groups)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice
    stream = iter(groups)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = deque(pool.submit(compute,item) for item in islice(stream,workers+1))
        while jobs:
            job = jobs.popleft()
            item = next(stream,None)
            if item is not None:
                jobs.append(pool.submit(compute,item))
            yield job.result()


class Grand:
    def __init__(self,timber=Timber(),hall=None,board=None):
        verify_geometry()
        self.hall = Hall() if hall is None else hall
        self.board = Soundboard(fixed()[0],timber) if board is None else board
        self.pickup = None

    def render(self,notes,seconds,pedal=None,controls=None,voice=Voice(),room=Room(),
               raw=False,study=None,sympathetic=0.,touch=None,batch=True,soft=None,audit=None,
               coupled=None,contacts=None,workers=1):
        start = perf_counter()
        frames = round(seconds*SR)
        ms = (frames+47)//48
        if pedal is None:
            pedal = np.zeros(ms)
        if len(pedal)<ms or not np.all((pedal>=0)&(pedal<=1)):
            raise ValueError('Sustain at 1 kHz must cover all notes')
        if soft is not None:
            soft = np.asarray(soft,dtype=float)
            if soft.ndim!=1 or len(soft)<ms or not np.all((soft>=0)&(soft<=1)):
                raise ValueError('Action shift at 1 kHz must cover all notes')
        if controls is not None:
            clock,depth = controls
            if depth.shape!=(len(clock),88) or not np.all(np.diff(clock)>0):
                raise ValueError('Key clock must increase with 88 depths per frame')
        buses = np.zeros((4,ms*48),np.float32)
        records = []
        direction = None
        if self.pickup is not None:
            if self.pickup.room!=room:
                raise ValueError('Recompute the direct/lid correction for the room mix')
            direction = np.zeros((ms*48,2),'f')
        other = network = None
        if coupled is not None:
            from exchange import Network
            network = Network(self,voice,coupled,pedal[:ms],controls,notes)
        elif sympathetic:
            from sympathy import Strings
            other = Strings(self.board,voice,pedal[:ms],controls,notes)
        if batch:
            from pressure import Pressure
            pressure = Pressure(ms*48,self.board,self.pickup)
        frame = hasattr(self.board,'front_ir')
        rocking = bool(voice.roll) and hasattr(self.board,'side_shape')
        if frame and (voice.bearing or (sympathetic and coupled is None)):
            raise ValueError("Use the second port without a second rim filter or single-port response")
        traction = hasattr(self.board,'pull_ir') and bool(voice.longitudinal or voice.shear_drive)
        def run(item):
            k,g = item
            measured = []
            def observe(*args):
                measured.append(args)
            lane = None if controls is None else (clock,depth[:,k-21])
            other_end = []
            def collect(_,wave):
                other_end.append(wave)
            def receive(_,nut):
                other_end.append(nut)
            wave,force,stat,trace,head = play(k,g,pedal[:ms],voice,lane,self.board.mobility,
                                             soft=soft,audit=observe if audit is not None else None,network=network,
                                             reaction=receive if frame else None,
                                             rocking=collect if rocking else None,
                                             traction=collect if traction else None)
            return k,g,lane,wave,force,stat,trace,head,other_end,measured
        groups = piano.groups(notes,False)
        for job in ordered(groups,run,workers):
            k,g,lane,wave,force,stat,trace,head,other_end,measured = job
            for item in measured:
                audit(*item)
            records.extend([(t,k,v,o,*s) for (t,v,o),s in zip(g,stat)])
            if study is not None:
                study(k,g,wave,force,stat,trace,head)
            if other is not None:
                other.add(k,wave)
            idx = np.argmin(abs(k-piano.ANCHORS))
            if batch:
                pressure.add(k,idx,wave)
                if frame:
                    pressure.add(k,idx,other_end[0],front=True)
                if rocking:
                    pressure.add(k,idx,other_end[1],side=True)
                if traction:
                    pressure.add(k,idx,other_end[-1],pull=True)
            else:
                buses[idx] += self.board.radiate(k,wave)
                if direction is not None:
                    direction += self.pickup.render(k,wave)
                if frame:
                    from scipy import signal
                    u = other_end[0].astype('f')
                    buses[idx] += signal.oaconvolve(u,self.board.front_ir[k-21])[:len(u)]
                    if direction is not None:
                        f = self.pickup.front_ir[k-21]
                        direction += signal.oaconvolve(u[None,:],f,axes=-1)[:,:len(u)].T
                if rocking:
                    u = other_end[1].astype('f')
                    buses[idx] += signal.oaconvolve(u,self.board.side_ir[k-21])[:len(u)]
                    if direction is not None:
                        f = self.pickup.side_ir[k-21]
                        direction += signal.oaconvolve(u[None,:],f,axes=-1)[:,:len(u)].T
                if traction:
                    from scipy import signal
                    u = other_end[-1].astype('f')
                    buses[idx] += signal.oaconvolve(u,self.board.pull_ir[k-21])[:len(u)]
                    if direction is not None:
                        f = self.pickup.pull_ir[k-21]
                        direction += signal.oaconvolve(u[None,:],f,axes=-1)[:,:len(u)].T
            if touch is not None:
                if hasattr(self.pickup,'head_ir'):
                    import crown_air
                    ir = self.pickup.head_ir[k-21]
                    if batch:
                        crown_air.add(direction,force,g,ir)
                    else:
                        direction += crown_air.render(force,ir)
                if touch.rail:
                    if touch.shank:
                        raise ValueError('Use only one transmission path for the shank')
                    if not voice.shank or not voice.pressed_density or not np.isfinite(touch.rail) or touch.rail<0.:
                        raise ValueError('Check hammer assembly and rail sensitivity')
                    import flange
                    import crown_air
                    rail = flange.response(voice.pressed_density,voice.wood_density,voice.shank)
                    ir = rail[k-21,None,:]*float(touch.rail)
                    if batch:
                        crown_air.add(buses[idx][:,None],force,g,ir)
                    else:
                        buses[idx] += crown_air.render(force,ir)[:,0]
                from structure import action
                buses[idx] += action(k,g,stat,head,lane,touch,contacts)
        if batch:
            pressure.finish(buses,direction)
        response = None
        if network is not None:
            response,projected = network.render()
            buses += response
            if direction is not None:
                direction += projected
            del network,projected
        if other is not None:
            response = other.render()
            del other
            buses += sympathetic*response
        y = self.hall.sit(buses[:,:frames],room)
        if direction is not None:
            y += direction[:frames]
        if not np.isfinite(y).all():
            raise ArithmeticError("Invalid output")
        return Recording(y,perf_counter()-start,sorted(records),buses if raw else None,
                         response if raw else None,direction if raw else None)
