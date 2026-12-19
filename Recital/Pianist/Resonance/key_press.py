"""One point of application on a piano key, solved from the finger to the string.

World axes are +x right, +y into the piano, +z up. The force is fixed in
world coordinates and the pressure centre is fixed on the moving key.
The scalar action follows BalladeOp23.op23_piano. No instrument is opened.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
import sys

# Keep the hand's geometric keybed separate from Resonance/keybed.py (acoustics).
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from Recital.Work.PlayerMotion.pianist_hand import keybed as bed

BLACK = (1, 3, 6, 8, 10)
DIP = float(bed.DIPS[0])      # common action coordinate, mm
LET_OFF = 8.35
RATIO = 4.93
FLIGHT = .00195               # m
GRAVITY = 9.81
MU = .54                      # same limiting ratio as motor_keys.touch
STEPS = 128
# Use the flat of the milled sharp in action/keyprofile.py. Avoid the rounded
# nose, shoulder and back where the normal would also depend on x and y.
TAPER = (bed.BW - bed.TW) / (2 * bed.H)
HALF_TOP = bed.BW/2 - TAPER*(bed.H-2.58) - 2.58*math.hypot(1, TAPER)
FLAT_FROM = bed.Y + .339*(bed.H-1.23) + 1.23*math.hypot(1, .339) + 4.5
FLAT_TO = 144.
TAIL = bed.Y - .7


def scalar(x, label):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(f'{label} must be a finite number')
    return float(x)


def surface(key):
    """List of playable rectangles [x0,x1,y0,y1] in key-centred x, common y."""
    if type(key) is not int or not 21 <= key <= 108:
        raise ValueError('Use a piano key from 21 to 108')
    if key % 12 in BLACK:
        return [[-HALF_TOP, HALF_TOP, FLAT_FROM, FLAT_TO]]
    edge = bed.W/2 - bed.WHITE_EDGE
    a, b = -edge, edge
    if key > 21 and (key-1) % 12 in BLACK:
        a = float(bed.KEYX[key-1]-bed.KEYX[key] + bed.BW/2 + bed.CLEAR)
    if key < 108 and (key+1) % 12 in BLACK:
        b = float(bed.KEYX[key+1]-bed.KEYX[key] - bed.BW/2 - bed.CLEAR)
    return [[-edge, edge, 0., TAIL], [a, b, TAIL, float(bed.END)]]


@dataclass(frozen=True)
class Press:
    force_n: float
    position_mm: tuple[float, float]
    direction_deg: float
    angle_deg: float

    def __post_init__(self):
        for name in ('force_n', 'direction_deg', 'angle_deg'):
            object.__setattr__(self, name, scalar(getattr(self, name), name))
        if self.force_n < 0. or not 0 <= self.angle_deg <= 90.:
            raise ValueError('Use a nonnegative force and 0–90° from vertical down')
        if not isinstance(self.position_mm, (tuple, list)) or len(self.position_mm) != 2:
            raise ValueError('position_mm must be [x,y]')
        object.__setattr__(self, 'position_mm', tuple(scalar(v, 'position_mm') for v in self.position_mm))

    def force(self):
        a, d = map(math.radians, (self.angle_deg, self.direction_deg % 360.))
        side = self.force_n*math.sin(a)
        return side*math.sin(d), side*math.cos(d), -self.force_n*math.cos(a)


@dataclass(frozen=True)
class Load:
    normal_n: float
    lateral_n: float
    tangent_n: float
    torque_nmm: float
    guide_y_nmm: float
    guide_z_nmm: float
    equivalent_n: float
    limited: bool


@dataclass(frozen=True)
class Contact:
    x: float
    arm: float
    height: float
    rad_mm: float
    force: tuple[float, float, float]

    @classmethod
    def make(cls, key: int, press: Press):
        x, y = press.position_mm
        caps = surface(key)
        lo, hi, front, back = caps[int(len(caps) == 2 and y >= TAIL)]
        if not (lo <= x <= hi and front <= y <= back):
            raise ValueError(f'Key {key}: centre {x:g},{y:g} outside flat key surface {caps}')
        i = int(key % 12 in BLACK)
        return cls(x, float(bed.PIVOTS[i])-y, i*bed.H-bed.PZ,
                   float(bed.PITCH[i])/DIP, press.force())

    def load(self, mm):
        """Rotate force into the key. The balance pin only permits x rotation."""
        a = self.rad_mm*mm
        s, c = math.sin(a), math.cos(a)
        fx, fy, fz = self.force
        n = max(0., fy*s - fz*c)
        t = fy*c + fz*s
        shear = math.hypot(fx, t)
        limited = shear > MU*n
        if limited:
            scale = MU*n/shear
            fx, t = fx*scale, t*scale
        # r = (x,-arm,height), force = (fx,t,-n) in the lever frame.
        mx = self.arm*n - self.height*t
        my = self.height*fx + self.x*n
        mz = self.x*t + self.arm*fx
        return Load(n, fx, t, mx, my, mz, mx*self.rad_mm, limited)


@dataclass(frozen=True)
class Stroke:
    status: str
    start: Load
    last: Load
    limited: bool
    angle_deg: float
    path_s: tuple[float, ...]
    depth_mm: tuple[float, ...]
    work_j: float
    peak_n: float
    launch_m_s: float
    impact_m_s: float
    flight_s: float
    velocity: float | None

    @property
    def duration_s(self):
        if self.status == 'strike':
            return self.path_s[-1]+self.flight_s
        return None

    def summary(self):
        return dict(status=self.status, limited=self.limited,
                    torque_nmm=self.start.torque_nmm,
                    guide_yz_nmm=[self.start.guide_y_nmm, self.start.guide_z_nmm],
                    pressure_n=self.start.normal_n, drive_n=self.start.equivalent_n,
                    peak_drive_n=self.peak_n, work_mj=1000*self.work_j,
                    key_angle_deg=self.angle_deg, depth_mm=self.depth_mm[-1],
                    key_ms=1000*self.path_s[-1], launch_m_s=self.launch_m_s,
                    impact_m_s=self.impact_m_s, velocity=self.velocity,
                    delay_ms=None if self.duration_s is None else 1000*self.duration_s)


def action(key):
    p = max(0., min(1., (86.-key)/65.))
    return .199+.096*p, .463+.075*p, .065+.04*p


def solve(key: int, press: Press, *, steps=STEPS) -> Stroke:
    """Integrate work in key travel, then the hammer in free flight.

    At rest there is no initial kinetic energy. Unreachable strikes stay
    silent. A contact exceeding the friction cone is a capped estimate,
    not a simulated fingertip slide.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError('Use a positive integer step count')
    contact = Contact.make(key, press)
    mass, bias, drag = action(key)
    start = contact.load(0.)
    peak, limited = start.equivalent_n, start.limited
    times, depths = [0.], [0.]
    work, v = 0., 0.

    def finish(status, launch=0., speed=0., flight=0., velocity=None):
        end = contact.load(depths[-1])
        return Stroke(status, start, end, limited or end.limited,
                      math.degrees(depths[-1]*contact.rad_mm), tuple(times), tuple(depths),
                      work, max(peak, end.equivalent_n), launch, speed, flight, velocity)

    if start.equivalent_n <= bias:
        return finish('at_rest')
    for j in range(1, steps+1):
        # More steps near rest, where speed behaves like sqrt(distance).
        target = LET_OFF*(j/steps)**2
        q = depths[-1]

        def advance(end):
            ds = (end-q)*.001
            mid = (q+end)*.5
            load = contact.load(mid)
            net = load.equivalent_n - bias - .109*mid/LET_OFF
            # m*(v1²-v0²)/2 = ds*(net - drag*(v0+v1)/2)
            half = .5*ds*drag/mass
            return math.sqrt(max(0., (v-half)**2+2*ds*net/mass))-half, load

        nxt, load = advance(target)
        stalled = nxt <= 0.
        if stalled:
            if v == 0.:
                return finish('stalled')
            lo, hi = q, target
            for _ in range(38):
                mid = .5*(lo+hi)
                if advance(mid)[0] <= 0.:
                    hi = mid
                else:
                    lo = mid
            target = hi
            _, load = advance(target)
            nxt = 0.
        ds = (target-q)*.001
        times.append(times[-1] + 2*ds/(nxt+v))
        depths.append(target)
        work += ds*load.equivalent_n
        peak = max(peak, load.equivalent_n)
        limited |= load.limited
        v = nxt
        if stalled:
            return finish('stalled')
    launch = v*RATIO
    free = launch**2 - 2*GRAVITY*FLIGHT
    if free <= 0.:
        return finish('short_flight', launch)
    speed = math.sqrt(free)
    flight = 2*FLIGHT/(launch+speed)
    return finish('strike', launch, speed, flight, 51.8+29.85*math.log2(speed))


def prepare(row):
    """Adapt a forward stroke to a timed note. Keep the source dict intact."""
    if {'velocity', 'touch'} & row.keys():
        raise ValueError('A press sets both entry and hammer speed. Omit velocity and touch.')
    if ('on' in row) == ('contact_on' in row):
        raise ValueError('Use either on (string) or contact_on (finger)')
    params = dict(row)
    key = params['key']
    stroke = solve(key, Press(**params.pop('press')))
    if stroke.duration_s is None:
        raise ValueError(f'Key {key}: no strike ({stroke.status})')
    if not 0 < stroke.velocity <= 127:
        raise ValueError(f'Key {key}: pressure outside the piano velocity range ({stroke.velocity:.2f})')
    if 'contact_on' in params:
        contact = scalar(params.pop('contact_on'), 'contact_on')
        if contact < 0.:
            raise ValueError('Negative finger contact time')
        params['on'] = contact+stroke.duration_s
    else:
        params['on'] = scalar(params['on'], 'on')
    params.update(velocity=stroke.velocity, touch=0.)
    return params, stroke

def match_speed(key, press, target_m_s, *, maximum_n=18.):
    """Find the constant load at this contact for a previously chosen hammer speed.

    Bisection stays on the monotone, positive-drive branch. This is an
    isolated preparation aid. A score's forward force is never re-fitted.
    """
    from dataclasses import replace
    target = scalar(target_m_s, 'target_m_s')
    lo, hi = 0., scalar(maximum_n, 'maximum_n')
    if hi <= 0. or target <= 0.:
        raise ValueError('Use a positive impact speed and a positive force ceiling')
    upper = replace(press, force_n=hi)
    if solve(key, upper).impact_m_s < target:
        raise ValueError('Requested impact speed is unreachable here within the force ceiling')
    for _ in range(33):
        trial = (lo+hi)*.5
        if solve(key, replace(press, force_n=trial)).impact_m_s < target:
            lo = trial
        else:
            hi = trial
    matched = replace(press, force_n=hi)
    result = solve(key, matched)
    if not math.isclose(result.impact_m_s, target, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError('Requested impact speed is below the resolution of this action')
    return matched, result
