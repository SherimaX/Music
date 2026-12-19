"""Silent checks for directional force, pressure centres and the three-pedal clock."""
from __future__ import annotations

import copy
import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

if __package__:
    from . import key_press_lab as lab, score_take, key_press as kp
else:
    import key_press_lab as lab
    import score_take
    import key_press as kp


def hit(force=2., x=0., y=25., direction=0., angle=0., key=60, **kwargs):
    return kp.solve(key, kp.Press(force, (x, y), direction, angle), **kwargs)


def note(**fields):
    row = dict(key=60, bar=1, beat=0, hand=0, end=1.65, contact_on=.5,
               press=dict(force_n=2., position_mm=[0., 25.], direction_deg=0., angle_deg=20.))
    return {**row, **fields}


def score(*notes, **fields):
    return dict(title='Silent action', intention='Check contact and escapement', seconds=4.,
                notes=list(notes), **fields)


class KeyTest(unittest.TestCase):
    def test_yaw_and_pitch(self):
        top = hit()
        self.assertAlmostEqual(top.start.torque_nmm, 2*(286.-25.))
        self.assertEqual(hit(direction=180.), top)
        self.assertAlmostEqual(hit(angle=20., direction=360.).impact_m_s,
                               hit(angle=20.).impact_m_s)
        self.assertLess(hit(y=105.).impact_m_s, top.impact_m_s)
        self.assertGreater(hit(y=105.).duration_s, top.duration_s)
        forward, back = hit(angle=20.), hit(angle=20., direction=180.)
        self.assertGreater(back.start.torque_nmm, forward.start.torque_nmm)
        self.assertLess(back.duration_s, forward.duration_s)

    def test_mirror_on_guide(self):
        left, right = hit(x=-8., angle=19., direction=-90.), hit(x=8., angle=19., direction=90.)
        self.assertAlmostEqual(left.start.guide_y_nmm, -right.start.guide_y_nmm)
        self.assertAlmostEqual(left.start.guide_z_nmm, -right.start.guide_z_nmm)
        self.assertAlmostEqual(left.impact_m_s, right.impact_m_s)
        self.assertEqual(hit(x=8.).duration_s, hit(x=0.).duration_s)

    def test_cap_and_frictions(self):
        for key in range(21, 109):
            for lo, hi, front, back in kp.surface(key):
                s = hit(2., (lo+hi)/2, (front+back)/2, 131., 24., key)
                self.assertEqual(s.status, 'strike')
                self.assertFalse(s.limited)
                self.assertAlmostEqual(s.depth_mm[-1], 8.35)
                self.assertTrue(np.all(np.diff(s.path_s) > 0))
                self.assertTrue(np.all(np.diff(s.depth_mm) > 0))
        self.assertEqual(hit(y=80., key=61).status, 'strike')
        with self.assertRaises(ValueError):
            hit(2., 8., 49.3, key=60)
        self.assertEqual(hit(2., 8., 49.299, key=60).status, 'strike')
        self.assertEqual(hit(2., 9., 95., key=108).status, 'strike')
        s = hit(direction=15., angle=58.)
        self.assertTrue(s.limited)
        for r in (s.start, s.last):
            self.assertAlmostEqual(math.hypot(r.tangent_n, r.lateral_n), kp.MU*r.normal_n)

    def test_no_strike(self):
        for s, why in [(hit(0.), 'at_rest'), (hit(.583), 'stalled'),
                       (hit(2., y=105., angle=60.), 'short_flight'),
                       (hit(2., angle=90.), 'at_rest')]:
            self.assertEqual(s.status, why)
            self.assertIsNone(s.duration_s)
            self.assertIsNone(s.velocity)
            self.assertEqual(s.impact_m_s, 0.)

    def test_invalid_input(self):
        for changes in [dict(key=20), dict(key=109), dict(key=61), dict(x=12.),
                        dict(key=61, x=3., y=80.), dict(angle=91.), dict(angle=-.1),
                        dict(force=-1.), dict(force=True), dict(x=None),
                        dict(x=-math.inf), dict(y=150.), dict(direction=math.nan)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                hit(**changes)

    def test_same_speed_after_moving(self):
        p = kp.Press(2., (0., 105.), 0., 0.)
        target = hit().impact_m_s
        matched, s = kp.match_speed(60, p, target)
        self.assertEqual(p.force_n, 2.)
        self.assertAlmostEqual(matched.force_n, 2.88111, places=5)
        self.assertAlmostEqual(s.impact_m_s, target, places=7)
        self.assertNotEqual(s.duration_s, hit().duration_s)
        with self.assertRaisesRegex(ValueError, 'unreachable'):
            kp.match_speed(60, p, target, maximum_n=2.)
        with self.assertRaisesRegex(ValueError, 'unreachable'):
            kp.match_speed(60, kp.Press(3., (1., 88.), 0., 90.), target)
        with self.assertRaises(ValueError):
            kp.match_speed(60, p, 0.)

    def test_steady_force_work(self):
        # No shear saturation. Work equals the applied world force dotted
        # with the displacement of the rotating pressure centre.
        for key in (21, 25, 60, 66, 102, 108):
            p = kp.Press(2.4, (1., 100.), -37., 17.)
            c = kp.Contact.make(key, p)
            s = kp.solve(key, p)
            th = math.radians(s.angle_deg)
            ct, st = math.cos(th), math.sin(th)
            delta = [0., c.arm*(1-ct)-c.height*st, -c.arm*st-c.height*(1-ct)]
            self.assertAlmostEqual(s.work_j, np.dot(c.force, delta)*.001, places=9)
            self.assertAlmostEqual(s.launch_m_s**2-s.impact_m_s**2,
                                   2*kp.GRAVITY*kp.FLIGHT)

    def test_independent_time_solver(self):
        # Integrate a world-space torque over time. This version does not use
        # Contact.load(), the displacement solver or its flight timing.
        for key, f, y, pitch, yaw in [(24, 2.1, 112., 23., -71.), (61, 1.25, 90., 17., 180.),
                                      (60, 2., 25., 0., 0.), (102, 5., 123., 26., 0.)]:
            p = kp.Press(f, (0., y), yaw, pitch)
            s = kp.solve(key, p)
            b = int(key%12 in kp.BLACK)
            arm = kp.bed.PIVOTS[b]-y
            height = b*kp.bed.H-kp.bed.PZ
            r = kp.bed.PITCH[b]/.00915
            m, bias, drag = kp.action(key)
            fx, fy, fz = p.force()
            def ode(t, state):
                pos, u = state
                theta = r*pos
                co, si = np.cos(theta), np.sin(theta)
                ry, rz = -arm*co-height*si, -arm*si+height*co
                drive = (ry*fz-rz*fy)*.001*r
                return u, (drive-bias-.109*pos/.00835-drag*u)/m
            def stop(t, state):
                return state[0]-.00835
            stop.terminal = True
            ivp = solve_ivp(ode, (0., 1.), [0., 0.], events=stop, atol=1e-12, rtol=1e-11)
            self.assertEqual(ivp.status, 1)
            self.assertAlmostEqual(s.path_s[-1], ivp.t[-1], delta=.000005)
            self.assertAlmostEqual(s.launch_m_s, ivp.y[1, -1]*4.93, delta=.00001)


class ScoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.piano = score_take.mechanics()
        cls.m = cls.piano.C.M

    def test_both_clocks_mixed_sort_and_release(self):
        first = note()
        last = note(contact_on=2., end=2.4)
        other = note(key=62)
        del other['contact_on']
        other['on'] = .505
        old = dict(bar=1, beat=1, hand=1, key=48, on=.75, end=1.3, velocity=58.)
        doc = score(last, first, old, other, sostenuto=[[.91, 2.65, [48, 60, 62]]])
        snapshot = copy.deepcopy(doc)
        x = score_take.plan(doc, self.piano)
        tr = score_take.tracks(self.piano, x)
        self.assertEqual(doc, snapshot)
        self.assertEqual(sorted(x.presses), [0, 1, 3])
        self.assertEqual([n.key for n in x.r], [62, 60, 48, 60])
        m, e = self.m, tr['events']
        self.assertAlmostEqual(e[0,m.AT], .505)
        self.assertAlmostEqual(e[1,m.ON], .5)
        self.assertAlmostEqual(e[1,m.NEXT], e[3,m.AT])
        self.assertAlmostEqual(e[1,m.SPEED], x.presses[1].impact_m_s)
        self.assertAlmostEqual(e[1,m.ESC], .5+x.presses[1].path_s[-1])
        self.assertAlmostEqual(e[1,m.WORK], x.presses[1].work_j)
        self.assertAlmostEqual(e[1,m.PEAK], x.presses[1].peak_n)
        self.assertTrue(np.array_equal(e[:,m.CMD], np.arange(4)))
        st = x.presses[1]
        self.assertAlmostEqual(tr['x'][532, 60-21], np.interp(.032,st.path_s,st.depth_mm)*.1, places=6)
        self.assertGreater(tr['x'][1800, 60-21], .45)
        self.assertTrue(np.all(tr['x'][-1] == 0.))
        orig = score_take.plan(score(old),self.piano)
        for i in [m.SPEED, m.WORK, m.AT, m.ENTRY, m.VEL, m.LAYER]:
            self.assertEqual(e[2,i], orig.e[0,i])

    def test_conflicting_controls_and_silence(self):
        p = note()['press']
        for bad in [note(touch=.72), note(velocity=66.), note(on=.8), note(contact_on=-.1),
                    note(press={**p,'force_n':.1}), note(press={**p,'force_n':1000.}),
                    note(press={**p,'angle':.5}), note(press={}), note(press=None)]:
            with self.subTest(note=bad), self.assertRaises(ValueError):
                score_take.plan(score(bad), self.piano)
        with self.assertRaisesRegex(ValueError, 'returned to rest'):
            score_take.plan(score(note(), note(contact_on=1.66, end=2.7)), self.piano)

    def test_excerpt_keeps_voice_order_within_one_beat(self):
        top = note(key=67, contact_on=.62)
        bass = note(key=36, hand=1, contact_on=.39)
        answer = note(beat=2, key=79, contact_on=1.85, end=2.52)
        doc = score(answer, top, bass)
        data = lab.example(doc)
        first, second = data['chords']
        self.assertEqual([first['beat'], second['beat']], [0, 2])
        low, high = first['rows']
        self.assertEqual([low['key'], high['key']], [36, 67])
        self.assertAlmostEqual(low['at'], 0.)
        self.assertAlmostEqual(high['at'] - high['t'] + low['t'], 230.)
        self.assertAlmostEqual(second['rows'][0]['at'], 0.)
        self.assertEqual(high['press'], top['press'])
        with self.assertRaisesRegex(ValueError, 'one pressure'):
            lab.example(score(bass, note(key=36, contact_on=2., end=2.52)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
