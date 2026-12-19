"""Small action and receiver tests without rendering the whole piano."""
import unittest
import numpy as np
from physical_contacts import Action, Point, Contact, WireImpulse, solve, kp
from contact_example import press, study


class Interaction(unittest.TestCase):
    def test_fixed_reference_all_keys(self):
        tracks=[]
        for key in range(21,109):
            xy=(0,84 if key%12 in kp.BLACK else 25)
            tracks.append(Contact(key,tuple(Point.polar(t,xy,2.,27.,12.) for t in (.05,.16))))
        result=solve(.32,tracks)
        self.assertEqual(len(result.blows),88)
        for b in result.blows:
            p=tracks[b.key-21].points[0]
            fixed=kp.solve(b.key,kp.Press(2.,p.xy,27.,12.))
            self.assertAlmostEqual(b.speed,fixed.impact_m_s,places=5)
            self.assertAlmostEqual(b.at-.05,fixed.duration_s,places=6)

    def test_overlap_and_orientation(self):
        a=solve(.4,[press(60,.1,.2,2.)])
        b=solve(.4,[Contact(60,tuple(Point(t,(6,25),(0,0,-1),(1,2,3)) for t in (.1,.2)))]*2)
        np.testing.assert_array_equal(a.travel,b.travel)
        np.testing.assert_array_equal(a.controls['events'],b.controls['events'])
        self.assertGreater(b.feedback[60]['guide_y_nmm'].max(),0.)

    def test_release_before_reset(self):
        first=press(60,.1,.19,2.)
        for gap,count in [(.022,1),(.034,2)]:
            a=solve(.6,[first,press(60,.19+gap,.4,3.)])
            self.assertEqual(len(a.blows),count)
            self.assertGreater(a.travel[190:260,39].min(),.5)
            self.assertEqual(a.travel[-1,39],0.)
        self.assertIsNone(a.blows[0].rest)
        self.assertLess(a.blows[0].reset,a.blows[1].escape)

    def test_short_pulse_and_partial_return(self):
        a=solve(.8,[press(60,.10091,.10096,3.),press(62,.1,.35,.59)])
        self.assertEqual(a.controls['events'].shape,(0,32))
        self.assertGreater(a.travel[:,39].max(),0.)
        self.assertTrue(.45<a.travel[:,41].max()<.85)
        self.assertFalse(a.travel[-1].any())

    def test_motion_friction_and_convergence(self):
        contacts,pedals=study()
        a,b=[solve(5.6,contacts,**pedals,subdivisions=n) for n in (4,8)]
        self.assertEqual(a.catches[0]['keys'],[60])
        self.assertIsNone(a.blows[0].at)
        self.assertGreater(a.controls['x'][1100,39],.8)
        self.assertEqual(a.travel[1100,39],0.)
        self.assertGreater(a.lanes['soft'][2600]*a.lanes['damper'][2600],.6)
        np.testing.assert_allclose(a.controls['events'][:,14],b.controls['events'][:,14],atol=.0003)
        np.testing.assert_allclose(a.controls['events'][:,16],b.controls['events'][:,16],atol=.005)
        c=solve(.45,[Contact(60,(Point(.1,(0,15),(2,0,-2)),Point(.23,(0,38),(1,0,-2))))])
        self.assertTrue(c.feedback[60]['limited'].any())

    def test_validation(self):
        with self.assertRaises(ValueError):
            Contact(60,(Point(.1,(10,45),(0,0,0)),Point(.2,(0,140),(0,0,-1))))
        with self.assertRaises(ValueError):
            solve(.4,[],soft=[(0,0),(.1,1.1),(.3,0)])
        with self.assertRaises(ValueError):
            solve(.4,[],impulses=[WireImpulse(400,60,1,.4,.001)])
        with self.assertRaises(ValueError):
            Action(60).advance(.01,[])

    def test_feedback_and_pedal_subdivision(self):
        a=Action(60)
        c=Point.polar(0.,(0,25),2.).on(60)
        for i in range(224):
            a.advance((i+1)/4000,[c])
        state=a.state()
        self.assertEqual(state['phase'],'flight')
        self.assertTrue(0<state['flight_mm_m_s'][0]<1.95)
        self.assertGreater(state['rotation_deg'],1.)
        pedals=[(0.,0.),(.1,.9),(.23,0.)]
        b=solve(.3,[],damper=pedals)
        d=solve(.3,[],damper=[pedals[0],(.05,.45),*pedals[1:]])
        np.testing.assert_array_equal(b.controls['moves'],d.controls['moves'])
        np.testing.assert_allclose(b.controls['pedal'],d.controls['pedal'])

    def test_pad_share(self):
        from pearl_modes import weak_share
        f=440*2**((38-69)/12)
        shares=weak_share(38,np.arange(1,6)*f)
        self.assertGreater(shares[0],.95)
        self.assertLess(shares[2],.05)


if __name__=='__main__':
    unittest.main()
