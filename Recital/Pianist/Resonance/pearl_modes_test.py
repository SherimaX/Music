"""Can a held note cross its calibration boundary without a new attack?"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pearl_modes as modes
from rapid_modes import direct


class OneMode:
    def __init__(self):
        self.slot=np.zeros((1764,4),dtype=np.int32)
        self.slot[:,1]=12000
        self.mode=np.array([[264.0,.45,.81,.87,.4,.5]])
        self.impulse=np.array([0.,.25,.75])
    def parameters(self,i):
        return self.mode,self.impulse,0
    def generate(self,i):
        return np.zeros((1,2),'f')
    def at_pitch(self,i,x):
        return x


def note(k,mode,fall=720,next_time=5.):
    physical=np.zeros((1,576))
    quiet=np.zeros_like(physical)
    physical[0,480]=quiet[0,0]=1.
    q=np.zeros((1,17))
    q[0,:6]=[k,9,0,48*fall,round(48000*next_time),70.]
    q[0,10]=1.
    q[0,14:16]=[-22.,.021]
    contact=(np.arange(1000)>=fall).astype(float)
    y,a,i=modes.radiate(OneMode(),q,[],physical,quiet,{k:contact},48000,
                  repetition=.68,continue_held=mode)
    assert not a.any()
    return y


class TestHeld(unittest.TestCase):
    def test_free_response_matches_recurrence(self):
        m=OneMode()
        y=note(60,True)
        # Include the old limit in this check. No repeated attack or loop.
        expected=direct(m.mode,26500,m.impulse,0)
        expected[:36]*=np.sin(np.linspace(0,np.pi/2,36))[:,None]**2
        np.testing.assert_allclose(y[:26500],expected,atol=3e-7,rtol=0)
        np.testing.assert_array_equal(note(60,False)[12000:],0.)
    def test_late_confidence(self):
        full=note(60,True)
        late=note(60,'bounded')
        fixed=note(60,False)
        np.testing.assert_array_equal(late[:9600],fixed[:9600])
        np.testing.assert_allclose(late[:9840],full[:9840],atol=2e-7,rtol=0)
        energy=lambda a:float(np.sqrt(np.mean(a*a)))
        self.assertGreater(energy(late[12000:12600]),.1)
        self.assertLess(energy(late[24000:]),energy(full[24000:])*.0001)
    def test_control_still_closes_the_note(self):
        for mode in [False,True,'bounded']:
            y=note(60,mode,fall=29)
            self.assertLess(abs(y[10320:]).max(),.002)
        self.assertLess(abs(note(60,True,next_time=.077)[38000:]).max(),.02)
        np.testing.assert_array_equal(note(96,False),note(96,'bounded'))


if __name__=='__main__':
    unittest.main()
