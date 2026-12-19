"""Silent receiver fast path. Compare all output and continuation bytes."""
import unittest
import numpy as np
from scipy import signal
try:
    from .ringout import filter_pair
except ImportError:
    from ringout import filter_pair


class TestTail(unittest.TestCase):
    def test_filter(self):
        rng=np.random.default_rng(913)
        for hz in [126,418,1013,3411,6420]:
            sos=signal.butter(4,hz,fs=48000,output='sos').astype('f')
            z=rng.normal(0.,.022,(len(sos),2,2)).astype('f')
            for n,cut in [(3072,0),(26331,512),(32768,0),(22457,22457),(24511,0)]:
                x=np.zeros((2,n),'f').T
                x[:cut]=rng.normal(0.,.15,(cut,2))
                expected,z1=signal.sosfilt(sos,x,axis=0,zi=z)
                observed,state=filter_pair(sos,x,axis=0,zi=z)
                self.assertEqual(observed.tobytes(),expected.tobytes())
                self.assertEqual(z1.tobytes(),state.tobytes())
                z=state

    def test_signed_zero(self):
        sos=signal.butter(4,171,fs=48000,output='sos').astype('f')
        z=np.zeros((len(sos),2,2),'f')
        x=np.zeros((6328,2),'f')
        x[800::2]*=-1.
        for a,b in zip(filter_pair(sos,x,zi=z),signal.sosfilt(sos,x,axis=0,zi=z)):
            self.assertEqual(a.tobytes(),b.tobytes())


if __name__=='__main__':
    unittest.main()
