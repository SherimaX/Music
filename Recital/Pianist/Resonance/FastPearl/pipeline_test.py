"""Fast receiver regressions without a concert render. Set NUMBA_CACHE_DIR first."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from pearl_modes import projections
from pipelined_mics import mix, snapshot


class Pipeline(unittest.TestCase):
    def test_capture_rounds_after_scaling(self):
        rng = np.random.default_rng(802)
        src = rng.normal(size=(4, 500))
        out = np.empty((4,452),'f')
        for width in (452, 139):
            old = src.copy()
            ref = src[:,48:48+width].copy()
            ref[2] *= .3739
            ref[3] *= .8102
            snapshot(src,out,width,.3739,.8102)
            np.testing.assert_array_equal(out[:,:width],ref.astype('f'))
            old[:,48:48+width] = 0.
            np.testing.assert_array_equal(src,old)
            src[:] = rng.normal(size=src.shape)

    def test_mixed_course_order(self):
        rng = np.random.default_rng(601)
        n = 257
        for single in (True,False):
            wide = np.zeros((n,2),'f')
            far = np.zeros(n,'f')
            field = np.zeros((2,n,2),'f')
            expected = [wide.copy(),far.copy(),field.copy()]
            for _ in range(17):
                p = rng.normal(size=(3,n+9)).astype('f')[:,:n]
                f = rng.normal(size=(2,n)).astype('f').T
                g,a,b = map(float,rng.normal(size=3))
                expected[0][:] += g*p[1:3].T
                expected[1][:] += g*p[0]
                expected[2][0] += a*f
                if not single:
                    expected[2][1] += b*f
                mix(wide,far,field[0],field[0 if single else 1],p,f,
                    np.float32(g),np.float32(a),np.float32(0. if single else b))
            for observed,reference in zip((wide,far,field),expected):
                self.assertEqual(observed.tobytes(),reference.tobytes())

    def test_order_and_errors(self):
        for workers in (1,3,6):
            for n in (0,1,5,13):
                self.assertEqual(list(projections(int,n,workers)),list(range(n)))
            with self.assertRaises(ZeroDivisionError):
                list(projections(lambda i:1/(i-2),7,workers))


if __name__=='__main__':
    unittest.main()
