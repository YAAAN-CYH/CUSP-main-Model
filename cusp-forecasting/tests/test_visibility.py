import unittest
import numpy as np
import pandas as pd

from run_cusp_fusion import Samples, apply_cgm_missingness, resolve_offsets, timeline_visible
from TEFNmodel.personal_calibration import personal_bias, select_calibration


def fixture(n=100, steps=24):
    meta = pd.DataFrame(dict(subject_id=['p']*n, forecast_time=pd.date_range('2020-02-02', periods=n, freq='5min'),
                             minutes_since_meal=np.arange(n)*5))
    x = np.zeros((n, steps, 3), np.float32)
    x[:, :, 0] = np.arange(n)[:, None]+np.arange(steps)+80
    return Samples(meta, x, np.full((n,12,1), 110., dtype=np.float32), x[:, -1, 0])


class TestVisibility(unittest.TestCase):
    def test_full_gap_never_restores_anchor(self):
        orig = fixture()
        data = apply_cgm_missingness(orig, 0, 120, 42)
        self.assertTrue(np.isnan(data.windows[:,:,0]).all())
        self.assertTrue(np.isnan(data.anchors).all())
        self.assertTrue(np.isfinite(orig.windows).all())
        np.testing.assert_array_equal(data.targets, orig.targets)
        data.targets[10:] = 900
        resolved = resolve_offsets(data, np.arange(10))
        np.testing.assert_array_equal(resolved.anchors, np.full(100,110))
        self.assertTrue(np.isnan(resolved.windows[:,:,0]).all())

    def test_block_boundary(self):
        data = apply_cgm_missingness(fixture(), 0, 30, 42)
        self.assertTrue((data.metadata.last_visible_age_min == 30).all())
        self.assertTrue((data.metadata.visible_readings == 18).all())
        self.assertTrue(np.isnan(data.windows[:, -6:, 0]).all())

    def test_timeline(self):
        data = apply_cgm_missingness(fixture(), .5, 0, 42)
        glucose = data.windows[:,:,0]
        np.testing.assert_array_equal(glucose[:-1,1:], glucose[1:,:-1])
        self.assertTrue(0.3 < np.isfinite(glucose).mean() < .7)
        times = data.metadata.forecast_time.to_numpy()
        for j in range(24):
            expected = timeline_visible(data.metadata.subject_id, times - np.timedelta64(j*5,'m'), .5, 42)
            np.testing.assert_array_equal(expected, np.isfinite(glucose[:,-1-j]))
        self.assertFalse(np.array_equal(timeline_visible(['p']*100,times,.5,42),
                                        timeline_visible(['q']*100,times,.5,42)))

    def test_hidden_labels_invariant(self):
        meta = apply_cgm_missingness(fixture(), .35, 30, 2026).metadata
        t = meta.forecast_time.to_numpy()
        target = t + np.timedelta64(60,'m')
        visible = timeline_visible(meta.subject_id, target,.35,2026)
        y = np.arange(len(t),dtype=float)
        point = np.zeros_like(y)
        for meal in (True, False):
            bias, support = personal_bias(meta,y,point,60,24,meal)
            self.assertTrue(support[-1])
            for i in [40,60,99]:
                altered = y.copy()
                altered[~visible | (target > t[i]-np.timedelta64(30,'m'))] += 10000
                replay, _ = personal_bias(meta,altered,point,60,24,meal)
                self.assertAlmostEqual(replay[i], bias[i])

    def test_no_feedback(self):
        y = np.ones(100)
        for mode, rate in [('dense',1.),('no_glucose',0.),('g1_a15',0.)]:
            data = apply_cgm_missingness(fixture(),rate,0,88)
            meta = data.metadata.assign(cgm_mode=mode)
            b, ok = personal_bias(meta,y,0*y,60,24)
            self.assertFalse(ok.any())
            self.assertFalse(b.any())
            self.assertEqual(select_calibration(meta,y,0*y,60)['strength'],0)

    def test_delayed_label_boundary(self):
        meta = apply_cgm_missingness(fixture(), 0, 30, 0).metadata
        b, ok = personal_bias(meta,np.ones(100),np.zeros(100),60,2)
        self.assertFalse(ok[19])
        self.assertTrue(ok[20])
        self.assertEqual(b[20],1)

    def test_four_hour_stats(self):
        from run_cgmacros_multimodal import build_frames
        data = apply_cgm_missingness(fixture(10,48), 0,120,1)
        frame = build_frames(data,['glucose'],pd.DataFrame({'age':[40]},index=['p']))[2]
        self.assertAlmostEqual(frame.glucose_4h_mean.iloc[0],91.5)
        self.assertEqual(frame.glucose_4h_coverage.iloc[0],.5)
        self.assertFalse(any('libre' in k for k in frame))
        data = apply_cgm_missingness(fixture(10,48), 1,0,1)
        frame = build_frames(data,['glucose'],pd.DataFrame({'age':[40]},index=['p']))[2]
        self.assertTrue(frame.glucose_4h_mean.isna().all())
        self.assertTrue(frame.glucose_4h_coverage.eq(0).all())


if __name__ == '__main__':
    unittest.main()
