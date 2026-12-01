import unittest
import numpy as np

from early_warning import recording, alerts, summarize, transform, WINDOW, HZ, choose
from case_control import gait_features, wilson

def mock_record(onset=None, n=512):
    a=np.zeros((n,11))
    a[:,0]=np.floor(np.arange(n)*1000/HZ)
    a[:,1:10]=np.random.default_rng(12).normal(0,100,(n,9))
    a[:,-1]=1
    if onset is not None:
        a[onset:onset+48,-1]=2
    return a

class EarlyWarning(unittest.TestCase):
    def test_future_never_enters_features(self):
        a=mock_record(250)
        b=a.copy()
        b[160:,1:10]+=400
        x, y=recording(a,"S01R01"),recording(b,"S01R01")
        i=x["cut"].tolist().index(160)
        np.testing.assert_equal(x["x"][i],y["x"][i])
        self.assertEqual(x["hit"][i],250)
        self.assertEqual(x["all"],1)
        self.assertEqual(transform(a[:WINDOW,1:10]).shape,(24,))
    def test_no_hits_if_no_onset(self):
        a=recording(mock_record(),"S01R01")
        self.assertTrue((a["hit"]==-1).all())
        q,lead=alerts([(a,np.ones(len(a["cut"])))],.5)
        self.assertEqual(q["warned_onsets"],0)
        self.assertLess(q["false_alerts"],len(a["cut"]))
        self.assertEqual(lead,[])
    def test_censoring_and_minimum_lead(self):
        a=mock_record(150)
        r=recording(a,"S01R01")
        self.assertEqual(r["hit"][r["cut"].tolist().index(128)],-1)
        a=mock_record()
        a[160:180,-1]=0
        r=recording(a,"S01R01")
        self.assertNotIn(128,r["cut"])
    def test_exact_refractory_and_threshold_budget(self):
        r={"all":1,"hit":np.array([200,200,-1,390]),"cut":np.array([128,144,256,272])}
        c,lead=alerts([(r,np.ones(4))],.5)
        self.assertEqual(c["warned_onsets"],1)
        self.assertEqual(c["false_alerts"],1)
        self.assertEqual(lead,[1.125])
        self.assertGreater(summarize(c,lead)["false_alerts_per_minute"],1)
        self.assertEqual(choose([(r,np.ones(4))]),1.01)
    def test_invalid_time_not_silently_used(self):
        a=mock_record()
        a[2,0]=a[1,0]
        with self.assertRaises(ValueError):
            recording(a,"S01R01")

class InsoleBenchmark(unittest.TestCase):
    def test_force_shape_and_normalization(self):
        n=3000; a=np.zeros((n,19)); a[:,0]=np.arange(n)/100
        a[:,17]=np.where(np.arange(n)%100<62,800,0)
        a[:,18]=np.where((np.arange(n)+50)%100<62,800,0)
        x=gait_features(a)
        self.assertEqual(x.shape,(16,))
        self.assertAlmostEqual(x[0],1)
        a[:,17:]*=1.6
        np.testing.assert_allclose(x,gait_features(a))
    def test_interval_and_invalid_signal(self):
        lo,hi=wilson(2,10)
        self.assertLess(lo,.2)
        self.assertGreater(hi,.2)
        with self.assertRaises(ValueError):
            gait_features(np.zeros((500,19)))

if __name__=="__main__":
    unittest.main()
