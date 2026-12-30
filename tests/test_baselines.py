import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from baseline_evaluation import predict, evaluate, split_dates

class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.cols = pd.MultiIndex.from_tuples([(1,"A"),(2,"B")],names=["store_nbr","family"])
        self.w = pd.DataFrame(np.arange(160,dtype=float).reshape(80,2),
                              index=pd.date_range("2020-01-01",periods=80),columns=self.cols)

    def test_fixed_origin(self):
        dates=pd.date_range("2020-03-21",periods=16)
        p=predict(self.w,dates)
        np.testing.assert_array_equal(p["naive"].iloc[0],self.w.iloc[-1])
        np.testing.assert_array_equal(p["seasonal_naive_7"].iloc[0],self.w.iloc[-7])
        np.testing.assert_array_equal(p["seasonal_naive_7"].iloc[7],p["seasonal_naive_7"].iloc[0])

    def test_future_rejected(self):
        with self.assertRaises(ValueError):
            predict(self.w,pd.date_range(self.w.index[-1],periods=3))

    def test_missing_weekday_uses_older_observation(self):
        w=self.w.copy()
        w.iloc[-1,0]=np.nan
        dates=pd.DatetimeIndex([w.index[-1]+pd.Timedelta(days=7)])
        p=predict(w,dates)
        self.assertEqual(p["naive"].iloc[0,0],w.iloc[-2,0])
        self.assertEqual(p["seasonal_naive_7"].iloc[0,0],w.iloc[-8,0])

    def test_holdout_targets_do_not_change_predictions(self):
        dates=split_dates(self.w)["test"]
        history=self.w.loc[self.w.index<dates[0]]
        changed=self.w.copy()
        changed.loc[dates,:]=99999
        a=predict(history,dates)
        b=predict(changed.loc[changed.index<dates[0]],dates)
        for name in a:
            pd.testing.assert_frame_equal(a[name],b[name])

    def test_metrics_match_direct_errors(self):
        detail,summary,daily=evaluate(self.w)
        for row in summary.itertuples():
            dates=split_dates(self.w)[row.split]
            pred=predict(self.w.loc[self.w.index<dates[0]],dates)[row.model]
            err=(pred-self.w.loc[dates]).to_numpy()
            self.assertAlmostEqual(row.mae,np.abs(err).mean())
            self.assertAlmostEqual(row.rmse,np.sqrt((err**2).mean()))
            self.assertEqual(row.n,err.size)

if __name__=="__main__":
    unittest.main()
