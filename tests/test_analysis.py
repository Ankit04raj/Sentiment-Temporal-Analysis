import unittest
import pandas as pd
from analysis import prepare, temporal, evaluate

class AnalysisTests(unittest.TestCase):
    def test_cleaning(self):
        d, q = prepare(pd.DataFrame({"Text":[" Hi ", "hi", "", "sad"], "Sentiment":["Joy","Joy","Neutral","Sad"], "Timestamp":["2023-01-01","2023-01-01","bad","bad"]}))
        self.assertEqual(q["duplicate_posts_removed"],1)
        self.assertEqual(q["blank_text"],1)
        self.assertEqual(q["invalid_timestamp"],1)
        self.assertEqual(temporal(d).positive.sum(),1)
    def test_actual_data(self):
        d, q = prepare(pd.read_csv("sentimentdataset.csv"))
        report, model = evaluate(d)
        self.assertGreater(report["test"],0)
        self.assertEqual(sum(map(sum,report["models"]["tfidf_logistic"]["confusion_matrix"])),report["test"])
        self.assertIn(model.predict(["I love this"])[0], ["positive","negative","neutral"])

if __name__ == "__main__":
    unittest.main()
