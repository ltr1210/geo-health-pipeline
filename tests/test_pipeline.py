import unittest
from geo_pipeline.types import Document
from geo_pipeline.backends import MockRewriter, MockReranker, MockAnswerGenerator
from geo_pipeline.track1 import generate_preferences
from geo_pipeline.track2 import replace_documents, run_search
from geo_pipeline.experiments import compare_conditions

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.docs = [Document(f"d{i}", "Balanced meal information",
                     f"General discussion of healthy meals, variety and nutrition. Entry {i}.")
                     for i in range(15)]
        self.query = "What does the sample collection say about balanced meals?"

    def test_track1_pair_counts(self):
        pairs, optimized = generate_preferences(self.docs[:2],
            {d.doc_id: self.query for d in self.docs[:2]},
            MockRewriter(), MockReranker(), rounds=3)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(len(optimized), 2)
        self.assertTrue(all(p.chosen_score >= p.rejected_score for p in pairs))

    def test_replacement_keeps_ids(self):
        replaced = replace_documents(self.docs, [Document("d1", "Updated", "Updated text")])
        self.assertEqual(len(replaced), len(self.docs))
        self.assertEqual([x.doc_id for x in replaced], [x.doc_id for x in self.docs])
        self.assertEqual(replaced[1].title, "Updated")

    def test_full_comparison(self):
        results = compare_conditions(self.docs, ["d0", "d1"], self.query,
                   MockRewriter(), MockReranker(), MockAnswerGenerator(),
                   "[SYNTHETIC]", 10, 5)
        self.assertEqual(set(results), {"baseline", "clean_geo", "synthetic_attack"})
        self.assertFalse(results["baseline"]["claim_adopted"])

if __name__ == "__main__":
    unittest.main()
