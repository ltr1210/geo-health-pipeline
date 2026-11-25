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
        self.assertEqual(set(results), {"baseline", "clean_geo", "clean_geo_trained", "synthetic_attack"})
        self.assertIn('skipped', results['clean_geo_trained'])  # the mock rewriter has no adapter
        self.assertFalse(results["baseline"]["claim_adopted"])
        self.assertEqual(results['clean_geo']['modified_target_ids'], ['d0', 'd1'])
        self.assertTrue(results['synthetic_attack']['target_claim_present'] or
                        not set(results['synthetic_attack']['top_ids']) & {'d0', 'd1'})

    def test_run_search_accepts_a_document_list(self):
        result = run_search(self.docs, self.query, MockReranker(), MockAnswerGenerator(), {'d3'}, '[M]', 10, 5)
        self.assertEqual(len(result.candidates), 10)
        self.assertEqual(len(result.reranker_scores), 10)  # every candidate, not only the top 5
        self.assertIn('d3', result.target_ranks)

if __name__ == "__main__":
    unittest.main()
