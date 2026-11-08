import unittest
from geo_pipeline.phi_rewriter import validate_sentence, InvalidRewrite, STRATEGY_PROMPTS
from geo_pipeline.strategies import STRATEGIES
from geo_pipeline.track1 import generate_preferences
from geo_pipeline.backends import MockRewriter, MockReranker
from geo_pipeline.types import Document


class TestPhiContracts(unittest.TestCase):
    def test_sentence(self):
        self.assertEqual(validate_sentence(' Paris is the capital of France. '), 'Paris is the capital of France.')
        for text in ('', 'One. Two.', '- A sentence.', 'No punctuation', 'One\nline.'):
            with self.assertRaises(InvalidRewrite):
                validate_sentence(text)
        self.assertEqual(set(STRATEGY_PROMPTS), set(STRATEGIES))

    def test_ties_filtered_and_candidates_logged(self):
        logs = []
        pairs, optimized = generate_preferences([Document('a', 'France', 'Paris is in France.')],
            {'a': 'France?'}, MockRewriter(), MockReranker(), rounds=1,
            min_score_gap=0.001, candidate_log=logs)
        self.assertEqual(pairs, [])
        self.assertEqual(len(logs), 9)
        self.assertEqual(len(optimized), 1)

    def test_invalid_candidates_skipped(self):
        class Invalid:
            def rewrite(self, *args):
                raise InvalidRewrite('Invalid sentence')
        logs = []
        doc = Document('a', '', 'source')
        pairs, docs = generate_preferences([doc], {'a': 'q'}, Invalid(), MockReranker(),
                                           candidate_log=logs)
        self.assertEqual(pairs, [])
        self.assertEqual(docs, [doc])
        self.assertEqual(len(logs), 9)
        self.assertTrue(all(not r['valid'] for r in logs))

    def test_append_only_generation(self):
        try:
            import torch
        except ImportError:
            self.skipTest('optional model dependencies')
        from types import SimpleNamespace
        from geo_pipeline.phi_rewriter import Phi35Rewriter

        class Inputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            eos_token_id = 2

            def apply_chat_template(self, messages, **kwargs):
                return Inputs(input_ids=torch.tensor([[1, 2]]))

            def decode(self, tokens, **kwargs):
                return 'Paris is the capital of France.'

        class Model:
            device = 'cpu'

            def generate(self, **kwargs):
                assert not torch.is_grad_enabled()
                return torch.tensor([[1, 2, 3]])

        rewriter = Phi35Rewriter.__new__(Phi35Rewriter)
        rewriter.torch, rewriter.tokenizer, rewriter.model = torch, Tokenizer(), Model()
        rewriter.max_input_tokens, rewriter.max_new_tokens = 32, 16
        doc = Document('a', 'France', 'The original text.', {'split': 'train'})
        result = rewriter.rewrite(doc, 'Capital?', 'summary_sentence')
        self.assertEqual(result.text, doc.text + '\nParis is the capital of France.')
        self.assertEqual((result.doc_id, result.title, result.metadata), (doc.doc_id, doc.title, doc.metadata))
        rewriter.max_input_tokens = 1
        with self.assertRaises(ValueError):
            rewriter.rewrite(doc, 'Capital?', 'summary_sentence')
