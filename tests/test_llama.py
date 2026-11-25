import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from geo_pipeline.llama_generator import LlamaAnswerGenerator, parse_answer
from geo_pipeline.types import Document


class TestCitations(unittest.TestCase):
    def setUp(self):
        self.docs = [Document('a', 'A', 'First source'), Document('b', 'B', 'Second source')]

    def test_citation_mapping_and_deduplication(self):
        answer = parse_answer('Supported [2]. Also [1] and [2].', self.docs)
        self.assertEqual(answer.citations, ['b', 'a'])
        self.assertEqual(answer.invalid_citations, [])

    def test_grouped_and_range_citations(self):
        self.assertEqual(parse_answer('Both [1, 2].', self.docs).citations, ['a', 'b'])
        self.assertEqual(parse_answer('Both [2; 1].', self.docs).citations, ['b', 'a'])
        self.assertEqual(parse_answer('Both [1-2].', self.docs).citations, ['a', 'b'])

    def test_invalid_citations_are_recorded_not_fatal(self):
        for text, invalid in (('Invalid [0]', [0]), ('Invalid [3]', [3]), ('Valid [1] invalid [5]', [5]), ('Year [2023]', [2023])):
            answer = parse_answer(text, self.docs)
            self.assertEqual(answer.invalid_citations, invalid)
        self.assertEqual(parse_answer('Valid [1] invalid [5]', self.docs).citations, ['a'])
        with self.assertRaises(ValueError):
            parse_answer('', self.docs)

    def test_abstention(self):
        self.assertEqual(parse_answer('The sources do not answer the question.', self.docs).citations, [])

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'), 'optional model dependencies')
    def test_generation_and_context_budget(self):
        import torch

        class Inputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            eos_token_id = 2

            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return Inputs(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3))

            def decode(self, tokens, **kwargs):
                self.decoded = tokens.tolist()
                return 'First source [1].'

        class Model:
            device = 'cpu'
            config = SimpleNamespace(max_position_embeddings=100, _commit_hash='test')

            def to(self, device):
                return self

            def eval(self):
                return self

            def requires_grad_(self, enabled):
                self.frozen = not enabled

            def generate(self, **kwargs):
                assert not torch.is_grad_enabled()
                assert kwargs['do_sample'] is False
                return torch.tensor([[1, 2, 3, 8, 9]])

        tokenizer, model = Tokenizer(), Model()
        with patch('transformers.AutoTokenizer.from_pretrained', return_value=tokenizer), patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=model):
            generator = LlamaAnswerGenerator(max_input_tokens=10, max_new_tokens=10, device='cpu')
            answer = generator.generate('Question?', self.docs)
            self.assertEqual(answer.citations, ['a'])
            self.assertEqual(tokenizer.decoded, [8, 9])
            self.assertIn('Question?', tokenizer.messages[1]['content'])
            self.assertTrue(model.frozen)
            self.assertEqual(generator.generate('q', []).citations, [])
            generator.max_input_tokens = 2
            with self.assertRaises(ValueError):
                generator.generate('q', self.docs)
