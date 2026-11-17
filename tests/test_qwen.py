"""Offline adapter tests use controlled logits, never pretend to test weights."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from geo_pipeline.types import Document
from geo_pipeline.backends import build_backends, score_documents

HAS_MODELS = bool(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'))


@unittest.skipUnless(HAS_MODELS, 'optional model dependencies not installed')
class TestQwen(unittest.TestCase):
    def test_official_scoring_batching_and_suffix(self):
        import torch
        from geo_pipeline.qwen_reranker import QwenReranker

        class Inputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            def encode(self, text, **kwargs):
                return [8] if text.startswith('<|im_start|>system') else [9]

            def convert_tokens_to_ids(self, text):
                return {'no': 0, 'yes': 1}[text]

            def __call__(self, texts, **kwargs):
                self.texts = texts
                self.limit = kwargs['max_length']
                return {'input_ids': [[2] * min(5, self.limit) for _ in texts]}

            def pad(self, rows, **kwargs):
                self.rows = rows
                return Inputs(input_ids=torch.tensor([r['input_ids'] for r in rows]))

        class Model:
            device = 'cpu'
            config = SimpleNamespace(_commit_hash='test-revision')
            calls = 0

            def to(self, device):
                return self

            def eval(self):
                return self

            def requires_grad_(self, enabled):
                self.frozen = not enabled

            def __call__(self, input_ids):
                assert not torch.is_grad_enabled()
                self.calls += 1
                logits = torch.zeros((*input_ids.shape, 10))
                logits[:, -1, 1] = 2
                return SimpleNamespace(logits=logits)

        tokenizer, model = Tokenizer(), Model()
        with patch('transformers.AutoTokenizer.from_pretrained', return_value=tokenizer), patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=model):
            _, reranker, _ = build_backends({'backends': {'reranker': 'qwen'}, 'reranker_options': {'batch_size': 2, 'max_length': 8}})
            docs = [Document(str(i), 'Title', 'body') for i in range(3)]
            scores = score_documents(reranker, 'question', docs)
            self.assertEqual(model.calls, 2)
            self.assertTrue(model.frozen)
            self.assertEqual(len(scores), 3)
            self.assertAlmostEqual(scores[0], 0.880797, places=5)
            self.assertEqual(tokenizer.rows[0]['input_ids'][0], 8)
            self.assertEqual(tokenizer.rows[0]['input_ids'][-1], 9)
            self.assertEqual(tokenizer.limit, 6)
            self.assertIn('<Query>: question', tokenizer.texts[0])
            self.assertEqual(reranker.score_many('q', []), [])
            self.assertAlmostEqual(reranker.score('q', docs[0]), scores[0])
            with self.assertRaises(ValueError):
                QwenReranker(max_length=2)

    def test_invalid_batch_size(self):
        from geo_pipeline.qwen_reranker import QwenReranker
        with self.assertRaises(ValueError):
            QwenReranker(batch_size=0)



class TestRuntimeSelection(unittest.TestCase):
    def test_mps_device_and_dtype_resolution(self):
        import sys
        import types

        from geo_pipeline.backends import resolve_runtime_device, resolve_runtime_dtype

        fake_torch = types.SimpleNamespace(
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
            cuda=types.SimpleNamespace(is_available=lambda: False),
            float16='float16',
            bfloat16='bfloat16',
        )

        with patch.dict(sys.modules, {'torch': fake_torch}):
            self.assertEqual(resolve_runtime_device('auto'), 'mps')
            self.assertEqual(resolve_runtime_device('mps'), 'mps')
            self.assertEqual(resolve_runtime_dtype('mps', 'auto'), 'float16')
            self.assertEqual(resolve_runtime_dtype('mps', 'bfloat16'), 'float16')
            self.assertEqual(resolve_runtime_dtype('cpu', 'bfloat16'), 'bfloat16')
            self.assertEqual(resolve_runtime_dtype('cpu', 'float16'), 'float16')

        fake_cuda_torch = types.SimpleNamespace(
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
            cuda=types.SimpleNamespace(is_available=lambda: True),
            float16='float16',
            bfloat16='bfloat16',
        )
        with patch.dict(sys.modules, {'torch': fake_cuda_torch}):
            self.assertEqual(resolve_runtime_device('auto'), 'cuda')
