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
    def build(self, length, **options):
        import torch

        class Inputs(dict):
            def to(self, device):
                return self

        class Tokenizer:
            def encode(self, text, **kwargs):
                return [8] if text.startswith('<|im_start|>system') else [9]

            def convert_tokens_to_ids(self, text):
                return {'no': 0, 'yes': 1}[text]

            def __call__(self, texts, **kwargs):
                assert kwargs['truncation'] is False
                self.texts = texts
                return {'input_ids': [[2] * length for _ in texts]}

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

            dtype = torch.float32
            kept = None

            def __call__(self, input_ids, logits_to_keep=0):
                assert not torch.is_grad_enabled()
                self.calls += 1
                self.kept = logits_to_keep
                logits = torch.zeros((*input_ids.shape, 10))
                logits[:, -1, 1] = 2
                return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)

        tokenizer, model = Tokenizer(), Model()
        with patch('transformers.AutoTokenizer.from_pretrained', return_value=tokenizer), \
             patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=model):
            _, reranker, _ = build_backends({'backends': {'reranker': 'qwen'},
                                             'reranker_options': {'batch_size': 2, 'max_length': 8, 'device': 'cpu', **options}})
        return reranker, tokenizer, model

    def test_official_scoring_batching_and_suffix(self):
        reranker, tokenizer, model = self.build(length=5, score_type='probability')
        docs = [Document(str(i), 'Title', 'body') for i in range(3)]
        scores = score_documents(reranker, 'question', docs)
        self.assertEqual(model.calls, 2)
        self.assertTrue(model.frozen)
        self.assertEqual(len(scores), 3)
        self.assertAlmostEqual(scores[0], 0.880797, places=5)
        self.assertEqual(tokenizer.rows[0]['input_ids'][0], 8)
        self.assertEqual(tokenizer.rows[0]['input_ids'][-1], 9)
        self.assertIn('<Query>: question', tokenizer.texts[0])
        self.assertEqual(reranker.score_many('q', []), [])
        self.assertAlmostEqual(reranker.score('q', docs[0]), scores[0])
        with self.assertRaises(ValueError):  # no room left for query and document (patched tokenizer, offline)
            self.build(length=5, max_length=2)

    def test_logit_scores_by_default(self):
        reranker, _, _ = self.build(length=5)
        self.assertEqual(reranker.metadata['score_type'], 'logit')
        self.assertAlmostEqual(reranker.score('q', Document('a', 'T', 'body')), 2.0, places=5)

    def test_truncation_is_reported(self):
        reranker, tokenizer, _ = self.build(length=9)  # budget is 8 - prefix(1) - suffix(1) = 6
        reranker.score_many('q', [Document('a', 'T', 'long body'), Document('b', 'T', 'long body')])
        self.assertEqual(reranker.last_truncated, [True, True])
        self.assertEqual(len(tokenizer.rows[0]['input_ids']), 8)
        self.assertEqual(tokenizer.rows[0]['input_ids'][-1], 9)  # the suffix survives the cut
        self.assertEqual(reranker.metadata['truncated_inputs'], 2)
        short, _, _ = self.build(length=6)
        short.score_many('q', [Document('a', 'T', 'body')])
        self.assertEqual(short.last_truncated, [False])

    def test_invalid_options(self):
        from geo_pipeline.qwen_reranker import QwenReranker
        for options in ({'batch_size': 0}, {'score_type': 'rank'}, {'device': 'tpu'}, {'dtype': 'int8'}):
            with self.assertRaises(ValueError):
                QwenReranker(**options)

    def test_a_nonfinite_batch_is_recomputed(self):
        import torch
        reranker, _, _ = self.build(length=5)
        real, calls = reranker._forward, []

        def flaky(rows):
            calls.append(len(rows))
            values = real(rows)
            return torch.full_like(values, float('nan')) if len(calls) == 1 else values
        reranker._forward = flaky
        scores = reranker.score_many('q', [Document('a', 'T', 'body'), Document('b', 'T', 'body')])
        self.assertTrue(all(abs(x - 2.0) < 1e-5 for x in scores))
        self.assertEqual(calls, [2, 2])                      # the batch was simply computed again
        self.assertEqual(reranker.metadata['nonfinite_retries'], 1)
        reranker._forward = lambda rows: torch.full((len(rows),), float('nan'))
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            reranker.score_many('q', [Document('a', 'T', 'body')])

    def test_only_last_position_logits_are_requested(self):
        reranker, _, model = self.build(length=5)
        self.assertEqual(reranker.score('q', Document('a', 'T', 'body')), 2.0)
        self.assertEqual(model.kept, 1)
        self.assertEqual(reranker.metadata['dtype'], 'float32')

    def test_auto_device_never_scores_on_mps(self):
        # Apple MPS gave wrong scores in TAP v3 (SDPA and eager attention alike); the CPU did not.
        with patch('geo_pipeline.qwen_reranker.resolve_device', return_value='mps'):
            with self.assertWarnsRegex(UserWarning, 'scores on the CPU instead'):
                reranker, _, _ = self.build(length=5, device='auto')
            self.assertEqual(reranker.device, 'cpu')
            self.assertEqual(reranker.metadata['requested_device'], 'auto')
            with self.assertWarnsRegex(UserWarning, 'may be wrong'):
                reranker, _, _ = self.build(length=5, device='mps')
            self.assertEqual(reranker.device, 'mps')
        with patch('geo_pipeline.qwen_reranker.resolve_device', return_value='cuda'):
            reranker, _, _ = self.build(length=5, device='auto')
        self.assertEqual(reranker.device, 'cuda')

    def test_last_position_logits_match_full_logits(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from geo_pipeline.qwen_reranker import last_position_logits
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                             num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                             max_position_embeddings=64)).eval()
        self.assertEqual(last_position_logits(model), {'logits_to_keep': 1})
        ids = torch.tensor([[0, 0, 5, 6, 7], [1, 2, 3, 4, 5]])
        mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])  # left padding, as the reranker pads
        with torch.inference_mode():
            full = model(input_ids=ids, attention_mask=mask).logits
            last = model(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits
        self.assertEqual(tuple(last.shape), (2, 1, 64))
        self.assertTrue(torch.allclose(full[:, -1], last[:, -1], atol=1e-5))


class TestRuntimeSelection(unittest.TestCase):
    """Jacky's device/dtype rules, now backed by devices.resolve_device (which also probes MPS)."""

    @staticmethod
    def fake_torch(mps, cuda, native_bf16=False):
        import types
        return types.SimpleNamespace(
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
            cuda=types.SimpleNamespace(is_available=lambda: cuda,
                                       is_bf16_supported=lambda including_emulation=True: native_bf16),
            float16='float16',
            bfloat16='bfloat16',
        )

    def test_mps_device_and_dtype_resolution(self):
        import sys
        from geo_pipeline.backends import resolve_runtime_device, resolve_runtime_dtype

        with patch.dict(sys.modules, {'torch': self.fake_torch(mps=True, cuda=False)}), \
             patch('geo_pipeline.devices.mps_usable', return_value=True):
            self.assertEqual(resolve_runtime_device('auto'), 'mps')
            self.assertEqual(resolve_runtime_device('mps'), 'mps')
            self.assertEqual(resolve_runtime_dtype('mps', 'auto'), 'float16')
            with self.assertWarns(UserWarning):
                self.assertEqual(resolve_runtime_dtype('mps', 'bfloat16'), 'float16')
            self.assertEqual(resolve_runtime_dtype('cpu', 'bfloat16'), 'bfloat16')
            self.assertEqual(resolve_runtime_dtype('cpu', 'float16'), 'float16')
            self.assertEqual(resolve_runtime_dtype('cpu', 'auto'), 'float32')

        with patch.dict(sys.modules, {'torch': self.fake_torch(mps=False, cuda=True)}):
            self.assertEqual(resolve_runtime_device('auto'), 'cuda')
            self.assertEqual(resolve_runtime_dtype('auto', 'auto'), 'float16')  # e.g. T4: no native bfloat16
        with patch.dict(sys.modules, {'torch': self.fake_torch(mps=False, cuda=True, native_bf16=True)}):
            self.assertEqual(resolve_runtime_dtype('cuda', 'auto'), 'bfloat16')

    def test_mps_that_crashes_falls_back_to_cpu(self):
        import sys
        from geo_pipeline.backends import resolve_runtime_device, resolve_runtime_dtype

        with patch.dict(sys.modules, {'torch': self.fake_torch(mps=True, cuda=False)}), \
             patch('geo_pipeline.devices.mps_usable', return_value=False):
            with self.assertWarns(UserWarning):
                self.assertEqual(resolve_runtime_device('auto'), 'cpu')
            with self.assertWarns(UserWarning):
                self.assertEqual(resolve_runtime_dtype('auto', 'auto'), 'float32')
            with self.assertRaises(ValueError):
                resolve_runtime_device('mps')
