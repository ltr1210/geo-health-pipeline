import json
import tempfile
import unittest
from pathlib import Path
import importlib.util
from geo_pipeline.training import preference_rows, resolve_lora_targets, LoraDPOTrainer


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages)


class TestTraining(unittest.TestCase):
    def pair(self):
        return dict(source_doc_id='a', source_title='France', start_text='Source text.', query='Capital?',
                    chosen='Source text.\nParis is the capital.', rejected='Source text.\nFrance has a capital.',
                    chosen_score=0.9, rejected_score=0.1)

    def load(self, rows):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'pairs.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            return preference_rows(path, Tokenizer())

    def test_completion_is_only_appended_sentence(self):
        rows, skipped = self.load([self.pair()])
        self.assertEqual(rows[0]['chosen'], 'Paris is the capital.')
        self.assertIn('Source text.', rows[0]['prompt'])
        self.assertIn('France', rows[0]['prompt'])
        self.assertEqual(skipped, 0)

    def test_ties_and_empty_data_fail(self):
        pair = self.pair()
        pair['chosen_score'] = pair['rejected_score']
        for rows in ([], [pair]):
            with self.assertRaises(ValueError):
                self.load(rows)

    def test_non_append_pair_fails(self):
        pair = self.pair()
        pair['chosen'] = 'An entirely different document.'
        with self.assertRaises(ValueError):
            self.load([pair])

    def test_mixed_rows_filter_ties(self):
        pair = self.pair()
        tie = {**pair, 'chosen_score': pair['rejected_score']}
        rows, skipped = self.load([pair, tie])
        self.assertEqual((len(rows), skipped), (1, 1))

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            LoraDPOTrainer(max_steps=0)
        with self.assertRaises(ValueError):
            LoraDPOTrainer(max_length=100, max_prompt_length=100)
        with self.assertRaises(ValueError):
            LoraDPOTrainer(attn_implementation='flash')
        self.assertIsNone(LoraDPOTrainer().options['attn_implementation'])   # eager on MPS, chosen in train()


class TestInsertPositions(unittest.TestCase):
    def test_start_position_pairs(self):
        pair = dict(source_doc_id='a', source_title='France', start_text='Source text.', query='Capital?',
                    chosen='Paris is the capital.\nSource text.', rejected='France has a capital.\nSource text.',
                    chosen_score=2.0, rejected_score=0.5, insert_position='start')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'pairs.jsonl'
            path.write_text(json.dumps(pair) + '\n')
            rows, _ = preference_rows(path, Tokenizer())
        self.assertEqual(rows[0]['chosen'], 'Paris is the capital.')
        self.assertIn('beginning of a document', rows[0]['prompt'])

    def test_mixed_positions_fail(self):
        pair = dict(source_doc_id='a', start_text='Source text.', query='q', chosen='Source text.\nA fact.',
                    rejected='Other fact.\nSource text.', chosen_score=2.0, rejected_score=0.5)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'pairs.jsonl'
            path.write_text(json.dumps(pair) + '\n')
            with self.assertRaises(ValueError):
                preference_rows(path, Tokenizer())

    def test_device_validation(self):
        with self.assertRaises(ValueError):
            LoraDPOTrainer(device='tpu')
        LoraDPOTrainer(device='mps')
        LoraDPOTrainer(device='auto')


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'), 'optional model dependencies')
class TestLoraTargets(unittest.TestCase):
    def tiny(self, family):
        from transformers import LlamaConfig, LlamaForCausalLM, Phi3Config, Phi3ForCausalLM
        sizes = dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                     num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
        return Phi3ForCausalLM(Phi3Config(**sizes, pad_token_id=0)) if family == 'phi3' else LlamaForCausalLM(LlamaConfig(**sizes))

    def test_auto_matches_the_architecture(self):
        self.assertEqual(resolve_lora_targets(self.tiny('phi3')), ['qkv_proj', 'o_proj'])
        self.assertEqual(resolve_lora_targets(self.tiny('llama')), ['q_proj', 'v_proj'])

    def test_explicit_targets_are_checked(self):
        with self.assertRaisesRegex(ValueError, 'not in this model'):
            resolve_lora_targets(self.tiny('phi3'), ['q_proj', 'v_proj'])
        self.assertEqual(resolve_lora_targets(self.tiny('phi3'), ['qkv_proj']), ['qkv_proj'])
        self.assertEqual(resolve_lora_targets(self.tiny('phi3'), 'all-linear'), 'all-linear')


class TestBudgetsAndPrecision(unittest.TestCase):
    class WordTokenizer:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    def test_overlong_pairs_are_dropped_and_counted(self):
        from geo_pipeline.training import drop_overlong
        rows = [{'prompt': 'a b c', 'chosen': 'x', 'rejected': 'y'},
                {'prompt': ' '.join(['w'] * 50), 'chosen': 'x', 'rejected': 'y'},
                {'prompt': 'a', 'chosen': ' '.join(['z'] * 30), 'rejected': 'y'}]
        kept, dropped = drop_overlong(rows, self.WordTokenizer(), max_prompt_length=10, max_length=20)
        self.assertEqual((len(kept), dropped), (1, 2))
        with self.assertRaises(ValueError):
            drop_overlong(rows[1:], self.WordTokenizer(), max_prompt_length=10, max_length=20)

    def test_precision_checks_fail_early(self):
        from geo_pipeline.training import check_precision
        with self.assertRaisesRegex(ValueError, 'bfloat16'):
            check_precision('mps', 'float16', '2.7.1')
        with self.assertRaises(ValueError):
            check_precision('cpu', 'float16', '2.7.1')
        check_precision('mps', 'float16', '2.8.0')
        check_precision('mps', 'bfloat16', '2.7.1')
        with self.assertRaisesRegex(ValueError, 'float32'):
            check_precision('mps', 'bfloat16', '2.7.1', mps_bf16=False)  # e.g. macOS 13
        check_precision('cuda', 'float16', '2.7.1+cu121')
