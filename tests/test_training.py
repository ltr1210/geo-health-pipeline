import json
import tempfile
import unittest
from pathlib import Path
from geo_pipeline.training import preference_rows, LoraDPOTrainer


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
