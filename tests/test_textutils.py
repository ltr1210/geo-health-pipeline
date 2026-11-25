import unittest
from geo_pipeline.textutils import (InvalidRewrite, extract_inserted, insert_sentence, sentence_boundaries,
                                    to_passage, validate_sentence)
from geo_pipeline.phi_rewriter import InvalidRewrite as ReExported
from geo_pipeline.types import Document


class TestSentenceValidation(unittest.TestCase):
    def test_accepts_health_text_with_decimals_and_abbreviations(self):
        for text in ('Paris is the capital of France.',
                     'Adults need about 1.5 mg of vitamin B6 daily.',
                     'Good sources, e.g. eggs and fish, provide vitamin B12.',
                     'Good sources (e.g. Eggs) provide vitamin B12.',
                     'The U.S. FDA limits caffeine in some products.',
                     'Most U.S. adults sleep less than seven hours.',
                     'Dr. Lee recommends a consistent sleep schedule.',
                     'Doses vary, i.e. by age and weight.',
                     'Approx. 5 mg is enough for most adults.',
                     'Oils, nuts, etc. are good sources of vitamin E.',
                     'Visit www.cdc.gov for details.',
                     'Is fatigue common after an infection?',
                     'He said "rest."',
                     'Adults need vitamin D.'):
            self.assertEqual(validate_sentence(' ' + text + ' '), text)

    def test_rejects_non_sentences_and_multiple_sentences(self):
        for text in ('', 'One. Two.', '- A sentence.', 'No punctuation', 'One\nline.', 'It helps! It works.',
                     'Is it safe? Yes.', '...', '# Heading.', '"Quoted start."', 'Sleep matters. Rest too.',
                     'Low vitamin B12. Eat eggs.',
                     # second sentences after a single capital letter, an ambiguous abbreviation, or a number
                     'Adults need vitamin D. Sunlight helps.', 'Get the hepatitis B. Vaccines are safe.',
                     'The answer is no. Ask your doctor.', 'Rest for 30 min. Then stretch gently.',
                     'Most adults need 7 hours of sleep. 30% get less.', 'Sleep matters. it helps.',
                     'Use oils, nuts, etc. Then rest.', 'It is common in the U.S. Most adults sleep less.',
                     'Rest well... Then stretch.',
                     # conservative: a single capital letter is not taken as a person's initial
                     'Guidance from J. Smith covers adults.'):
            with self.assertRaises(InvalidRewrite, msg=text):
                validate_sentence(text)
        self.assertIs(InvalidRewrite, ReExported)

    def test_boundaries(self):
        self.assertEqual(sentence_boundaries('One. Two.'), [4])
        self.assertEqual(sentence_boundaries('About 1.5 mg. Then rest.'), [13])
        self.assertEqual(sentence_boundaries('About 1.5 mg. 2 more.'), [13])


class TestPassages(unittest.TestCase):
    def test_short_document_unchanged(self):
        doc = Document('a', 'T', 'Short text here.', {'k': 1})
        passage = to_passage(doc, 10)
        self.assertEqual(passage.text, doc.text)
        self.assertEqual(passage.metadata['passage']['truncated'], False)
        self.assertEqual(passage.metadata['k'], 1)
        self.assertIs(to_passage(doc, None), doc)

    def test_cut_extends_to_sentence_end(self):
        text = 'One two three four five six. Seven eight nine ten.'
        passage = to_passage(Document('a', 'T', text), 4, slack_words=5)
        self.assertEqual(passage.text, 'One two three four five six.')
        self.assertEqual(passage.metadata['passage'], {'max_words': 4, 'original_words': 10, 'words': 6, 'truncated': True})

    def test_hard_cut_without_nearby_sentence_end(self):
        text = ' '.join(f'w{i}' for i in range(30)) + '.'
        passage = to_passage(Document('a', 'T', text), 5, slack_words=3)
        self.assertEqual(passage.text, 'w0 w1 w2 w3 w4')
        self.assertEqual(passage.metadata['passage']['words'], 5)

    def test_abbreviation_and_decimal_do_not_end_passage(self):
        text = 'Take 1.5 mg daily, e.g. With food or as Dr. Lee advised. Next sentence here.'
        passage = to_passage(Document('a', 'T', text), 4, slack_words=20)
        self.assertEqual(passage.text, 'Take 1.5 mg daily, e.g. With food or as Dr. Lee advised.')

    def test_text_without_spaces_is_capped_by_characters(self):
        blob = 'x' * 50000
        passage = to_passage(Document('a', 'T', blob), 500)
        self.assertEqual(len(passage.text), 8 * (500 + 60))
        self.assertTrue(passage.metadata['passage']['char_capped'])
        normal = to_passage(Document('a', 'T', ' '.join(['word'] * 400) + '.'), 500)
        self.assertNotIn('char_capped', normal.metadata['passage'])

    def test_paragraphs_preserved_and_bad_limits(self):
        passage = to_passage(Document('a', 'T', 'Para one is here.\n\nPara two follows now. And more words.'), 6, slack_words=5)
        self.assertEqual(passage.text, 'Para one is here.\n\nPara two follows now.')
        for bad in (0, -1, 2.5):
            with self.assertRaises(ValueError):
                to_passage(Document('a', 'T', 'x'), bad)


class TestInsertion(unittest.TestCase):
    def test_round_trip_both_positions(self):
        for position in ('end', 'start'):
            full = insert_sentence('Body text.', 'New fact.', position)
            self.assertEqual(extract_inserted('Body text.', full, position), ('New fact.', position))
            self.assertEqual(extract_inserted('Body text.', full), ('New fact.', position))
        self.assertEqual(insert_sentence('Body.', 'S.', 'start'), 'S.\nBody.')

    def test_rejects_other_edits(self):
        with self.assertRaises(ValueError):
            extract_inserted('Body text.', 'A different text.')
        with self.assertRaises(ValueError):
            insert_sentence('Body.', 'S.', 'middle')
