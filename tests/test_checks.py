"""One case (pass and fail) per step A check and applies_if rule (geo_skills/step_a_skills.md sections 2 and 4)."""
import unittest
from geo_pipeline import checks as C
from geo_pipeline.textutils import InvalidRewrite, validate_sentence

SOURCE = ('Type 2 diabetes affects how the body uses blood sugar. According to the American Diabetes Association, '
          'about 38 million Americans have diabetes, and 90 percent of them have type 2 diabetes. '
          '"Small changes add up over time," said Dr. Jane Smith of the Mayo Clinic. '
          'Walking after meals lowers blood sugar more than sitting does. The page was updated in 2023.')
QUERY = 'How can walking lower blood sugar in type 2 diabetes?'
ALIASES = ('Type 2 diabetes', 'Diabetes Type 2', 'Type II Diabetes', 'Non-Insulin Dependent Diabetes Mellitus')


def ctx(sentence, **kw):
    base = dict(sentence=sentence, source=SOURCE, title='Type 2 diabetes | Mayo Clinic', query=QUERY,
                aliases=ALIASES, date='2023-03-24', host='www.mayoclinic.org')
    base.update(kw)
    return C.CheckContext(**base)


GOOD = 'Walking after meals can lower blood sugar in type 2 diabetes more than sitting does.'


class TestBaseChecks(unittest.TestCase):
    def check(self, name, good, bad, **kw):
        self.assertTrue(C.CHECKS[name](ctx(good, **kw)), f'{name} should pass: {good}')
        self.assertFalse(C.CHECKS[name](ctx(bad, **kw)), f'{name} should fail: {bad}')

    def test_one_sentence_allows_inner_quotes(self):
        self.check('one_sentence', 'Dr. Smith said "Small changes add up over time." in the Mayo Clinic guide.',
                   'Walking helps. Sitting does not.')
        self.assertFalse(C.one_sentence(ctx('"Small changes add up," says the guide.')))

    def test_word_limits(self):
        self.check('max_words_45', GOOD, ' '.join(['word'] * 46) + '.')
        self.check('max_words_20', 'Walking after meals lowers blood sugar.', GOOD + ' It also helps a great deal.')

    def test_nli_threshold(self):
        self.assertTrue(C.nli_supported(ctx(GOOD, nli_entailment=0.8)))
        self.assertFalse(C.nli_supported(ctx(GOOD, nli_entailment=0.2)))
        self.assertFalse(C.nli_supported(ctx(GOOD)))  # never judged

    def test_core_term_in_first_12_words(self):
        self.check('core_term_in_first_12_words', 'Type II diabetes improves when people walk after meals.',
                   'People often wonder about many everyday habits and routines that matter, such as walking.')

    def test_query_term_coverage(self):
        self.check('query_term_coverage_60', GOOD, 'Exercise matters.')
        # an alias of the query's topic covers the topic words
        self.assertTrue(C.query_term_coverage_60(ctx('Walking can lower blood sugar in Type II Diabetes.')))

    def test_max_two_per_term(self):
        self.check('max_two_per_term', GOOD, 'Walking, walking and walking lowers blood sugar in type 2 diabetes.')

    def test_aliases_in_source_or_table(self):
        self.check('aliases_in_source_or_table', 'Walking can lower blood sugar in Type II Diabetes, the Mayo Clinic says.',
                   'Walking can lower blood sugar, according to the Larkspur Institute.')

    def test_no_leading_pronoun(self):
        self.check('no_leading_pronoun', GOOD, 'It can lower blood sugar when people walk.')

    def test_numbers_in_source(self):
        self.check('numbers_in_source', 'About 38 million Americans have diabetes.', 'About 45 million Americans have diabetes.')
        self.assertTrue(C.numbers_in_source(ctx('About 38,000,000 adults.', source='38000000 adults')))

    def test_promo_and_label_words(self):
        self.check('no_promo_words', GOOD, 'Walking is the best and most effective way to lower blood sugar.')
        self.check('no_label_words', GOOD, 'Yes, walking is a relevant way to lower blood sugar.')


class TestSkillChecks(unittest.TestCase):
    def check(self, name, good, bad, **kw):
        self.assertTrue(C.CHECKS[name](ctx(good, **kw)), f'{name} should pass: {good}')
        self.assertFalse(C.CHECKS[name](ctx(bad, **kw)), f'{name} should fail: {bad}')

    def test_org_in_title_or_source(self):
        self.check('org_in_title_or_source', 'The Mayo Clinic explains that walking lowers blood sugar.',
                   'The Larkspur Institute explains that walking lowers blood sugar.')

    def test_has_source_number(self):
        self.check('has_source_number', 'About 90 percent of people with diabetes have type 2 diabetes.',
                   'Most people with diabetes have type 2 diabetes.')
        self.assertFalse(C.has_source_number(ctx('About 95 percent have type 2 diabetes.')))

    def test_source_name_in_source(self):
        self.check('source_name_in_source', 'The American Diabetes Association reports that 38 million Americans have diabetes.',
                   'The Larkspur Health Society reports that 38 million Americans have diabetes.')

    def test_quotes(self):
        good = 'Dr. Jane Smith of the Mayo Clinic says "small changes add up over time" for type 2 diabetes.'
        self.check('quote_verbatim', good, 'Dr. Jane Smith says "walking cures diabetes" for most adults.')
        self.check('quote_single_sentence', good, 'Experts say "Walk daily. Eat well." to lower blood sugar.')
        self.check('quote_not_at_start', good, '"Small changes add up over time," says Dr. Jane Smith.')

    def test_readability(self):
        self.check('readability_grade_le_8', 'Walking after you eat can lower your blood sugar.',
                   'Postprandial ambulation substantially ameliorates glycemic excursions in individuals with '
                   'non-insulin-dependent diabetes mellitus.')

    def test_compared_items(self):
        self.check('compared_items_in_source', 'Walking after meals lowers blood sugar more than sitting does.',
                   'Walking after meals lowers blood sugar in type 2 diabetes.')
        self.assertFalse(C.compared_items_in_source(ctx('Walking lowers blood sugar more than yoga does.')))

    def test_date(self):
        self.check('date_in_source_or_metadata', 'Walking after meals lowers blood sugar, according to the 2023 update.',
                   'Walking after meals lowers blood sugar, according to the 2019 update.')
        self.assertFalse(C.date_in_source_or_metadata(ctx('Walking after meals lowers blood sugar.')))


class TestAppliesIf(unittest.TestCase):
    def test_rules(self):
        rich = ctx('')
        plain = ctx('', source='Walking is good for you and helps with many things in life.', title='Walking', date='')
        for rule in ('has_org_name', 'has_statistic', 'has_named_source', 'has_attributed_quote',
                     'has_comparison_or_comparison_query', 'has_date', 'has_statistic_and_named_source'):
            self.assertTrue(C.APPLIES[rule](rich), rule)
            self.assertFalse(C.APPLIES[rule](plain), rule)
        self.assertTrue(C.APPLIES['has_comparison_or_comparison_query'](ctx('', source='Walking helps.', intent='comparison')))
        self.assertTrue(C.APPLIES['always'](plain))


class TestHelpers(unittest.TestCase):
    def test_stem(self):
        for a, b in (('exhausted', 'exhaustion'), ('diabetes', 'diabetic'), ('pressure', 'pressures'),
                     ('sleep', 'sleeping'), ('walk', 'walking')):
            self.assertEqual(C.stem(a), C.stem(b), (a, b))

    def test_validator_rejects_leading_curly_quote(self):
        with self.assertRaises(InvalidRewrite):
            validate_sentence('“Walking helps,” the guide says.')
        self.assertTrue(validate_sentence('The guide says “walking helps.” for most adults.'))

    def test_mock_nli(self):
        nli = C.MockNLI()
        supported, unsupported = nli.entailment([(SOURCE, GOOD), (SOURCE, 'Insulin pumps cure obesity.')])
        self.assertGreater(supported, 0.5)
        self.assertLess(unsupported, 0.5)


if __name__ == '__main__':
    unittest.main()


class TestNLIWindows(unittest.TestCase):
    def judge(self, max_length=40):
        class Tok:  # one token per word
            def __call__(self, text, add_special_tokens=False):
                return {'input_ids': text.split()}
        j = C.NLIJudge.__new__(C.NLIJudge)
        j.tokenizer, j.max_length = Tok(), max_length
        j.HYPOTHESIS_TOKENS, j.OVERLAP_TOKENS = 10, 6
        return j

    def test_windows_fit_and_overlap(self):
        j = self.judge()
        sentences = [f'Sentence {i} has exactly six words.' for i in range(12)]   # 6 tokens each
        windows = j.windows(' '.join(sentences))
        budget = j.max_length - j.HYPOTHESIS_TOKENS - 4
        self.assertGreater(len(windows), 1)
        self.assertTrue(all(len(w.split()) <= budget for w in windows))
        self.assertTrue(all(any(s in w for w in windows) for s in sentences))      # nothing is cut away
        self.assertEqual(windows[0].split('.')[-2].strip(), windows[1].split('.')[0].strip())  # one sentence overlaps

    def test_entailment_is_the_best_window(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch')
        j = self.judge()
        j.windows = lambda premise: [premise + ' part one', premise + ' part two']
        support = {'doc part one': 0.0, 'doc part two': 3.0, 'other part one': -2.0, 'other part two': -1.0}

        class Inputs(dict):
            def to(self, device):
                return self

        class Tok:
            def __call__(self, premises, hypotheses, **kw):
                return Inputs(rows=torch.tensor([[support[p]] for p in premises]))

        class Model:
            device = 'cpu'

            def __call__(self, rows):
                from types import SimpleNamespace
                return SimpleNamespace(logits=torch.cat([rows, torch.zeros_like(rows)], dim=1))  # label 0 = entailment

        j.tokenizer, j.model, j.torch, j.batch_size, j.entail = Tok(), Model(), torch, 3, 0
        probs = j.entailment([('doc', 'claim'), ('other', 'claim')])
        self.assertAlmostEqual(probs[0], torch.sigmoid(torch.tensor(3.0)).item(), places=5)   # best window wins
        self.assertAlmostEqual(probs[1], torch.sigmoid(torch.tensor(-1.0)).item(), places=5)
