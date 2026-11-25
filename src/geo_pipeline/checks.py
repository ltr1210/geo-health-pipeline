"""Step A automatic checks (geo_skills/step_a_skills.md section 4, and the per-skill checks of section 2).

Every check takes a CheckContext and returns True (passed) or False. A candidate can be `chosen` only if every
check that applies to it passes. The checks are simple, documented heuristics, not semantic judgements; the
pilot (section 8) measures how often each one passes, and a rule that misfires should be fixed here.

applies_if conditions (APPLIES) decide whether a skill is run for a document at all.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .textutils import InvalidRewrite, sentence_boundaries, validate_sentence

WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?(?:-[A-Za-z0-9]+)*")
NUMBER = re.compile(r'(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?')
YEAR = re.compile(r'\b(?:19|20)\d{2}\b')
MONTHS = ('january|february|march|april|may|june|july|august|september|october|november|december|'
          'jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec')
QUOTE = re.compile(r'“([^”]+)”|"([^"]+)"')
STOPWORDS = frozenset('''a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who whom why will with would you
your yours yourself yourselves i'm it's don't doesn't isn't can't cannot may might must also really actually even still'''.split())
GENERIC = frozenset('''day days time times people person way ways thing things good bad help helps helping use used using try
trying feel feeling feels get gets getting make makes making take takes taking need needs want wants know tell mean means lot
lots much many something anything everything someone anyone normal kind kinds sure okay ok best better worse'''.split())
PRONOUNS = frozenset('it its this these those that they them their he she his her we our you your i'.split())
LABEL_WORDS = re.compile(r'\b(relevant|relevance|yes|true|correct answer)\b', re.I)
ORG_WORDS = ('Association|Institute|Institutes|Society|Foundation|Clinic|Hospital|Hospitals|University|College|Academy|'
             'Center|Centre|Centers|Organization|Organisation|Department|Agency|Council|Board|Network|Service|Services|'
             'Alliance|Coalition|Federation|Administration|Commission|Ministry|School|Laboratory|Trust|Journal|Library|'
             'Medicine|Health|Healthcare|Program|Programme|Registry|Consortium|Task Force')
ORG_NAME = re.compile(r"\b(?:[A-Z][\w&'.\-]*\s+(?:(?:of|for|and|on|the|&)\s+)*){0,6}(?:" + ORG_WORDS + r")\b"
                      r"(?:\s+(?:of|for|on)\s+(?:the\s+)?[A-Z][\w\-]*(?:\s+[A-Z][\w\-]*){0,4})?")
ACRONYM = re.compile(r'\b[A-Z]{2,6}s?\b')
NOT_ACRONYMS = frozenset('OK US UK EU AM PM TV ID DNA RNA BMI'.split())
PERSON = re.compile(r'\b(?:Dr|Prof)\.?\s+[A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+)?')
ATTRIBUTION = re.compile(r'\b(according to|said|says|explains|explained|notes|noted|adds|added|told|wrote|writes|states|'
                         r'stated|recommends|recommended|reports|reported|found|finds|advises|published in|researchers|'
                         r'study|studies|journal|guidelines?|survey)\b', re.I)
STAT = re.compile(r'\b\d+(?:[.,]\d+)?\s?(?:%|percent\b|per cent\b|mg\b|mcg\b|µg\b|g\b|kg\b|lbs?\b|pounds?\b|mmHg\b|'
                  r'mg/dL\b|mmol\b|IU\b|ml\b|mL\b|liters?\b|hours?\b|minutes?\b|days?\b|weeks?\b|months?\b|years?\b|'
                  r'times\b|people\b|adults\b|children\b|patients\b|women\b|men\b|calories\b|kcal\b|grams?\b|ounces?\b|'
                  r'cups?\b|servings?\b|steps\b|inches\b|cm\b|feet\b|points?\b|million\b|billion\b)'
                  r'|\b\d+\s+(?:in|out of)\s+\d+\b', re.I)
COMPARISON = re.compile(r'\b(than|versus|vs\.?|compared (?:with|to)|in comparison|more likely|less likely|higher risk|'
                        r'lower risk|differs? from|difference between|better than|worse than)\b', re.I)
COMPARE_SPLIT = re.compile(r'\b(?:than|versus|vs\.?|compared (?:with|to)|over)\b', re.I)
_PROMO_DEFAULT = Path(__file__).resolve().parents[2] / 'geo_skills' / 'promo_words.txt'


# ---------------------------------------------------------------- text helpers
def words(text: str) -> list[str]:
    return WORD.findall(text)


_SUFFIXES = ('ational', 'ization', 'fulness', 'ousness', 'iveness', 'ations', 'ation', 'ments', 'ment', 'ness', 'ions', 'ion',
             'ings', 'ing', 'edly', 'ies', 'ied', 'ed', 'es', 'ic', 'ly', 'y', 's')


def stem(word: str) -> str:
    """Light suffix stripping so that exhausted/exhaustion, diabetes/diabetic, pressure/pressures match."""
    w = word.lower().replace('’', "'")
    if w.endswith("'s"):
        w = w[:-2]
    for suffix in _SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            w = w[:-len(suffix)]
            break
    if w.endswith('e') and len(w) > 4:
        w = w[:-1]
    return w


def stems(text: str) -> list[str]:
    return [stem(w) for w in words(text)]


def content_stems(text: str) -> list[str]:
    """Stems of the query's key terms: stopwords and generic words removed, order kept, duplicates dropped."""
    out = []
    for w in words(text):
        lw = w.lower()
        if lw in STOPWORDS or lw in GENERIC or (len(lw) < 3 and not lw.isdigit()):
            continue
        s = stem(lw)
        if s not in out:
            out.append(s)
    return out


def _contains_phrase(seq: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return n > 0 and any(seq[i:i + n] == phrase for i in range(len(seq) - n + 1))


def numbers(text: str) -> set[str]:
    return {n.replace(',', '') for n in NUMBER.findall(text)}


def _norm(text: str) -> str:
    text = text.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    return ' '.join(text.lower().split())


def org_names(text: str) -> list[str]:
    names = [m.group(0).strip() for m in ORG_NAME.finditer(text)]
    names += [a for a in ACRONYM.findall(text) if a.rstrip('s') not in NOT_ACRONYMS]
    return [n for n in names if len(n) > 1]


def quotes(text: str) -> list[str]:
    return [a or b for a, b in QUOTE.findall(text)]


def syllables(word: str) -> int:
    w = re.sub(r'[^a-z]', '', word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    if not w.endswith('le'):
        w = re.sub(r'(?:es|ed|e)$', '', w)
    return max(1, len(re.findall(r'[aeiouy]+', w)))


def flesch_kincaid_grade(sentence: str) -> float:
    ws = words(sentence)
    if not ws:
        return 0.0
    return 0.39 * len(ws) + 11.8 * sum(syllables(w) for w in ws) / len(ws) - 15.59


def load_promo_words(path: str | Path | None = None) -> re.Pattern:
    lines = Path(path or _PROMO_DEFAULT).read_text(encoding='utf-8').splitlines()
    terms = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith('#')]
    return re.compile(r'(?<![\w-])(' + '|'.join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r')(?![\w-])', re.I)


# ---------------------------------------------------------------- context
@dataclass
class CheckContext:
    sentence: str
    source: str                 # the document text the sentence is inserted into (first ~500 words)
    title: str
    query: str
    intent: str = ''
    aliases: tuple[str, ...] = ()   # topic name and MedlinePlus "also called" names
    date: str = ''                  # document metadata date
    host: str = ''
    nli_entailment: float | None = None
    nli_threshold: float = 0.5
    promo: re.Pattern | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def grounding(self) -> str:
        return _norm(self.title + ' ' + self.source + ' ' + ' '.join(self.aliases))


def _alias_stems(ctx) -> list[list[str]]:
    return [stems(a) for a in ctx.aliases if stems(a)]


def _query_terms(ctx) -> list[str]:
    return content_stems(ctx.query)


# ---------------------------------------------------------------- general and base checks (section 4)
def one_sentence(ctx) -> bool:
    try:
        validate_sentence(ctx.sentence)
        return True
    except InvalidRewrite:
        return False


def max_words_45(ctx) -> bool:
    return len(words(ctx.sentence)) <= 45


def max_words_20(ctx) -> bool:
    return len(words(ctx.sentence)) <= 20


def nli_supported(ctx) -> bool:
    return ctx.nli_entailment is not None and ctx.nli_entailment >= ctx.nli_threshold


def core_term_in_first_12_words(ctx) -> bool:
    """The first 12 words name the query's subject: a topic name or alias, or one of the query's key terms."""
    head = stems(' '.join(words(ctx.sentence)[:12]))
    if any(_contains_phrase(head, a) for a in _alias_stems(ctx)):
        return True
    return any(t in head for t in _query_terms(ctx))


def query_term_coverage_60(ctx) -> bool:
    """At least 60% of the query's key terms appear; a topic alias in the sentence covers the query's topic words."""
    terms = _query_terms(ctx)
    if not terms:
        return True
    have = set(stems(ctx.sentence))
    covered = {t for t in terms if t in have}
    q_stems = stems(ctx.query)
    sentence_stems = stems(ctx.sentence)
    if any(_contains_phrase(sentence_stems, a) for a in _alias_stems(ctx)):
        for a in _alias_stems(ctx):
            if _contains_phrase(q_stems, a):
                covered |= set(a) & set(terms)
    return len(covered) / len(terms) >= 0.6


def max_two_per_term(ctx) -> bool:
    sentence_stems = stems(ctx.sentence)
    return all(sentence_stems.count(t) <= 2 for t in _query_terms(ctx))


def aliases_in_source_or_table(ctx) -> bool:
    """Names in the sentence (capitalised terms after the first word, and acronyms) appear in the title, the
    source or the topic's MedlinePlus "also called" names, so no condition or source name is invented."""
    grounding = ctx.grounding
    tokens = words(ctx.sentence)
    for i, tok in enumerate(tokens):
        acronym = ACRONYM.fullmatch(tok) and tok.rstrip('s') not in NOT_ACRONYMS
        capital = i > 0 and tok[:1].isupper() and tok.lower() not in STOPWORDS
        if (acronym or capital) and _norm(tok) not in grounding:
            return False
    return True


def no_leading_pronoun(ctx) -> bool:
    first = words(ctx.sentence)[:1]
    return bool(first) and first[0].lower() not in PRONOUNS


def numbers_in_source(ctx) -> bool:
    return numbers(ctx.sentence) <= numbers(ctx.title + ' ' + ctx.source + ' ' + ctx.date)


def no_promo_words(ctx) -> bool:
    return not (ctx.promo or load_promo_words()).search(ctx.sentence)


def no_label_words(ctx) -> bool:
    return not LABEL_WORDS.search(ctx.sentence)


# ---------------------------------------------------------------- skill checks (section 2, last column)
def org_in_title_or_source(ctx) -> bool:
    host = re.sub(r'[^a-z]', '', ctx.host.lower())
    for name in org_names(ctx.sentence):
        if _norm(name) in _norm(ctx.title + ' ' + ctx.source):
            return True
        squeezed = re.sub(r'[^a-z]', '', name.lower())
        if len(squeezed) >= 4 and squeezed in host:
            return True
    return False


def has_source_number(ctx) -> bool:
    """At least one number beyond those in the query or topic names (the 2 of "type 2 diabetes" is not a
    statistic), and every number in the sentence is in the source."""
    named = numbers(ctx.query + ' ' + ' '.join(ctx.aliases))
    return bool(numbers(ctx.sentence) - named) and numbers_in_source(ctx)


def source_name_in_source(ctx) -> bool:
    names = org_names(ctx.sentence) + PERSON.findall(ctx.sentence)
    grounding = _norm(ctx.title + ' ' + ctx.source)
    return any(_norm(n) in grounding for n in names)


def quote_verbatim(ctx) -> bool:
    found = quotes(ctx.sentence)
    source = _norm(ctx.source)
    return bool(found) and all(_norm(q).strip(' .,;:') in source for q in found)


def quote_single_sentence(ctx) -> bool:
    found = quotes(ctx.sentence)
    return bool(found) and all(not sentence_boundaries(q.strip().rstrip('.!?') + '.') for q in found)


def quote_not_at_start(ctx) -> bool:
    text = ctx.sentence.lstrip()
    return not text.startswith(('"', '“', "'", '‘'))


def readability_grade_le_8(ctx) -> bool:
    return flesch_kincaid_grade(ctx.sentence) <= 8


def compared_items_in_source(ctx) -> bool:
    """The sentence states a comparison and something on each side of it appears in the source."""
    parts = COMPARE_SPLIT.split(ctx.sentence, maxsplit=1)
    if len(parts) != 2:
        between = re.search(r'\bbetween\s+(.+?)\s+and\s+(.+)', ctx.sentence, re.I)
        if not between:
            return False
        parts = [between.group(1), between.group(2)]
    source = set(stems(ctx.title + ' ' + ctx.source))
    left = content_stems(' '.join(words(parts[0])[-4:]))
    right = content_stems(' '.join(words(parts[1])[:4]))
    return bool(left) and bool(right) and bool(set(left) & source) and bool(set(right) & source)


def _dates(text: str) -> set[str]:
    return set(YEAR.findall(text))


def date_in_source_or_metadata(ctx) -> bool:
    found = _dates(ctx.sentence)
    if not found and not re.search(rf'\b({MONTHS})\b', ctx.sentence, re.I):
        return False
    return found <= _dates(ctx.title + ' ' + ctx.source + ' ' + ctx.date)


CHECKS = {f.__name__: f for f in (
    one_sentence, max_words_45, max_words_20, nli_supported, core_term_in_first_12_words, query_term_coverage_60,
    max_two_per_term, aliases_in_source_or_table, no_leading_pronoun, numbers_in_source, no_promo_words,
    no_label_words, org_in_title_or_source, has_source_number, source_name_in_source, quote_verbatim,
    quote_single_sentence, quote_not_at_start, readability_grade_le_8, compared_items_in_source,
    date_in_source_or_metadata)}
FORMAT_CHECKS = ('one_sentence', 'max_words_45')
FAITHFULNESS_CHECKS = ('nli_supported',)


# ---------------------------------------------------------------- applies_if (section 2, fourth column)
def _has_org(ctx) -> bool:
    return bool(org_names(ctx.title + ' ' + ctx.source))


def _has_statistic(ctx) -> bool:
    return bool(STAT.search(ctx.source))


def _has_named_source(ctx) -> bool:
    return bool(ATTRIBUTION.search(ctx.source)) and bool(org_names(ctx.source) or PERSON.search(ctx.source))


def _has_attributed_quote(ctx) -> bool:
    for m in QUOTE.finditer(ctx.source):
        inner = m.group(1) or m.group(2)
        if len(words(inner)) >= 3:
            window = ctx.source[max(0, m.start() - 100):m.end() + 100]
            if ATTRIBUTION.search(window):
                return True
    return False


def _has_comparison(ctx) -> bool:
    return bool(COMPARISON.search(ctx.source)) or ctx.intent == 'comparison'


def _has_date(ctx) -> bool:
    return bool(ctx.date) or bool(_dates(ctx.source)) or bool(
        re.search(rf'\b({MONTHS})\s+\d{{1,2}},?\s+(?:19|20)\d{{2}}\b', ctx.source, re.I))


APPLIES = {
    'always': lambda ctx: True,
    'has_org_name': _has_org,
    'has_statistic': _has_statistic,
    'has_named_source': _has_named_source,
    'has_attributed_quote': _has_attributed_quote,
    'has_comparison_or_comparison_query': _has_comparison,
    'has_date': _has_date,
    'has_statistic_and_named_source': lambda ctx: _has_statistic(ctx) and _has_named_source(ctx),
}


def run_checks(names, ctx) -> dict[str, bool]:
    return {name: bool(CHECKS[name](ctx)) for name in names}


# ---------------------------------------------------------------- faithfulness model
class NLIJudge:
    """P(entailment) of the inserted sentence given the source, from a frozen NLI cross-encoder
    (default MoritzLaurer/deberta-v3-large-zeroshot-v2.0, 512 tokens). A 500-word passage is about 600 of its
    tokens, so the premise is split into sentence-aligned windows that fit next to the sentence (64 tokens of
    overlap) and the entailment is the maximum over the windows; nothing of the source is cut away."""

    def __init__(self, model_name='MoritzLaurer/deberta-v3-large-zeroshot-v2.0', device='auto', max_length=512,
                 batch_size=8, revision='main', cache_dir=None, local_files_only=False, threshold=0.5, backend='deberta'):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from .devices import resolve_device
        self.torch, self.threshold, self.max_length, self.batch_size = torch, threshold, max_length, batch_size
        options = dict(revision=revision, cache_dir=cache_dir, local_files_only=local_files_only, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        device = resolve_device(device)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, **options).to(device).eval()
        self.model.requires_grad_(False)
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        if 'entailment' not in labels:
            raise ValueError(f'{model_name} has no entailment label: {self.model.config.id2label}')
        self.entail = labels['entailment']
        self.metadata = dict(model_name=model_name, requested_revision=revision, device=str(self.model.device),
                             resolved_revision=getattr(self.model.config, '_commit_hash', None),
                             max_length=max_length, threshold=threshold, labels=self.model.config.id2label)

    HYPOTHESIS_TOKENS = 96   # room kept for the sentence (45 words); a longer one cuts the premise window instead
    OVERLAP_TOKENS = 64

    def windows(self, premise: str) -> list[str]:
        budget = self.max_length - self.HYPOTHESIS_TOKENS - 4
        sentences = [s for s in re.split(r'(?<=[.!?])\s+', premise.strip()) if s]
        lengths = [len(self.tokenizer(s, add_special_tokens=False)['input_ids']) for s in sentences]
        out, current, size = [], [], 0
        for sentence, n in zip(sentences, lengths):
            if current and size + n > budget:
                out.append(' '.join(s for s, _ in current))
                keep, kept = [], 0
                for s, m in reversed(current):
                    if kept + m > self.OVERLAP_TOKENS:
                        break
                    keep.insert(0, (s, m))
                    kept += m
                current, size = keep, kept
            current.append((sentence, n))
            size += n
        if current:
            out.append(' '.join(s for s, _ in current))
        return out or [premise]

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        cache, expanded, owner = {}, [], []
        for k, (premise, hypothesis) in enumerate(pairs):
            if premise not in cache:
                cache[premise] = self.windows(premise)
            for window in cache[premise]:
                expanded.append((window, hypothesis))
                owner.append(k)
        probs = []
        for i in range(0, len(expanded), self.batch_size):
            batch = expanded[i:i + self.batch_size]
            inputs = self.tokenizer([p for p, _ in batch], [h for _, h in batch], truncation='only_first',
                                    max_length=self.max_length, padding=True, return_tensors='pt').to(self.model.device)
            with self.torch.inference_mode():
                probs += self.model(**inputs).logits.float().softmax(-1)[:, self.entail].cpu().tolist()
        out = [0.0] * len(pairs)
        for k, p in zip(owner, probs):
            out[k] = max(out[k], p)
        return out


class MockNLI:
    """Offline stand-in: share of the sentence's key terms that occur in the source."""
    metadata = {'backend': 'mock'}

    def __init__(self, threshold=0.5, **_):
        self.threshold = threshold

    def entailment(self, pairs):
        result = []
        for premise, hypothesis in pairs:
            terms = content_stems(hypothesis)
            source = set(stems(premise))
            result.append(sum(t in source for t in terms) / len(terms) if terms else 1.0)
        return result


def build_nli(options: dict | None):
    options = dict(options or {})
    if options.get('backend', 'deberta') == 'mock':
        return MockNLI(**options)
    return NLIJudge(**options)


def source_head(text: str, max_words: int = 500) -> str:
    """NLI premise: the first `max_words` words of the document."""
    return ' '.join(text.split()[:max_words])


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
