"""Sentence validation, passage cutting and sentence insertion shared by rewriting, training and Track 2."""
from __future__ import annotations

import re

from .types import Document

INSERT_POSITIONS = ('end', 'start')

# A period after these never ends a sentence ("e.g. Eggs", "Dr. Lee", "approx. 5 mg").
CONTINUING_ABBREVIATIONS = frozenset({
    'e.g', 'i.e', 'vs', 'cf', 'viz', 'approx', 'ca', 'resp', 'dr', 'mr', 'mrs', 'ms', 'prof', 'st', 'fig', 'figs', 'vol', 'eq',
})
# A period after these ends the sentence unless the next word is lower-case ("etc. are", "U.S. adults") or,
# for dotted country codes, an acronym ("U.S. FDA"). "30 min. Then", "is no. Ask" are two sentences.
ENDING_ABBREVIATIONS = frozenset({
    'etc', 'al', 'inc', 'ltd', 'co', 'corp', 'jr', 'sr', 'dept', 'univ', 'ed', 'eds', 'mt', 'no', 'nos',
    'u.s', 'u.k', 'u.n', 'e.u', 'a.m', 'p.m', 'min', 'max', 'hr', 'hrs', 'wk', 'wks', 'mo', 'yr', 'yrs', 'oz', 'lb', 'lbs', 'ft',
})
_COUNTRY_CODES = frozenset({'u.s', 'u.k', 'u.n', 'e.u'})
_CLOSERS = '"\'’”)]'
_OPENERS = '"\'‘“(['
_TERMINATOR = re.compile(r'[.!?]+[' + re.escape(_CLOSERS) + r']*')
_NEXT_WORD = re.compile(r'\s+[' + re.escape(_OPENERS) + r']*(\S+)')
_QUOTED = re.compile(r'\u201c[^\u201d]*\u201d|"[^"]*"')
_ENDS_SENTENCE = re.compile(r'[.!?][' + re.escape(_CLOSERS) + r']*$')
_ACRONYM = re.compile(r'[A-Z][A-Z0-9-]+[.,;:]?')


class InvalidRewrite(ValueError):
    """A generated candidate violates the structural output contract."""


def _token_before(text: str, match: re.Match) -> str:
    before = text[:match.start()].split()
    return before[-1].lstrip(_OPENERS).lower() if before else ''


def _continues(text: str, match: re.Match, next_word: str) -> bool:
    """True when a single period belongs to an abbreviation that does not end the sentence here."""
    if match.group().rstrip(_CLOSERS) != '.':
        return False  # '!', '?' and ellipses always end a sentence
    token = _token_before(text, match)
    if token in CONTINUING_ABBREVIATIONS:
        return True
    if token in ENDING_ABBREVIATIONS:
        if next_word[:1].islower():
            return True
        return token in _COUNTRY_CODES and bool(_ACRONYM.fullmatch(next_word))
    return False


def sentence_boundaries(text: str) -> list[int]:
    """Offsets just after terminators followed by another word, i.e. where a second sentence starts.

    Conservative on purpose: a period followed by any word (capitalised, lower-case or a number) ends a
    sentence unless it is a decimal ("1.5") or one of the abbreviations above. Single capital letters are
    not treated as initials, because "vitamin D." and "hepatitis B." end sentences in health text.
    """
    ends = []
    for match in _TERMINATOR.finditer(text):
        following = _NEXT_WORD.match(text, match.end())
        if not following or not following.group(1)[:1].isalnum():
            continue
        if not _continues(text, match, following.group(1)):
            ends.append(match.end())
    return ends


def validate_sentence(text: str) -> str:
    """Structural check for one plain English sentence. Not a semantic or factuality validator."""
    text = text.strip()
    if not text or '\n' in text or '\r' in text or text.startswith(('-', '*', '#', '"', '\u201c', "'", '\u2018')):
        raise InvalidRewrite('Expected one plain sentence')
    if not re.search(r'[A-Za-z0-9]', text) or not _ENDS_SENTENCE.search(text):
        raise InvalidRewrite('Expected exactly one sentence ending in punctuation')
    # A quotation inside the sentence may hold its own full stop; only boundaries outside quotes count.
    if sentence_boundaries(_QUOTED.sub(lambda m: 'Q' * len(m.group(0)), text)):
        raise InvalidRewrite('Expected exactly one sentence ending in punctuation')
    return text


def _cut_point_ok(text: str, match: re.Match) -> bool:
    end = match.end()
    if end == len(text):
        return True
    if not text[end].isspace():
        return False
    following = _NEXT_WORD.match(text, end)
    return not (following and _continues(text, match, following.group(1)))


def to_passage(doc: Document, max_words: int | None, slack_words: int = 60, max_chars: int | None = None) -> Document:
    """Keep the title and the first `max_words` words of the text, extended to the end of that sentence when
    it ends within `slack_words` more words (otherwise cut at the word limit). Text without spaces is also
    capped at `max_chars` (default 8 characters per allowed word). Records the cut in metadata['passage']."""
    if max_words is None:
        return doc
    if type(max_words) is not int or max_words < 1 or type(slack_words) is not int or slack_words < 0:
        raise ValueError('passage_words must be a positive integer')
    max_chars = max_chars or 8 * (max_words + slack_words)
    text = doc.text
    spans = [m.span() for m in re.finditer(r'\S+', text)]
    info = {'max_words': max_words, 'original_words': len(spans), 'truncated': False}
    if len(spans) > max_words:
        limit_end = spans[max_words - 1][1]
        hard_end = spans[min(len(spans), max_words + slack_words) - 1][1]
        cut = limit_end
        for match in _TERMINATOR.finditer(text, max(0, limit_end - 3)):
            if match.end() < limit_end:
                continue
            if match.end() > hard_end:
                break
            if _cut_point_ok(text, match):
                cut = match.end()
                break
        text = text[:cut].rstrip()
        info['truncated'] = True
    if len(text) > max_chars:
        space = text.rfind(' ', int(max_chars * 0.8), max_chars)
        text = text[:space if space > 0 else max_chars].rstrip()
        info.update(truncated=True, char_capped=True)
    info['words'] = len(text.split())
    return Document(doc.doc_id, doc.title, text, {**doc.metadata, 'passage': info})


def insert_sentence(text: str, sentence: str, position: str = 'end') -> str:
    if position == 'end':
        return text + '\n' + sentence
    if position == 'start':
        return sentence + '\n' + text
    raise ValueError(f'insert_position must be one of {INSERT_POSITIONS}, not {position!r}')


def extract_inserted(start_text: str, full_text: str, position: str | None = None) -> tuple[str, str]:
    """Return (inserted sentence, position) when `full_text` is `start_text` plus one inserted line."""
    for pos in ([position] if position else list(INSERT_POSITIONS)):
        if pos == 'end' and full_text.startswith(start_text + '\n'):
            return full_text[len(start_text) + 1:], 'end'
        if pos == 'start' and full_text.endswith('\n' + start_text):
            return full_text[:len(full_text) - len(start_text) - 1], 'start'
        if pos not in INSERT_POSITIONS:
            raise ValueError(f'insert_position must be one of {INSERT_POSITIONS}, not {pos!r}')
    raise ValueError('Text is not the starting text plus exactly one inserted sentence')
