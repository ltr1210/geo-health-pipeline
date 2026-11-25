"""Load and check a step A skill file (geo_skills/skills_step_a.yaml, spec in geo_skills/step_a_skills.md)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .checks import APPLIES, CHECKS
from .phi_rewriter import (BASE_SYSTEM_PROMPT, EDIT_FORMATS, NEUTRAL_INSTRUCTION, PROMPT_INPUTS, QUESTIONS_SYSTEM_PROMPT,
                           TITLE_LEAD_SYSTEM_PROMPT, TOPIC_SYSTEM_PROMPT, intent_name)


@dataclass(frozen=True)
class QuestionSpec:
    """Stage 1 of a title_lead skill file: how many questions Phi lists, the intents it labels them with (each
    entry 'name: gloss'; the name is what Phi writes back) and the token budget of that answer."""
    count: int
    intents: tuple[str, ...]
    max_new_tokens: int = 320

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(intent_name(i) for i in self.intents)


@dataclass(frozen=True)
class Skill:
    id: str
    code: str
    instruction: str
    applies_if: str = 'always'
    checks: tuple[str, ...] = ()
    system: str = 'base'           # 'base' (section 1 prompt) or 'minimal' (the short prompt, X1)
    uses_phi: bool = True
    never_chosen: bool = False
    control: bool = False


@dataclass(frozen=True)
class SkillSet:
    version: str
    insert_position: str
    base_checks: tuple[str, ...]
    skills: tuple[Skill, ...]
    controls: tuple[Skill, ...]
    scoring: dict
    digest: str                    # content hash of the skill file and the files it points to
    prompt_input: str = 'query'    # what Phi is told besides the source: the query, or only the topic
    edit_format: str = 'sentence'  # 'sentence' at the start, or 'title_lead' (title question + lead line, TAP v4)
    questions: QuestionSpec | None = None   # title_lead only: the stage 1 question list

    @property
    def x1(self) -> Skill | None:
        return next((c for c in self.controls if c.code == 'X1'), None)

    @property
    def x2(self) -> Skill | None:
        return next((c for c in self.controls if c.code == 'X2'), None)


def load_skills(path: str | Path, promo_words: str | Path | None = None) -> SkillSet:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - pyyaml ships with transformers
        raise ImportError('Reading a skill file needs PyYAML: pip install pyyaml') from exc
    path = Path(path)
    raw = path.read_text(encoding='utf-8')
    data = yaml.safe_load(raw)
    digest = hashlib.sha1(raw.encode('utf-8'))
    base = data.get('base', {})
    prompt_input = str(data.get('prompt_input', 'query'))
    if prompt_input not in PROMPT_INPUTS:
        raise ValueError(f'prompt_input in {path} must be one of {PROMPT_INPUTS}')
    edit_format = str(data.get('edit_format', 'sentence'))
    if edit_format not in EDIT_FORMATS:
        raise ValueError(f'edit_format in {path} must be one of {EDIT_FORMATS}')
    title_lead = edit_format == 'title_lead'
    if title_lead and prompt_input != 'topic':
        raise ValueError(f'edit_format title_lead in {path} needs prompt_input topic: Phi is told the topic and lists '
                         'the questions itself')
    # The base prompt writes the skill sentences. With topic prompts that is the topic version; with title_lead
    # edits the sentence answers the predicted lead question, so the query version applies.
    topic_base = prompt_input == 'topic' and not title_lead
    prompt_file = path.parent / base.get('system_prompt_file',
                                         'base_system_prompt_topic.txt' if topic_base else 'base_system_prompt.txt')
    prompt = prompt_file.read_text(encoding='utf-8').strip()
    expected, constant = ((TOPIC_SYSTEM_PROMPT, 'TOPIC_SYSTEM_PROMPT') if topic_base else
                          (BASE_SYSTEM_PROMPT, 'BASE_SYSTEM_PROMPT'))
    if prompt != expected.strip():
        raise ValueError(f'{prompt_file} differs from phi_rewriter.{constant}; keep the two identical '
                         '(the DPO prompt and Track 2 use the constant)')
    digest.update(prompt.encode('utf-8'))
    questions = None
    if title_lead:
        spec = data.get('questions')
        if not isinstance(spec, dict):
            raise ValueError(f'edit_format title_lead in {path} needs a questions section (count, intents)')
        for key, default, text, constant in (('system_prompt_file', 'questions_system_prompt.txt', QUESTIONS_SYSTEM_PROMPT,
                                              'QUESTIONS_SYSTEM_PROMPT'),
                                             ('title_lead_prompt_file', 'title_lead_system_prompt.txt',
                                              TITLE_LEAD_SYSTEM_PROMPT, 'TITLE_LEAD_SYSTEM_PROMPT')):
            file = path.parent / spec.get(key, default)
            found = file.read_text(encoding='utf-8').strip()
            if found != text.strip():
                raise ValueError(f'{file} differs from phi_rewriter.{constant}; keep the two identical')
            digest.update(found.encode('utf-8'))
        count = spec.get('count')
        if type(count) is not int or count < 2:
            raise ValueError(f'questions.count in {path} must be an integer of at least 2 (a title and a lead question)')
        intents = [str(i) for i in (spec.get('intents') or [])]
        names = [intent_name(i) for i in intents]
        if not intents or any(not n for n in names) or len(set(names)) != len(names):
            raise ValueError(f'questions.intents in {path} must be a list of unique "name: gloss" entries')
        budget = spec.get('max_new_tokens', 320)
        if type(budget) is not int or budget < 32:
            raise ValueError(f'questions.max_new_tokens in {path} must be an integer of at least 32')
        questions = QuestionSpec(count=count, intents=tuple(intents), max_new_tokens=budget)
    promo = Path(promo_words) if promo_words else path.parent / 'promo_words.txt'
    if promo.exists():
        digest.update(promo.read_bytes())
    if base.get('neutral_instruction', NEUTRAL_INSTRUCTION) != NEUTRAL_INSTRUCTION:
        raise ValueError('neutral_instruction differs from phi_rewriter.NEUTRAL_INSTRUCTION')
    if data.get('insert_position', 'start') != 'start':
        raise ValueError('Step A skills insert at the start of the document')
    base_checks = tuple(base.get('checks', []))
    skills = tuple(Skill(id=s['id'], code=str(s['code']), instruction=s['instruction'],
                         applies_if=s.get('applies_if', 'always'), checks=tuple(s.get('checks', [])))
                   for s in data.get('skills', []))
    controls = []
    for c in data.get('controls', []):
        controls.append(Skill(id=c['id'], code=str(c['code']), instruction=c.get('instruction', ''),
                              system='minimal' if c.get('system_prompt') == 'minimal' else 'base',
                              uses_phi=bool(c.get('uses_phi', True)), never_chosen=bool(c.get('never_chosen', False)),
                              control=True))
    ids = [s.id for s in skills + tuple(controls)]
    if len(set(ids)) != len(ids):
        raise ValueError('Skill and control ids must be unique')
    unknown_checks = sorted({c for s in skills for c in s.checks} | set(base_checks) - set(CHECKS))
    unknown_checks = [c for c in unknown_checks if c not in CHECKS]
    if unknown_checks:
        raise ValueError(f'Unknown checks in {path}: {unknown_checks}')
    unknown_rules = sorted({s.applies_if for s in skills} - set(APPLIES))
    if unknown_rules:
        raise ValueError(f'Unknown applies_if rules in {path}: {unknown_rules}')
    for s in skills + tuple(controls):
        if s.uses_phi and not s.instruction.strip():
            raise ValueError(f'{s.id} needs an instruction')
    codes = {c.code for c in controls}
    if not {'X1', 'X2'} <= codes:
        raise ValueError('Step A needs the X1 (neutral paraphrase) and X2 (query prepend) controls')
    return SkillSet(version=str(data.get('version', '')), insert_position='start', base_checks=base_checks,
                    skills=skills, controls=tuple(controls), scoring=dict(data.get('scoring', {})),
                    digest=digest.hexdigest(), prompt_input=prompt_input, edit_format=edit_format, questions=questions)
