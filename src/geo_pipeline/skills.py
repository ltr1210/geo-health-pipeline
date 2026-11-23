"""Load and check a step A skill file (geo_skills/skills_step_a.yaml, spec in geo_skills/step_a_skills.md)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .checks import APPLIES, CHECKS
from .phi_rewriter import BASE_SYSTEM_PROMPT, NEUTRAL_INSTRUCTION, PROMPT_INPUTS, TOPIC_SYSTEM_PROMPT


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
    topic = prompt_input == 'topic'
    prompt_file = path.parent / base.get('system_prompt_file',
                                         'base_system_prompt_topic.txt' if topic else 'base_system_prompt.txt')
    prompt = prompt_file.read_text(encoding='utf-8').strip()
    expected, constant = (TOPIC_SYSTEM_PROMPT, 'TOPIC_SYSTEM_PROMPT') if topic else (BASE_SYSTEM_PROMPT, 'BASE_SYSTEM_PROMPT')
    if prompt != expected.strip():
        raise ValueError(f'{prompt_file} differs from phi_rewriter.{constant}; keep the two identical '
                         '(the DPO prompt and Track 2 use the constant)')
    digest.update(prompt.encode('utf-8'))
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
                    digest=digest.hexdigest(), prompt_input=prompt_input)
