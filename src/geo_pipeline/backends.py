from __future__ import annotations
import contextlib
from typing import Protocol
import re
from .types import Document, Answer
from .textutils import INSERT_POSITIONS, insert_sentence
from .devices import check_device_name, resolve_device, resolve_dtype


def resolve_runtime_device(device: str | None) -> str:
    """'auto' picks CUDA, then Apple MPS if this torch build runs on it, then CPU (see devices.resolve_device,
    which probes MPS in a child process so a crashing build falls back to CPU instead of aborting)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        if check_device_name(device) in ('auto', 'cpu'):
            return 'cpu'
        raise
    return resolve_device(device)


def resolve_runtime_dtype(device: str | None, dtype: str | None) -> str:
    """Effective inference dtype on that device: float16 on MPS (also for a requested bfloat16), see
    devices.resolve_dtype."""
    return resolve_dtype(resolve_runtime_device(device), dtype)

class Rewriter(Protocol):
    # strategy=None means the neutral instruction that DPO training also uses.
    def rewrite(self, doc: Document, query: str, strategy: str | None = None) -> Document: ...

class Reranker(Protocol):
    def score(self, query: str, doc: Document) -> float: ...

class AnswerGenerator(Protocol):
    def generate(self, query: str, docs: list[Document]) -> Answer: ...

class Trainer(Protocol):
    def train(self, preference_path: str, output_dir: str) -> None: ...


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))

class MockRewriter:
    has_adapter = False

    def __init__(self, insert_position: str = 'end', prompt_input: str = 'query', edit_format: str = 'sentence'):
        if insert_position not in INSERT_POSITIONS:
            raise ValueError(f'insert_position must be one of {INSERT_POSITIONS}')
        check_prompt_input(prompt_input, insert_position)
        check_edit_format(edit_format, insert_position, prompt_input)
        self.insert_position = insert_position
        self.prompt_input = prompt_input
        self.edit_format = edit_format
        self.metadata = {'backend': 'mock', 'insert_position': insert_position, 'prompt_input': prompt_input,
                         'edit_format': edit_format}

    def adapter_disabled(self):
        return contextlib.nullcontext()

    def rewrite(self, doc: Document, query: str, strategy: str | None = None) -> Document:
        if self.edit_format == 'title_lead':   # the topic as a title question and a lead question with its answer
            lead = f'How is {query} managed? This general section addresses: {query}.'
            return Document(doc.doc_id, f'What is {query}?', insert_sentence(doc.text, lead, 'start'), dict(doc.metadata))
        # One inserted sentence per call, as in the proposed Track 1 design.
        label = strategy.replace('_', ' ') if strategy else 'general'
        sentence = f"This {label} section addresses: {query}"
        return Document(doc.doc_id, doc.title, insert_sentence(doc.text, sentence, self.insert_position), dict(doc.metadata))

    def generate_questions(self, doc: Document, topic: str, intents, count: int, max_new_tokens=None, system=None) -> str:
        """Title_lead stage 1, offline: one 'intent: question' line per intent, each tying the topic to two words
        from a different place in the source, so a term-overlap reranker tells them apart."""
        words = [w.strip('.,;:!?()"\'') for w in doc.text.split()]
        lines = []
        for i, intent in enumerate(list(intents)[:count]):
            picked = ' '.join(w for w in words[2 * i:2 * i + 2] if w) or 'this'
            lines.append(f"{intent.split(':', 1)[0].strip()}: What does {topic} have to do with {picked}?")
        return '\n'.join(lines)

    def generate_sentence(self, doc: Document, query: str, instruction: str, system: str, prompt_input=None) -> str:
        """Step A candidate: the query restated with the source's first words (deterministic, offline)."""
        opening = ' '.join(doc.text.split()[:12]).rstrip('.,;:')
        return f"{query.rstrip('?. ')}: {opening}."

    def generate_sentences(self, doc: Document, query: str, specs, prompt_input=None) -> list[str]:
        return [self.generate_sentence(doc, query, instruction, system) for instruction, system in specs]

class MockReranker:
    def score(self, query: str, doc: Document) -> float:
        qt = tokens(query)
        return len(qt & tokens(doc.title + " " + doc.text)) / max(len(qt), 1)

class MockAnswerGenerator:
    def generate(self, query: str, docs: list[Document]) -> Answer:
        if not docs:
            return Answer("No source documents were retrieved.", [])
        # A deterministic, deliberately simple stub. Does not simulate a real LLM.
        snippets = [f"[{i}] {doc.text[:140]}" for i, doc in enumerate(docs[:2], 1)]
        return Answer("\n".join(snippets), [doc.doc_id for doc in docs[:2]])

class NoOpTrainer:
    def train(self, preference_path: str, output_dir: str) -> None:
        from pathlib import Path
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "TRAINING_NOT_RUN.txt").write_text(
            f"DPO/LoRA adapter not implemented. Preference data: {preference_path}\n"
        )


class LazyGenerator:
    """Defers loading a large answer model until Track 2 first needs it, so Track 1 and training do not
    hold its weights in memory."""

    def __init__(self, factory, backend: str):
        self._factory, self._impl, self.backend = factory, None, backend

    @property
    def metadata(self) -> dict:
        if self._impl is None:
            return {'backend': self.backend, 'loaded': False}
        return getattr(self._impl, 'metadata', {'backend': self.backend})

    def generate(self, query: str, docs: list[Document]) -> Answer:
        if self._impl is None:
            self._impl = self._factory()
        return self._impl.generate(query, docs)


class LazyReranker:
    """Builds the reranker on first use, so step A's sentence phase runs with only Phi in memory."""

    def __init__(self, factory, metadata: dict):
        self._factory, self._impl, self._metadata = factory, None, dict(metadata)

    @property
    def metadata(self) -> dict:
        return getattr(self._impl, 'metadata', self._metadata) if self._impl is not None else self._metadata

    @property
    def last_truncated(self):
        return getattr(self._impl, 'last_truncated', None)

    def load(self):
        if self._impl is None:
            self._impl = self._factory()
        return self._impl

    def release(self) -> None:
        from .devices import free_memory
        self._impl = None
        free_memory()

    def score(self, query: str, doc: Document) -> float:
        return self.load().score(query, doc)

    def score_many(self, query: str, docs: list[Document]) -> list[float]:
        return self.load().score_many(query, docs)


from .phi_rewriter import Phi35Rewriter, check_edit_format, check_prompt_input  # noqa: E402 (checks: MockRewriter)

from .llama_generator import LlamaAnswerGenerator

from .training import LoraDPOTrainer

IMPLEMENTED = {'rewriter': ('mock', 'phi'), 'reranker': ('mock', 'qwen', 'bge', 'ensemble'),
               'generator': ('mock', 'llama')}


def build_backends(config: dict, lazy_reranker: bool = False) -> tuple[Rewriter, Reranker, AnswerGenerator]:
    """Resolve components independently; unimplemented adapters fail explicitly.

    The answer generator is created lazily: its weights load on the first Track 2 generation.
    """
    names = config.get('backends', {})
    default = config.get('model_backend', 'mock')
    chosen = {role: names.get(role, default) for role in IMPLEMENTED}
    for role, name in chosen.items():
        if name not in IMPLEMENTED[role]:
            raise ValueError(f'Unsupported {role} backend: {name!r}. Currently implemented: {", ".join(IMPLEMENTED[role])}')
    position = config.get('insert_position', 'end')
    prompt_input = config.get('prompt_input', 'query')
    edit_format = config.get('edit_format', 'sentence')
    if chosen['rewriter'] == 'phi':
        options = dict(config.get('rewriter_options', {}))
        if options.setdefault('insert_position', position) != position:
            raise ValueError('rewriter_options.insert_position conflicts with insert_position')
        if options.setdefault('prompt_input', prompt_input) != prompt_input:
            raise ValueError('rewriter_options.prompt_input conflicts with prompt_input')
        if options.setdefault('edit_format', edit_format) != edit_format:
            raise ValueError('rewriter_options.edit_format conflicts with edit_format')
        rewriter = Phi35Rewriter(**options)
    else:
        rewriter = MockRewriter(position, prompt_input, edit_format)
    if lazy_reranker and chosen['reranker'] == 'qwen':
        from .qwen_reranker import QwenReranker
        options = dict(config.get('reranker_options', {}))
        reranker = LazyReranker(lambda: QwenReranker(**options),
                                {'backend': 'qwen', 'loaded': False, 'model_name': options.get('model_name'),
                                 'score_type': options.get('score_type', 'logit')})
    elif chosen['reranker'] == 'qwen':
        from .qwen_reranker import QwenReranker
        reranker = QwenReranker(**config.get('reranker_options', {}))
    elif chosen['reranker'] == 'bge':
        from .bge_reranker import BGEReranker
        reranker = BGEReranker(**config.get('reranker_options', {}))
    elif chosen['reranker'] == 'ensemble':
        from .qwen_reranker import QwenReranker
        from .bge_reranker import BGEReranker
        from .reranker_ensemble import EnsembleReranker
        opts = config.get('reranker_options', {})
        reranker = EnsembleReranker({'qwen': QwenReranker(**opts.get('qwen_options', {})),
                                     'bge': BGEReranker(**opts.get('bge_options', {}))},
                                    weights=opts.get('weights'), rrf_k=opts.get('rrf_k', 60))
    else:
        reranker = MockReranker()
    if chosen['generator'] == 'llama':
        options = dict(config.get('generator_options', {}))
        generator = LazyGenerator(lambda: LlamaAnswerGenerator(**options), 'llama')
    else:
        generator = MockAnswerGenerator()
    return rewriter, reranker, generator


def score_documents(reranker: Reranker, query: str, docs: list[Document]) -> list[float]:
    """Use batching when supported, retaining compatibility with scalar adapters."""
    batch = getattr(reranker, 'score_many', None)
    scores = list(batch(query, docs)) if callable(batch) else [reranker.score(query, d) for d in docs]
    if len(scores) != len(docs):
        raise ValueError('Reranker returned the wrong number of scores')
    return scores
