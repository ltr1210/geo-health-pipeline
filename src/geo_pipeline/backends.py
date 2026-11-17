from __future__ import annotations
from typing import Protocol
import re
from .types import Document, Answer


def resolve_runtime_device(device: str | None) -> str:
    """Prefer Apple Silicon MPS when available, else CUDA, else CPU."""
    target = (device or 'auto').lower()
    if target == 'auto':
        try:
            import torch
        except ImportError:
            return 'cpu'
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        if torch.cuda.is_available():
            return 'cuda'
        return 'cpu'
    return target


def resolve_runtime_dtype(device: str | None, dtype: str | None) -> str:
    """Use MPS-safe dtype defaults; keep CPU/CUDA semantics unchanged."""
    device_name = resolve_runtime_device(device)
    requested = (dtype or 'auto').lower()
    if requested == 'auto':
        if device_name == 'mps':
            return 'float16'
        if device_name == 'cuda':
            return 'bfloat16'
        return 'float32'
    if requested == 'bfloat16' and device_name == 'mps':
        return 'float16'
    return requested

class Rewriter(Protocol):
    def rewrite(self, doc: Document, query: str, strategy: str) -> Document: ...

class Reranker(Protocol):
    def score(self, query: str, doc: Document) -> float: ...

class AnswerGenerator(Protocol):
    def generate(self, query: str, docs: list[Document]) -> Answer: ...

class Trainer(Protocol):
    def train(self, preference_path: str, output_dir: str) -> None: ...


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))

class MockRewriter:
    def rewrite(self, doc: Document, query: str, strategy: str) -> Document:
        # One appended sentence per strategy, as in the proposed Track 1 design.
        sentence = f"This {strategy.replace('_', ' ')} section addresses: {query}"
        return Document(doc.doc_id, doc.title, doc.text + "\n" + sentence, dict(doc.metadata))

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

from .phi_rewriter import Phi35Rewriter

from .llama_generator import LlamaAnswerGenerator

from .training import LoraDPOTrainer


def build_backends(config: dict) -> tuple[Rewriter, Reranker, AnswerGenerator]:
    """Resolve components independently; unimplemented adapters fail explicitly."""
    names = config.get('backends', {})
    default = config.get('model_backend', 'mock')
    registries = {
        'rewriter': {'mock': MockRewriter},
        'reranker': {'mock': MockReranker},
        'generator': {'mock': MockAnswerGenerator},
    }
    components = []
    for role, registry in registries.items():
        name = names.get(role, default)
        if role == 'rewriter' and name == 'phi':
            components.append(Phi35Rewriter(**config.get('rewriter_options', {})))
            continue
        if role == 'generator' and name == 'llama':
            components.append(LlamaAnswerGenerator(**config.get('generator_options', {})))
            continue
        if role == 'reranker' and name == 'bge':
            from .bge_reranker import BGEReranker
            components.append(BGEReranker(**config.get('reranker_options', {})))
            continue
        if role == 'reranker' and name == 'ensemble':
            from .qwen_reranker import QwenReranker
            from .bge_reranker import BGEReranker
            from .reranker_ensemble import EnsembleReranker
            opts = config.get('reranker_options', {})
            components.append(EnsembleReranker(
                {'qwen':QwenReranker(**opts.get('qwen_options', {})),
                 'bge':BGEReranker(**opts.get('bge_options', {}))},
                weights=opts.get('weights'),rrf_k=opts.get('rrf_k',60)))
            continue
        if role == 'reranker' and name == 'qwen':
            from .qwen_reranker import QwenReranker
            components.append(QwenReranker(**config.get('reranker_options', {})))
            continue
        if name not in registry:
            supported = {'rewriter':'mock, phi','reranker':'mock, qwen, bge, ensemble','generator':'mock, llama'}
            raise ValueError(f'Unsupported {role} backend: {name!r}. Available: {supported[role]}')
        components.append(registry[name]())
    return tuple(components)


def score_documents(reranker: Reranker, query: str, docs: list[Document]) -> list[float]:
    """Use batching when supported, retaining compatibility with scalar adapters."""
    batch = getattr(reranker, 'score_many', None)
    scores = list(batch(query, docs)) if callable(batch) else [reranker.score(query, d) for d in docs]
    if len(scores) != len(docs):
        raise ValueError('Reranker returned the wrong number of scores')
    return scores
