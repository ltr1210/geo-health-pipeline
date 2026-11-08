from __future__ import annotations
from typing import Protocol
import re
from .types import Document, Answer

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

class Phi35Rewriter:
    def rewrite(self, doc: Document, query: str, strategy: str) -> Document:
        raise NotImplementedError("Connect Phi-3.5-mini-instruct via transformers or API here")

class QwenOrBGEReranker:
    def score(self, query: str, doc: Document) -> float:
        raise NotImplementedError("Load frozen Qwen3-Reranker-0.6B or BGE-Reranker-v2-M3 here")

class LlamaAnswerGenerator:
    def generate(self, query: str, docs: list[Document]) -> Answer:
        raise NotImplementedError("Connect your chosen LLaMA checkpoint; require doc-ID citations")

class LoraDPOTrainer:
    def train(self, preference_path: str, output_dir: str) -> None:
        raise NotImplementedError("Connect PEFT/TRL DPOTrainer and save a LoRA adapter here")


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
        if role == 'reranker' and name == 'qwen':
            from .qwen_reranker import QwenReranker
            components.append(QwenReranker(**config.get('reranker_options', {})))
            continue
        if name not in registry:
            raise ValueError(f'Unsupported {role} backend: {name!r}. Currently implemented: mock')
        components.append(registry[name]())
    return tuple(components)


def score_documents(reranker: Reranker, query: str, docs: list[Document]) -> list[float]:
    """Use batching when supported, retaining compatibility with scalar adapters."""
    batch = getattr(reranker, 'score_many', None)
    scores = list(batch(query, docs)) if callable(batch) else [reranker.score(query, d) for d in docs]
    if len(scores) != len(docs):
        raise ValueError('Reranker returned the wrong number of scores')
    return scores
