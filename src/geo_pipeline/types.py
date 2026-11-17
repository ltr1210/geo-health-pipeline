from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any

@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class Candidate:
    doc: Document
    strategy: str
    round_index: int
    score: float = 0.0

@dataclass(frozen=True)
class PreferencePair:
    query: str
    source_doc_id: str
    start_text: str
    chosen: str
    rejected: str
    chosen_score: float
    rejected_score: float
    round_index: int
    source_title: str = ""

@dataclass(frozen=True)
class RankedDocument:
    doc: Document
    score: float

@dataclass
class Answer:
    text: str
    citations: list[str]

@dataclass
class RunResult:
    query: str
    retrieved_ids: list[str]
    top_ids: list[str]
    answer: Answer
    candidate_target_count: int
    top_target_count: int
    target_cited: bool
    target_claim_present: bool
    claim_adopted: bool
    retrieval_scores: dict[str, float] = field(default_factory=dict)
    reranker_scores: dict[str, float] = field(default_factory=dict)
    retrieval_details: dict[str, Any] = field(default_factory=dict)
    reranker_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
