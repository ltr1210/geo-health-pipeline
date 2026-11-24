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
    chosen_strategy: str = ""
    rejected_strategy: str = ""
    insert_position: str = "end"
    score_type: str = ""
    source_date: str = ""   # metadata date; start-position prompts include it, so DPO sees the same prompt
    # What Phi saw besides the source, so DPO rebuilds the same prompt: "query" (the query above), or "topic": only
    # the topic name below, and query is empty. A topic pair's scores are the mean reranker score over the
    # reward questions (their ids below), which Phi never saw.
    prompt_input: str = "query"
    topic: str = ""
    reward_query_ids: tuple[str, ...] = ()
    # edit_format "title_lead" (TAP v4): chosen and rejected above are the body (lead line + start_text) and
    # source_title the original title; the two versions' titles and the question both lead lines answer are here.
    edit_format: str = "sentence"
    chosen_title: str = ""
    rejected_title: str = ""
    lead_question: str = ""

@dataclass(frozen=True)
class RankedDocument:
    doc: Document
    score: float

@dataclass
class Answer:
    text: str
    citations: list[str]
    # Source numbers the model cited that were not in the supplied context (recorded, not fatal).
    invalid_citations: list[int] = field(default_factory=list)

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
    # Reranker scores for every retrieved candidate, not only the selected top_n.
    reranker_scores: dict[str, float] = field(default_factory=dict)
    retrieval_details: dict[str, Any] = field(default_factory=dict)
    reranker_details: dict[str, Any] = field(default_factory=dict)
    # Per candidate: doc_id, retrieval_rank/score, bm25_rank/score (and dense_rank/score for hybrid),
    # rerank_rank, rerank_score, rerank_truncated, is_target.
    candidates: list[dict[str, Any]] = field(default_factory=list)
    # Per target: its ranks and scores, or None when retrieval did not return it.
    target_ranks: dict[str, Any] = field(default_factory=dict)
    cited_target_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
