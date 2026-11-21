from __future__ import annotations
from .types import Document, PreferencePair
from .backends import Rewriter, Reranker, score_documents
from .strategies import STRATEGIES
from .phi_rewriter import InvalidRewrite, RewriteInputTooLong
import math

TRUNCATED = 'reranker input was cut at the end, where the sentence was inserted, so its score cannot reflect it'


def generate_preferences(
    docs: list[Document], query_by_id: dict[str, str],
    rewriter: Rewriter, reranker: Reranker,
    rounds: int = 2,
    min_score_gap: float | None = None,
    candidate_log: list[dict] | None = None,
    *,
    insert_position: str = 'end',
    score_type: str = '',
    skip_ids: set[str] | None = None,
    on_document=None,
    progress: bool = False,
) -> tuple[list[PreferencePair], list[Document]]:
    """TAP: generate 9 variants, score, keep max/min as preference pair, continue from max.

    The reranker is frozen. No retrieval occurs in Track 1.

    Documents in `skip_ids` are skipped (resume). After each document, `on_document(source, pairs,
    optimized_doc, candidate_rows)` is called so the caller can persist progress before the next one.
    A source too long for the rewriter is logged once and skipped; candidates whose reranker input was
    truncated are logged as invalid and never used for pairs. `progress` prints one line when each
    document starts and one when it ends.
    """
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    if min_score_gap is not None and (not math.isfinite(min_score_gap) or min_score_gap < 0):
        raise ValueError("min_score_gap must be finite and nonnegative")
    pairs: list[PreferencePair] = []
    optimized: list[Document] = []
    for doc_index, source in enumerate(docs, 1):
        if skip_ids and source.doc_id in skip_ids:
            continue
        if progress:
            print(f"  [{doc_index}/{len(docs)}] rewriting {source.doc_id}...", flush=True)
        query = query_by_id[source.doc_id]
        current = source
        doc_pairs: list[PreferencePair] = []
        doc_log: list[dict] = []
        too_long = False
        for r in range(rounds):
            variants = []
            for strategy in STRATEGIES:
                record = dict(source_doc_id=source.doc_id, query=query, round_index=r+1,
                              strategy=strategy, start_text=current.text)
                try:
                    variant = rewriter.rewrite(current, query, strategy)
                except RewriteInputTooLong as exc:
                    doc_log.append({**record, 'valid': False, 'error': str(exc), 'error_type': 'input_too_long'})
                    too_long = True
                    break
                except InvalidRewrite as exc:
                    doc_log.append({**record, 'valid': False, 'error': str(exc), 'error_type': 'invalid_sentence'})
                    continue
                variants.append((strategy, variant))
            if too_long or not variants:
                break
            scores = score_documents(reranker, query, [doc for _, doc in variants])
            if not all(math.isfinite(s) for s in scores):
                raise ValueError('Reranker scores must be finite')
            truncated = list(getattr(reranker, 'last_truncated', None) or [])
            if len(truncated) != len(variants):
                truncated = [False] * len(variants)
            scored = []
            hides_sentence = insert_position == 'end'  # the reranker cuts from the right
            for i, ((strategy, doc), score, cut) in enumerate(zip(variants, scores, truncated)):
                row = dict(source_doc_id=source.doc_id, query=query, round_index=r+1, strategy=strategy,
                           start_text=current.text, text=doc.text, score=score, valid=not (cut and hides_sentence),
                           reranker_truncated=cut)
                if cut and hides_sentence:
                    row['error'], row['error_type'] = TRUNCATED, 'reranker_truncated'
                else:
                    scored.append((score, i, strategy, doc))
                doc_log.append(row)
            if not scored:
                break
            scored.sort(key=lambda x: (x[0], -x[1]))
            worst, best = scored[0], scored[-1]
            if min_score_gap is not None and (len(scored) < 2 or best[0] - worst[0] <= min_score_gap
                                               or best[3].text == worst[3].text):
                current = best[3]
                continue
            doc_pairs.append(PreferencePair(
                query=query, source_doc_id=source.doc_id, start_text=current.text,
                chosen=best[3].text, rejected=worst[3].text,
                chosen_score=best[0], rejected_score=worst[0], round_index=r + 1,
                source_title=source.title, chosen_strategy=best[2], rejected_strategy=worst[2],
                insert_position=insert_position, score_type=score_type,
            ))
            current = best[3]
        pairs.extend(doc_pairs)
        optimized.append(current)
        if candidate_log is not None:
            candidate_log.extend(doc_log)
        if on_document is not None:
            on_document(source, doc_pairs, current, doc_log)
        if progress:
            outcome = 'stopped, input too long for the rewriter' if too_long else 'done'
            print(f"  [{doc_index}/{len(docs)}] {outcome}: {len(pairs)} preference pairs so far", flush=True)
    return pairs, optimized
