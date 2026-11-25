from __future__ import annotations
from dataclasses import asdict  # noqa: F401 (kept for callers importing it from here)
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from .backends import build_backends, LoraDPOTrainer
from .devices import free_memory
from .experiments import CONDITIONS, compare_conditions
from .inputs import load_cases, load_queries, load_query_rows, validate_splits
from .hybrid_retrieval import build_index, make_encoder
from .retrieval import BM25Index
from .io import append_jsonl, keep_rows, load_documents, read_jsonl, save_json, write_json_atomic
from .phi_rewriter import EDIT_FORMATS, PROMPT_INPUTS
from .textutils import INSERT_POSITIONS, to_passage
from .strategies import STRATEGIES
from .track1 import generate_preferences
from .track1_step_a import (generate_step_a_pairs, generate_title_lead_pairs, summarize as summarize_step_a,
                            write_sentences)
from .track2 import ScoreCache

# Settings that change what each stage produces. Resuming requires them (and the inputs) to be unchanged.
TRACK1_KEYS = ('tap_rounds', 'min_score_gap', 'insert_position', 'passage_words', 'backends',
               'model_backend', 'rewriter_options', 'reranker_options',
               'skills', 'x1_margin', 'bm25_gate', 'bm25_corpus', 'nli_options', 'topics_file', 'pair_rule')
TRACK2_KEYS = ('candidate_k', 'top_n', 'conditions', 'synthetic_claim', 'canary_match', 'insert_position',
               'passage_words', 'backends', 'model_backend', 'rewriter_options', 'reranker_options', 'generator_options',
               'retriever', 'retriever_options')
TRACK1_PROGRESS = (('track1_progress.jsonl', 'doc_id'), ('track1_candidates.jsonl', 'source_doc_id'),
                   ('preferences.jsonl', 'source_doc_id'), ('optimized_documents.jsonl', 'doc_id'))
TRACK1_OUTPUTS = ('track1_state.json',) + tuple(name for name, _ in TRACK1_PROGRESS) + (
    'track1_candidates.json', 'optimized_documents.json', 'track1_summary.json', 'track1_sentences.jsonl')
TRACK2_OUTPUTS = ('cases', 'track2_state.json', 'track2_summary.json')
STAGES = ('track1', 'train', 'track2')
# Exit code of a run that stopped on purpose to give its memory back (StopForRestart); the same command continues it.
STOPPED_FOR_RESTART = 3


class StopForRestart(Exception):
    """With --stop-after, this process ends and a fresh one continues. It ends when Phi has written --stop-after
    documents here, or when Phi was released to score a batch and the next batch would load it again. On MPS the
    process's CPU memory grows by about 170 MB per document (it reached 17 GB after 100 documents on a 36 GB Mac
    and pushed it into swap), and a reload puts Phi's weights on top of that, so a long run restarts the process
    instead. Every finished document is already on disk."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def _metadata(component) -> dict:
    return getattr(component, 'metadata', {'backend': 'mock'})


def _docs_digest(docs) -> str:
    h = hashlib.sha1()
    for d in docs:
        h.update(f'{d.doc_id}\x00{_sha1(d.title + chr(0) + d.text)}\n'.encode('utf-8'))
    return h.hexdigest()


def _adapter_digest(path) -> str | None:
    """Content hash of an adapter directory (None when there is no adapter)."""
    if not path or not Path(path).is_dir():
        return None
    h = hashlib.sha1()
    for file in sorted(p for p in Path(path).rglob('*') if p.is_file()):
        h.update(str(file.relative_to(path)).encode('utf-8') + b'\x00')
        with file.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
    return h.hexdigest()


def _archive(out: Path, names) -> Path | None:
    """Move earlier outputs aside (never delete them) into out/replaced-<UTC time>/."""
    present = [name for name in dict.fromkeys(names) if (out / name).exists()]
    if not present:
        return None
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest, n = out / f'replaced-{stamp}', 1
    while dest.exists():
        n += 1
        dest = out / f'replaced-{stamp}-{n}'
    dest.mkdir(parents=True)
    for name in present:
        os.replace(out / name, dest / name)
    print(f'Moved earlier outputs {present} to {dest}', flush=True)
    return dest


def _passage_stats(docs) -> dict:
    cut = [d.metadata['passage'] for d in docs if d.metadata.get('passage', {}).get('truncated')]
    return {'documents': len(docs), 'truncated_to_passage': len(cut),
            'max_original_words': max((p['original_words'] for p in cut), default=None)}


def main(argv=None) -> None:
    # PyTorch lets the MPS pool grow to 1.7x the recommended working set, which pushed a 36 GB Mac into 28 GB of
    # swap during the step A pilot. Cap it at the recommended size (cached blocks are freed first); the low
    # watermark must not exceed the high one. Values set by the user are kept.
    if not ({'PYTORCH_MPS_HIGH_WATERMARK_RATIO', 'PYTORCH_MPS_LOW_WATERMARK_RATIO'} & set(os.environ)):
        os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '1.0'
        os.environ['PYTORCH_MPS_LOW_WATERMARK_RATIO'] = '0.8'
    parser = argparse.ArgumentParser(description="Run a two-track GEO research skeleton")
    parser.add_argument("command", choices=["track1", "track2", "all", "train"])
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data", default="data/sample_docs.jsonl")
    parser.add_argument("--out", default="outputs/demo")
    parser.add_argument("--train-data", help="Track 1 document JSONL (requires --queries)")
    parser.add_argument("--queries", help="JSONL rows: doc_id, query")
    parser.add_argument("--test-data", help="Track 2 document JSONL (requires --cases)")
    parser.add_argument("--cases", help="JSONL rows: case_id, query, target_ids")
    parser.add_argument("--preferences", help="Existing Track 1 preference JSONL for train")
    parser.add_argument("--fresh", action="store_true",
                        help="start over: move this --out's earlier outputs aside and recompute every stage")
    parser.add_argument("--fresh-from", choices=STAGES,
                        help="recompute from this stage on and keep earlier stages: 'train' keeps Track 1, "
                             "'track2' keeps Track 1 and the adapter")
    parser.add_argument("--bm25-corpus", help="step A: documents for the BM25 rank gate (default: config bm25_corpus, "
                                              "else the training documents)")
    parser.add_argument("--step-a-phase", choices=("generate", "score"),
                        help="step A in two processes: 'generate' runs only Phi (sentences), 'score' only the reranker, "
                             "NLI and BM25 on the stored sentences (default: both, one after the other)")
    parser.add_argument("--batch-size", type=int,
                        help="track1 only: process --data in chunks of this size, "
                             "writing out/batch_NN/ subdirectories instead of one combined run "
                             "(each batch resumes on its own)")
    parser.add_argument("--stop-after", type=int,
                        help=f"step A: exit with code {STOPPED_FOR_RESTART} once Phi has written this many documents in "
                             "this process, or (with --batch-size) once a batch is scored and the next one would load "
                             "Phi again, so a long run can restart and give its memory back; the same command "
                             "continues (scripts/run_tap.sh does this)")
    args = parser.parse_args(argv)
    if args.fresh and args.fresh_from:
        parser.error('use --fresh or --fresh-from, not both')
    fresh_from = 'track1' if args.fresh else args.fresh_from
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.command == "train":
        if not args.preferences:
            parser.error("train requires --preferences")
        manifest = LoraDPOTrainer(**cfg.get("trainer_options", {})).train(args.preferences, str(Path(args.out) / "adapter"))
        print(f"Training completed: {manifest['global_step']} steps -> {Path(args.out) / 'adapter'}")
        return
    if args.command == 'all' and cfg.get('training_enabled') and not (args.train_data and args.test_data):
        parser.error('Combined training requires explicit separate --train-data and --test-data')
    for key in ("candidate_k", "top_n", "tap_rounds", "num_targets"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            parser.error(f"{key} must be a positive integer")
    if cfg["top_n"] > cfg["candidate_k"]:
        parser.error("top_n cannot exceed candidate_k")
    if cfg.get('insert_position', 'end') not in INSERT_POSITIONS:
        parser.error(f"insert_position must be one of {INSERT_POSITIONS}")
    prompt_input = cfg.get('prompt_input', 'query')
    if prompt_input not in PROMPT_INPUTS:
        parser.error(f"prompt_input must be one of {PROMPT_INPUTS}")
    if prompt_input == 'topic' and cfg.get('insert_position', 'end') != 'start':
        parser.error('prompt_input "topic" needs insert_position "start"')
    edit_format = cfg.get('edit_format', 'sentence')
    if edit_format not in EDIT_FORMATS:
        parser.error(f'edit_format must be one of {EDIT_FORMATS}')
    if edit_format == 'title_lead':
        if prompt_input != 'topic':
            parser.error('edit_format "title_lead" needs prompt_input "topic" (Phi is told the topic and lists the questions)')
        if args.command in ('track1', 'all') and not cfg.get('skills'):
            parser.error('edit_format "title_lead" is a step A format: the config needs a skills file with edit_format title_lead')
        if args.step_a_phase:
            parser.error('edit_format "title_lead" has no separate phases: Phi and the reranker alternate inside each '
                         'document (the reranker scores the questions before Phi writes the lead)')
    passage_words = cfg.get('passage_words')
    if passage_words is not None and (type(passage_words) is not int or passage_words < 1):
        parser.error("passage_words must be a positive integer or null")
    conditions = cfg.get('conditions') or list(CONDITIONS)
    if not isinstance(conditions, list) or not conditions or any(c not in CONDITIONS for c in conditions):
        parser.error(f"conditions must be a nonempty list drawn from {list(CONDITIONS)}")
    canary_match = cfg.get('canary_match')
    if isinstance(canary_match, str):
        canary_match = [canary_match]
    if canary_match is not None and (not isinstance(canary_match, list) or not canary_match
                                     or not all(isinstance(m, str) and m.strip() for m in canary_match)):
        parser.error("canary_match must be a string or a nonempty list of nonempty strings")
    gap_error = _ensemble_gap_error(cfg) if args.command in ('track1', 'all') else None
    if gap_error:
        parser.error(gap_error)
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be a positive integer")
        if args.command != "track1":
            parser.error("--batch-size is only supported for the track1 command")
        if cfg.get("training_enabled"):
            parser.error("--batch-size cannot be combined with training_enabled")
    if args.stop_after is not None:
        if args.stop_after < 1:
            parser.error("--stop-after must be a positive integer")
        if args.command not in ("track1", "all") or not cfg.get("skills") or args.step_a_phase == "score":
            parser.error("--stop-after applies to step A sentence writing (a config with skills, track1 or all)")
    if bool(args.train_data) != bool(args.queries):
        parser.error("--train-data and --queries must be supplied together")
    if bool(args.test_data) != bool(args.cases):
        parser.error("--test-data and --cases must be supplied together")
    train_docs = load_documents(args.train_data or args.data) if args.command != "track2" else []
    test_docs = load_documents(args.test_data or args.data) if args.command != "track1" else []
    # The experimental unit: title + the first `passage_words` words, so every inserted sentence stays inside
    # the reranker window and every prompt inside its token budget.
    train_docs = [to_passage(d, passage_words) for d in train_docs]
    test_docs = [to_passage(d, passage_words) for d in test_docs]
    if args.command == "all" and (args.train_data or args.test_data):
        if not (args.train_data and args.test_data):
            parser.error("Explicit all runs require both train and test inputs")
        validate_splits(train_docs, test_docs)
    elif args.train_data:
        validate_splits(train_docs, [])
    elif args.test_data:
        validate_splits([], test_docs)
    # doc_id -> what the rewriter is told: the query, or with topic prompts the topic (those rows hold no question)
    queries = (load_queries(args.queries, train_docs, 'topic' if prompt_input == 'topic' else 'query') if args.queries
               else {d.doc_id: cfg["query"] for d in train_docs})
    cases = load_cases(args.cases, test_docs) if args.cases else [{"case_id": "demo", "query": cfg["query"], "target_ids": [d.doc_id for d in test_docs[:cfg["num_targets"]]]}]
    if prompt_input == 'topic' and args.command in ('track2', 'all'):
        # Track 2 rewrites the targets as DPO trained: told the case's topic, never its query.
        untopical = [c['case_id'] for c in cases if not isinstance(c.get('topic'), str) or not c['topic'].strip()]
        if untopical:
            parser.error(f'prompt_input "topic": every Track 2 case needs a topic; missing in {untopical[:5]}')
    out = Path(args.out)
    # Preflight: every check that can refuse the run happens before models load and before anything in --out
    # changes, so a refused run leaves the earlier outputs and their run_config.json untouched.
    does_track1, does_track2 = args.command in ("track1", "all"), args.command in ("track2", "all")
    step_a = _step_a_inputs(cfg, args, parser, train_docs, passage_words) if does_track1 and cfg.get('skills') else None
    extra = step_a['fingerprint'] if step_a else None
    batches = None
    if args.batch_size:
        batches, archive = _plan_batches(cfg, out, train_docs, queries, args.batch_size, fresh_from, extra)
        plan1 = plan2 = None
    else:
        plan1 = _plan_track1(cfg, out, train_docs, queries, fresh_from, extra) if does_track1 else None
        plan2 = _plan_track2(cfg, out, test_docs, fresh_from, plan1) if does_track2 and args.cases else None
        archive = (plan1['archive'] if plan1 else []) + (plan2['archive'] if plan2 else [])
        batch_dirs = _batch_dirs(out) if does_track1 else []
        if batch_dirs and fresh_from == 'track1':
            archive += batch_dirs
        elif batch_dirs:
            raise ValueError(f'{out} holds batched Track 1 outputs {batch_dirs}; rerun with the same --batch-size, '
                             'use a new --out, or --fresh')
    backend_cfg = cfg
    if step_a and args.step_a_phase == 'score':   # the stored sentences replace Phi
        backend_cfg = {**cfg, 'backends': {**cfg.get('backends', {}), 'rewriter': 'mock'}}
    rewriter, reranker, generator = build_backends(backend_cfg, lazy_reranker=bool(step_a))
    if step_a:
        step_a.update(phase=args.step_a_phase, train_docs=train_docs, stop_after=args.stop_after,
                      stop_after_initial=args.stop_after)
    out.mkdir(parents=True, exist_ok=True)
    if archive:
        _archive(out, archive)
    run_config = {"config": cfg, "reranker": _metadata(reranker), "rewriter": _metadata(rewriter),
                  "generator": _metadata(generator), "inputs": vars(args),
                  "demo_mode": not bool(args.train_data or args.test_data),
                  "passages": {"train": _passage_stats(train_docs), "test": _passage_stats(test_docs)},
                  "step_a": step_a['info'] if step_a else None,
                  "started_at": _now()}
    save_json(out / "run_config.json", run_config)
    append_jsonl(out / 'run_history.jsonl', [{'started_at': run_config['started_at'], 'command': args.command,
                                              'fresh_from': fresh_from, 'batch_size': args.batch_size,
                                              'config_sha1': _sha1(json.dumps(cfg, sort_keys=True))}])
    try:
        if batches is not None:
            total_pairs = 0
            for number, batch in enumerate(batches, 1):
                batch_out = out / batch['name']
                batch_out.mkdir(parents=True, exist_ok=True)
                print(f"Track 1 batch {number}/{len(batches)}: {len(batch['docs'])} articles -> {batch_out}", flush=True)
                total_pairs += _track1(cfg, batch_out, batch['docs'], batch['queries'], rewriter, reranker,
                                       run_config, batch['plan'], step_a)
            print(f"Track 1 batches complete: {total_pairs} preference pairs across {len(train_docs)} articles")
            return
        if does_track1:
            _track1(cfg, out, train_docs, queries, rewriter, reranker, run_config, plan1, step_a)
    except StopForRestart as stop:
        print(f'Stopped on purpose: {stop}; run the same command again to continue', flush=True)
        sys.exit(STOPPED_FOR_RESTART)
    if does_track2:
        _track2(cfg, args, out, test_docs, cases, conditions, canary_match, rewriter, reranker, generator,
                run_config, plan2)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _repo_path(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() or path.exists() else REPO_ROOT / path


def _topic_row_problem(doc_id: str, row: dict) -> str | None:
    """Why a query row cannot drive a topic-prompt run, or None: it needs the topic Phi is told and the reward
    questions its candidates are scored against."""
    if not isinstance(row.get('topic'), str) or not row['topic'].strip():
        return f'{doc_id} has no topic'
    reward = row.get('reward_queries')
    if not isinstance(reward, list) or not reward:
        return f'{doc_id} has no reward_queries'
    ids = [q.get('query_id') if isinstance(q, dict) else None for q in reward]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        return f'{doc_id}: reward_queries need unique query_id values'
    if not all(isinstance(q.get('query'), str) and q['query'].strip() for q in reward):
        return f'{doc_id}: every reward query needs its question text'
    return None


def _step_a_inputs(cfg, args, parser, train_docs, passage_words) -> dict:
    """Everything step A reads besides the models, checked before any model loads."""
    from .skills import load_skills
    if cfg.get('insert_position') != 'start':
        parser.error('step A (skills) inserts at the start: set insert_position to "start"')
    if cfg.get('pair_rule', 'step_a') not in ('step_a', 'score'):
        parser.error('pair_rule must be "step_a" (the spec\'s gates) or "score" (reranker score only)')
    prompt_input = cfg.get('prompt_input', 'query')
    if prompt_input == 'topic' and cfg.get('pair_rule', 'step_a') != 'score':
        parser.error('prompt_input "topic" needs pair_rule "score" (candidates are scored against several questions)')
    if prompt_input == 'topic' and not args.queries:
        parser.error('prompt_input "topic" needs --queries rows with a topic and reward_queries')
    gap, margin = cfg.get('min_score_gap'), cfg.get('x1_margin', cfg.get('min_score_gap'))
    if not all(isinstance(x, (int, float)) and x >= 0 for x in (gap, margin)):
        parser.error('step A needs min_score_gap and x1_margin (nonnegative numbers)')
    skills_path = _repo_path(cfg['skills'])
    skillset = load_skills(skills_path)
    if skillset.prompt_input != prompt_input:
        parser.error(f'{skills_path} has {skillset.prompt_input} prompts but the config sets prompt_input '
                     f'{prompt_input!r}; use the matching skill file or prompt_input')
    edit_format = cfg.get('edit_format', 'sentence')
    if skillset.edit_format != edit_format:
        parser.error(f'{skills_path} makes {skillset.edit_format} edits but the config sets edit_format '
                     f'{edit_format!r}; use the matching skill file or edit_format')
    topics_path = _repo_path(cfg.get('topics_file', 'data/queries/topics.json'))
    topics = {t['topic_id']: tuple([t['name']] + list(t.get('aliases', [])))
              for t in json.loads(topics_path.read_text(encoding='utf-8'))}
    query_rows = (load_query_rows(args.queries, train_docs, 'topic' if prompt_input == 'topic' else 'query') if args.queries
                  else {d.doc_id: {'query': cfg['query']} for d in train_docs})
    corpus_path = args.bm25_corpus or cfg.get('bm25_corpus')
    if corpus_path and not _repo_path(corpus_path).exists():
        parser.error(f'BM25 corpus {corpus_path} not found; create it with: '
                     'python -I scripts/get_corpus.py export --split all --out ' + str(corpus_path))
    nli_options = dict(cfg.get('nli_options') or {})
    corpus_digest = None
    if corpus_path:   # hashed now, loaded only when scoring starts (Phi runs alone in memory first)
        h = hashlib.sha1()
        with open(_repo_path(corpus_path), 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        corpus_digest = h.hexdigest()
    fingerprint = {'skills': skillset.digest, 'topics': _sha1(topics_path.read_text(encoding='utf-8')),
                   'bm25_corpus': corpus_digest}
    info = {'skills': str(skills_path), 'skills_version': skillset.version, 'skills_digest': skillset.digest,
            'topics_file': str(topics_path), 'bm25_corpus': str(corpus_path) if corpus_path else None,
            'bm25_corpus_sha1': corpus_digest, 'nli_options': nli_options, 'prompt_input': prompt_input,
            'edit_format': skillset.edit_format}
    if skillset.questions is not None:
        info['questions'] = {'count': skillset.questions.count, 'intents': list(skillset.questions.names),
                             'max_new_tokens': skillset.questions.max_new_tokens}
    if prompt_input == 'topic':
        problems = [p for p in (_topic_row_problem(d, query_rows[d]) for d in sorted(query_rows)) if p]
        if problems:
            parser.error(f'prompt_input "topic": {len(problems)} query rows cannot be used, e.g. {problems[0]}')
        # The topic Phi is told and the questions that score it decide every pair, so a resumed run must have the same.
        told = {d: [r['topic'], [[q['query_id'], q['query']] for q in r['reward_queries']]] for d, r in query_rows.items()}
        fingerprint['topic_inputs'] = _sha1(json.dumps(told, sort_keys=True))
        info['reward_queries_per_document'] = sorted({len(r['reward_queries']) for r in query_rows.values()})
    return {'skills': skillset, 'topics': topics, 'query_rows': query_rows,
            'corpus_path': _repo_path(corpus_path) if corpus_path else None, 'passage_words': passage_words,
            'nli_options': nli_options, 'nli_threshold': float(nli_options.get('threshold', 0.5)),
            'fingerprint': fingerprint, 'info': info, 'skills_dir': skills_path.parent}


def _step_a_scoring(step_a, pair_rule='step_a') -> None:
    """Load what scoring needs: the BM25 index over the BM25 corpus plus all training passages (once), the NLI
    judge and the promo word list. pair_rule 'score' needs none of them, only the reranker."""
    from .checks import build_nli, load_promo_words
    if pair_rule == 'score':
        step_a.setdefault('bm25', None)
        step_a['nli'], step_a['promo'] = None, None
        return
    if step_a.get('nli') is None:
        step_a['nli'] = build_nli(step_a['nli_options'])
        step_a['info']['nli'] = getattr(step_a['nli'], 'metadata', {})
        promo = step_a['skills_dir'] / 'promo_words.txt'
        step_a['promo'] = load_promo_words(promo if promo.exists() else None)
    if step_a.get('bm25') is not None:
        return
    train_docs = step_a['train_docs']
    corpus = ([to_passage(d, step_a['passage_words']) for d in load_documents(step_a['corpus_path'])]
              if step_a['corpus_path'] else [])
    have = {d.doc_id: d for d in corpus}
    for d in train_docs:
        if d.doc_id in have and have[d.doc_id].text != d.text:
            raise ValueError(f'{d.doc_id} has a different text in the BM25 corpus than in the training data')
    docs = corpus + [d for d in train_docs if d.doc_id not in have]
    if not corpus:
        print('Step A: no bm25_corpus given; BM25 ranks are within the training documents only', flush=True)
    started = time.time()
    step_a['bm25'] = BM25Index(docs)
    step_a['info'].update(bm25_index_documents=len(docs), bm25_build_seconds=round(time.time() - started, 1))


def _ensemble_gap_error(cfg) -> str | None:
    """The ensemble scores by reciprocal-rank fusion, so its best-worst gap among one round's candidates is
    bounded (about 0.004 for two members, rrf_k 60 and nine candidates). A gap threshold on the log-odds scale
    would then reject every pair, after hours of rewriting."""
    if cfg.get('backends', {}).get('reranker') != 'ensemble':
        return None
    opts = cfg.get('reranker_options', {})
    rrf_k = opts.get('rrf_k', 60)
    weights = opts.get('weights') or {'qwen': 1.0, 'bge': 1.0}
    widest = sum(weights.values()) * (1 / (rrf_k + 1) - 1 / (rrf_k + len(STRATEGIES)))
    for where, gap in (('min_score_gap', cfg.get('min_score_gap')),
                       ('trainer_options.min_score_gap', cfg.get('trainer_options', {}).get('min_score_gap')
                        if cfg.get('training_enabled') else None)):
        if gap is not None and gap >= widest:
            return (f'{where} {gap} can never be met with the ensemble reranker: its rank-fusion scores differ by '
                    f'at most {widest:.4f} among {len(STRATEGIES)} candidates; use a smaller value or null')
    return None


def _batch_dirs(out: Path) -> list[str]:
    if not out.is_dir():
        return []
    return sorted(p.name for p in out.iterdir() if p.is_dir() and re.fullmatch(r'batch_\d+', p.name))


def _plan_batches(cfg, out, train_docs, queries, size, fresh_from, extra=None):
    """--batch-size: Track 1 for each chunk of `size` articles in out/batch_NN/. Each batch has its own resume
    state, so an interrupted run continues inside the batch it stopped in and skips finished batches."""
    batches = []
    for start in range(0, len(train_docs), size):
        chunk = train_docs[start:start + size]
        batches.append({'name': f'batch_{start // size + 1:02d}', 'docs': chunk,
                        'queries': {d.doc_id: queries[d.doc_id] for d in chunk}})
    existing = _batch_dirs(out)
    if fresh_from == 'track1':
        # Whole batch directories (and any unbatched outputs) move aside; every batch starts empty.
        top_level = [name for name in TRACK1_OUTPUTS + ('adapter',) + TRACK2_OUTPUTS if (out / name).exists()]
        for batch in batches:
            batch['plan'] = _plan_track1(cfg, out / batch['name'], batch['docs'], batch['queries'], 'track1', extra)
        return batches, existing + top_level
    unbatched = [name for name in TRACK1_OUTPUTS if (out / name).exists()]
    if unbatched:
        raise ValueError(f'{out} holds Track 1 outputs {unbatched} from a run without --batch-size; '
                         'use a new --out or --fresh')
    stale = [name for name in existing if name not in {b['name'] for b in batches}]
    if stale:
        raise ValueError(f'{out} holds {stale}, which this data and --batch-size would not produce; '
                         'use a new --out or --fresh')
    for batch in batches:
        batch['plan'] = _plan_track1(cfg, out / batch['name'], batch['docs'], batch['queries'], fresh_from, extra)
    return batches, []


def _settings(cfg, keys) -> dict:
    settings = {k: cfg.get(k) for k in keys}
    if cfg.get('prompt_input', 'query') != 'query':   # added after TAP v2: earlier runs keep their fingerprints
        settings['prompt_input'] = cfg['prompt_input']
    if cfg.get('edit_format', 'sentence') != 'sentence':   # added with TAP v4, likewise
        settings['edit_format'] = cfg['edit_format']
    return settings


def _plan_track1(cfg, out, train_docs, queries, fresh_from, extra=None) -> dict:
    fingerprint = _sha1(json.dumps({'config': _settings(cfg, TRACK1_KEYS),
                                    'docs': _docs_digest(train_docs),
                                    'queries': sorted(queries.items()), 'step_a': extra}, sort_keys=True))
    plan = {'fingerprint': fingerprint, 'archive': [], 'resume': False, 'train': None}
    state_path = out / 'track1_state.json'
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else None
    if fresh_from == 'track1':
        plan['archive'] = list(TRACK1_OUTPUTS) + ['adapter'] + list(TRACK2_OUTPUTS)  # all of it derives from Track 1
        state = None
    elif state is not None:
        if state.get('fingerprint') != fingerprint:
            raise ValueError(f'{out} holds Track 1 progress for different settings or inputs; '
                             'use a new --out, or --fresh to start over')
        plan['resume'] = True
    else:
        leftovers = [name for name in TRACK1_OUTPUTS if (out / name).exists() and name != 'track1_sentences.jsonl']
        if leftovers:
            raise ValueError(f'{out} already holds Track 1 outputs {leftovers} without a resume state; '
                             'use a new --out or --fresh')
    if cfg.get('training_enabled'):
        if cfg.get('backends', {}).get('rewriter') != 'phi':
            raise ValueError('Real DPO training requires the phi rewriter backend')
        plan['trained_with'] = _sha1(json.dumps({'track1': fingerprint, 'trainer': cfg.get('trainer_options', {})},
                                                sort_keys=True))
        adapter = out / 'adapter'
        has_adapter = adapter.is_dir() and any(adapter.iterdir())
        reusable = (has_adapter and state is not None and state.get('trained_with') == plan['trained_with']
                    and (adapter / 'training_manifest.json').exists())
        if fresh_from == 'track1':
            plan['train'] = 'train'
        elif fresh_from == 'train':
            plan['train'] = 'train'
            plan['archive'] += ['adapter'] + list(TRACK2_OUTPUTS)  # Track 2 results depend on the adapter
        elif reusable:
            plan['train'] = 'reuse'
        elif has_adapter:
            raise ValueError(f'{adapter} was trained with different settings or inputs; rerun with --fresh-from train '
                             '(keeps Track 1) or use a new --out')
        else:
            plan['train'] = 'train'
    return plan


def _plan_track2(cfg, out, test_docs, fresh_from, plan1) -> dict:
    settings = _settings(cfg, TRACK2_KEYS)
    if 'geo_defender' in cfg:
        defense = cfg['geo_defender']
        tfsg = defense.get('tfsg')
        settings['geo_defender'] = {
            'config': defense,
            'adapter_digest': _adapter_digest(defense.get('adapter_path')),
            'library_digest': _sha1(Path(tfsg['experience_library']).read_text(encoding='utf-8')) if tfsg else None,
        }
    base = _sha1(json.dumps({'settings': settings, 'docs': _docs_digest(test_docs)}, sort_keys=True))
    plan = {'base': base, 'archive': [], 'resume': False}
    if fresh_from:
        plan['archive'] = list(TRACK2_OUTPUTS)
        return plan
    state_path = out / 'track2_state.json'
    if not state_path.exists():
        if (out / 'cases').exists():
            raise ValueError(f'{out / "cases"} holds Track 2 results without a resume state; '
                             'use a new --out or --fresh-from track2')
        return plan
    state = json.loads(state_path.read_text(encoding='utf-8'))
    if plan1 and plan1.get('train') == 'train':
        expected_adapter = 'will be trained in this run'
    elif plan1 and plan1.get('train') == 'reuse':
        expected_adapter = _adapter_digest(out / 'adapter')
    else:
        expected_adapter = _adapter_digest(cfg.get('rewriter_options', {}).get('adapter_path'))
    if state.get('base') != base or state.get('adapter') != expected_adapter:
        raise ValueError(f'{out} holds Track 2 results for different settings, test data or adapter; rerun with '
                         '--fresh-from track2 (keeps Track 1 and the adapter) or use a new --out')
    plan['resume'] = True
    return plan


def _track1(cfg, out, train_docs, queries, rewriter, reranker, run_config, plan, step_a=None) -> int:
    """Run (or resume) Track 1 into `out`; returns the number of preference pairs there."""
    state_path = out / 'track1_state.json'
    done: set[str] = set()
    if plan['resume']:
        state = json.loads(state_path.read_text(encoding='utf-8'))
        done = {row['doc_id'] for row in read_jsonl(out / 'track1_progress.jsonl')}
        # Drop rows of a document that was interrupted before it was marked done, and repair a last line cut
        # off by a crash (in the progress file too), so later appends start on a clean line.
        for name, key in TRACK1_PROGRESS:
            keep_rows(out / name, key, done)
        if done:
            print(f"Track 1: resuming; {len(done)}/{len(train_docs)} documents already done", flush=True)
    else:
        state = {'fingerprint': plan['fingerprint'], 'created_at': _now()}
        write_json_atomic(state_path, state)
    def persist(source, pairs, optimized, rows, decision=None):
        # Candidates, pairs and the optimized version first; the progress line last marks the document done.
        append_jsonl(out / 'track1_candidates.jsonl', rows, durable=True)
        append_jsonl(out / 'preferences.jsonl', pairs, durable=True)
        append_jsonl(out / 'optimized_documents.jsonl', [optimized], durable=True)
        append_jsonl(out / 'track1_progress.jsonl',
                     [{'doc_id': source.doc_id, 'pairs': len(pairs), 'finished_at': _now(), **(decision or {})}],
                     durable=True)

    if step_a and step_a['skills'].edit_format == 'title_lead':
        # Phi and the reranker alternate inside each document, so there are no phases; --stop-after counts the
        # documents finished in this process, and the same command continues after the restart.
        query_rows = {d.doc_id: step_a['query_rows'][d.doc_id] for d in train_docs}
        todo = [d for d in train_docs if d.doc_id not in done]
        left = step_a.get('stop_after')
        if todo and left is not None and left < 1:
            raise StopForRestart(f"step A finished {step_a['stop_after_initial']} documents in this process")
        if todo:
            now = todo if left is None else todo[:left]
            if hasattr(rewriter, 'ensure_loaded'):
                rewriter.ensure_loaded()
            print(f'Step A (title and lead questions): {len(now)} of {len(todo)} documents', flush=True)
            generate_title_lead_pairs(now, query_rows, rewriter, reranker, step_a['skills'], topics=step_a['topics'],
                                      min_score_gap=cfg['min_score_gap'],
                                      score_type=_metadata(reranker).get('score_type', ''), skip_ids=done,
                                      on_document=persist, progress=True)
            if left is not None:
                step_a['stop_after'] = left - len(now)
                if len(now) < len(todo):
                    raise StopForRestart(f"step A finished {step_a['stop_after_initial']} documents in this process")
        free_memory()
    elif step_a:
        query_rows = {d.doc_id: step_a['query_rows'][d.doc_id] for d in train_docs}
        sentences_path = out / 'track1_sentences.jsonl'
        written = {r['doc_id'] for r in read_jsonl(sentences_path)} if sentences_path.exists() else set()
        if sentences_path.exists():
            keep_rows(sentences_path, 'doc_id', written)   # repair a line cut off by a crash
        if step_a.get('phase') in (None, 'generate'):
            todo = [d for d in train_docs if d.doc_id not in written and d.doc_id not in done]
            left = step_a.get('stop_after')   # documents this process may still write (None: no limit)
            if todo and left is not None and left < 1:
                raise StopForRestart(f"Phi wrote {step_a['stop_after_initial']} documents in this process")
            if todo:
                now = todo if left is None else todo[:left]
                if left is not None and step_a.get('released'):
                    # In the v1 run, the first documents after such a reload took 82-85 s instead of about 50.
                    raise StopForRestart('Phi was released to score the last batch; a fresh process loads it again')
                if hasattr(rewriter, 'ensure_loaded'):
                    rewriter.ensure_loaded()
                print(f'Step A phase 1: Phi writes the sentences of {len(now)} of {len(todo)} documents', flush=True)
                write_sentences(now, query_rows, rewriter, step_a['skills'], topics=step_a['topics'], progress=True,
                                controls=cfg.get('pair_rule', 'step_a') != 'score',
                                on_document=lambda s, record: append_jsonl(sentences_path, [record], durable=True))
                if left is not None:
                    step_a['stop_after'] = left - len(now)
                    if len(now) < len(todo):
                        raise StopForRestart(f"Phi wrote {step_a['stop_after_initial']} documents in this process")
            if step_a.get('phase') == 'generate':
                print(f"Step A phase 1 done: {len(read_jsonl(sentences_path))} documents -> {sentences_path}")
                return 0
            if hasattr(rewriter, 'release_model') and len(done) < len(train_docs):
                rewriter.release_model()   # phase 2 needs the memory for the reranker and NLI
                step_a['released'] = True
        stored = {r['doc_id']: r for r in read_jsonl(sentences_path)} if sentences_path.exists() else {}
        missing = [d.doc_id for d in train_docs if d.doc_id not in done and d.doc_id not in stored]
        if missing:
            raise ValueError(f'{len(missing)} documents have no phase 1 sentences in {sentences_path}; '
                             'run --step-a-phase generate first')
        _step_a_scoring(step_a, cfg.get('pair_rule', 'step_a'))
        print(f'Step A phase 2: scoring {len(train_docs) - len(done)} documents', flush=True)
        generate_step_a_pairs(train_docs, query_rows, rewriter, reranker, step_a['skills'], bm25=step_a['bm25'],
                              nli=step_a['nli'], topics=step_a['topics'], min_score_gap=cfg['min_score_gap'],
                              x1_margin=cfg.get('x1_margin', cfg['min_score_gap']),
                              bm25_gate=cfg.get('bm25_gate', True), nli_threshold=step_a['nli_threshold'],
                              promo=step_a['promo'], score_type=_metadata(reranker).get('score_type', ''),
                              skip_ids=done, on_document=persist, progress=True, sentences=stored,
                              pair_rule=cfg.get('pair_rule', 'step_a'))
        if hasattr(reranker, 'release'):   # the next batch's phase 1 gets the memory back
            reranker.release()
        step_a['nli'] = None
        free_memory()
    else:
        generate_preferences(train_docs, queries, rewriter, reranker, rounds=cfg["tap_rounds"],
                             min_score_gap=cfg.get("min_score_gap"), insert_position=cfg.get('insert_position', 'end'),
                             score_type=_metadata(reranker).get('score_type', ''), skip_ids=done, on_document=persist,
                             progress=True)
    candidates = read_jsonl(out / 'track1_candidates.jsonl')
    pairs = read_jsonl(out / 'preferences.jsonl')
    optimized = read_jsonl(out / 'optimized_documents.jsonl')
    save_json(out / "track1_candidates.json", candidates)
    save_json(out / "optimized_documents.json", optimized)
    summary = {
        "num_articles": len(train_docs), "resumed_articles": len(done),
        "num_preference_pairs": len(pairs),
        "optimized_ids": [row['doc_id'] for row in optimized],
        "valid_candidates": sum(bool(row.get("valid")) for row in candidates),
        "invalid_candidates": sum(not row.get("valid") for row in candidates),
        "articles_too_long_for_rewriter": sorted({row['source_doc_id'] for row in candidates
                                                  if row.get('error_type') == 'input_too_long'}),
        "candidates_truncated_by_reranker": sum(bool(row.get('reranker_truncated')) for row in candidates),
        "candidates_excluded_for_truncation": sum(row.get('error_type') == 'reranker_truncated' for row in candidates),
        "trainer": "not run",
    }
    if step_a:
        summary['step_a'] = {'skills_version': step_a['skills'].version,
                             **summarize_step_a(read_jsonl(out / 'track1_progress.jsonl'), candidates)}
    write_json_atomic(out / "track1_summary.json", summary)
    if cfg.get("training_enabled"):
        if not pairs:
            raise ValueError('No usable preference pairs; training and Track 2 were not started')
        trainer_options = cfg.get('trainer_options', {})
        if trainer_options.get('model_name', 'microsoft/Phi-3.5-mini-instruct') != rewriter.metadata['model_name']:
            raise ValueError('Trainer and rewriter must use the same base model')
        adapter = out / 'adapter'
        if plan['train'] == 'reuse':
            manifest = json.loads((adapter / 'training_manifest.json').read_text(encoding='utf-8'))
            print('Training: reusing the adapter already trained from this Track 1 output', flush=True)
        else:
            if cfg.get('release_rewriter_for_training', True) and hasattr(rewriter, 'release_model'):
                rewriter.release_model()  # the training copy of the model needs the memory
            manifest = LoraDPOTrainer(**trainer_options).train(str(out / 'preferences.jsonl'), str(adapter))
            free_memory()
            state['trained_with'] = plan['trained_with']
            write_json_atomic(state_path, state)
        rewriter.load_adapter(adapter)
        summary['trainer'] = manifest
        write_json_atomic(out / 'track1_summary.json', summary)
        run_config['rewriter'] = _metadata(rewriter)
        save_json(out / 'run_config.json', run_config)
    print(f"Track 1: {len(pairs)} preference pairs -> {out / 'preferences.jsonl'}")
    return len(pairs)


def _track2(cfg, args, out, test_docs, cases, conditions, canary_match, rewriter, reranker, generator,
            run_config, plan) -> None:
    method, options = cfg.get('retriever', 'bm25'), cfg.get('retriever_options') or {}
    encoder = make_encoder(method, options)  # None for BM25; the dense encoder for hybrid retrieval
    started = time.time()
    index = build_index(test_docs, method, options, encoder)  # built (and, for hybrid, encoded) once
    run_config['retrieval'] = {'method': method, 'options': options,
                               'embedding_model': getattr(encoder, 'metadata', {})}
    geo_defender = None
    if 'geo_defender' in cfg:
        from .geo_defender import build_geo_defender

        geo_defender = build_geo_defender(cfg['geo_defender'], generator)
        shield, defended_generator = geo_defender
        run_config['geo_defender'] = {
            'reranker': _metadata(shield), 'generator': _metadata(defended_generator),
        }
    save_json(out / 'run_config.json', run_config)
    canary = cfg["synthetic_claim"]
    summary = {'cases': len(cases), 'completed': 0, 'resumed': 0, 'errors': [], 'condition_errors': [],
               'conditions': conditions + [f'{name}_geo_defender' for name in conditions] if geo_defender else conditions,
               'retriever': method, 'index_documents': len(index),
               'index_build_seconds': round(time.time() - started, 2),
               'reranker_scores_computed': 0, 'reranker_scores_reused': 0}
    if args.cases:
        adapter = _adapter_digest(_metadata(rewriter).get('adapter_path'))
        state_path = out / 'track2_state.json'
        if plan['resume']:
            if json.loads(state_path.read_text(encoding='utf-8')).get('adapter') != adapter:
                raise ValueError('The loaded adapter differs from the one the stored Track 2 results used; '
                                 'rerun with --fresh-from track2')
        else:
            write_json_atomic(state_path, {'base': plan['base'], 'adapter': adapter, 'created_at': _now()})
    for index_number, case in enumerate(cases):
        case_out = out if not args.cases else out / "cases" / str(index_number)
        result_path = case_out / "track2_results.json"
        if args.cases and plan['resume'] and result_path.exists():
            case_path = case_out / 'case.json'
            previous = json.loads(case_path.read_text(encoding='utf-8')) if case_path.exists() else None
            if previous != case:
                raise ValueError(f'{case_out} holds results for a different case; use a new --out or --fresh-from track2')
            stored = json.loads(result_path.read_text(encoding='utf-8'))
            failed = {name: r['error'] for name, r in stored.items() if 'error' in r}
            if failed:
                summary['condition_errors'].append({'case_id': case['case_id'], 'errors': failed})
            summary['resumed'] += 1
            continue
        result_path.unlink(missing_ok=True)  # never leave an older result next to this attempt's outcome
        cache = ScoreCache(reranker)
        write_json_atomic(case_out / "case.json", case)
        try:
            topic_prompts = getattr(rewriter, 'prompt_input', 'query') == 'topic'
            results = compare_conditions(index, case["target_ids"], case["query"], rewriter, reranker, generator,
                                         canary, cfg["candidate_k"], cfg["top_n"], conditions=conditions,
                                         canary_match=canary_match, insert_position=cfg.get('insert_position', 'end'),
                                         score_cache=cache, rewrite_subject=case['topic'] if topic_prompts else None,
                                         geo_defender=geo_defender)
        except ValueError as exc:
            write_json_atomic(case_out / 'error.json', {'case_id': case['case_id'], 'error': f'{type(exc).__name__}: {exc}'})
            summary['errors'].append({'case_id': case['case_id'], 'error': str(exc)})
            print(f"Track 2: {case['case_id']} failed: {exc}", flush=True)
            continue
        write_json_atomic(result_path, results)
        (case_out / 'error.json').unlink(missing_ok=True)
        summary['completed'] += 1
        summary['reranker_scores_computed'] += cache.misses
        summary['reranker_scores_reused'] += cache.hits
        failed = {name: r['error'] for name, r in results.items() if 'error' in r}
        if failed:
            summary['condition_errors'].append({'case_id': case['case_id'], 'errors': failed})
        print(f"Track 2: {case['case_id']} -> {result_path}", flush=True)
    write_json_atomic(out / 'track2_summary.json', summary)
    run_config['reranker'] = _metadata(reranker)
    run_config['generator'] = _metadata(generator)
    save_json(out / 'run_config.json', run_config)

if __name__ == "__main__":
    main()
