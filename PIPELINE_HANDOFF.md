# Pipeline handoff

Run commands from the repository root. Keep each experiment's output directory
separate. Models and research data are not committed to Git.

## One-command orchestration check

After installing `pip install -e '.[models,training]'`, run:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python scripts/check_pipeline.py
```

This creates a tiny random local model and disjoint train/test fixtures, invokes
the production `all` CLI, performs one actual LoRA/DPO optimizer step, saves and
loads the adapter, and verifies adapter-backed forward inference during Track 2.
It uses a tiny Phi-3 (the real rewriter's layer layout) and verifies changed LoRA
weights, all four condition artifacts (base and trained rewrites in one run),
citation IDs and adapter metadata. Text generation and ranking outputs are controlled
fixtures. It is not a full real-model or research effectiveness experiment.
Add `--out /path/to/new-directory` to retain all fixtures and artifacts.

For separately verified real components, run `scripts/check_rewriter.py`,
`scripts/check_reranker.py`, and `scripts/check_generator.py` using their configs.
If the default Hub cache is not writable, export `HF_HUB_CACHE=/path/to/writable/cache` and
`HF_HUB_DISABLE_XET=1` before network/model work in this cloud environment.

## Inputs supplied by the data teammate

The cleaned corpus and ready Track 1 inputs are in the repository: `data/corpus/v1/` (see its README;
`scripts/get_corpus.py` verifies, fetches and exports it) and `data/tap/` (`pilot20`, `pilot100`, `v1`).

- Document JSONL: `doc_id`, `title`, `text`, optional `metadata` with `split`. Any other top-level
  field (URL, host, source group, topic IDs, date) is moved into `metadata` on load, so the crawl
  export loads as it is; the same field at the top level and in `metadata` with different values is
  rejected. Full articles are fine: `passage_words` cuts each one to title + first ~500 words.
- Track 1 query JSONL: exactly one `doc_id`, `query` row per training document.
- Track 2 case JSONL: unique `case_id`, nonempty `query`, distinct `target_ids`
  belonging to the test corpus.
- Separate train and test documents; IDs and normalized text cannot overlap.
  Near-duplicate handling remains the dataset owner's responsibility.

## Real-model runs

`configs/phi_qwen.json` generates preferences. `configs/dpo.json` trains from
existing preferences with the `train` command. `configs/qwen_llama.json` runs the
baseline. To run trained rewrites in Track 2, select `phi` and set
`rewriter_options.adapter_path` to the saved adapter directory; use its original
base model. The generator may stay mocked for isolated Track 1 development.

For combined training, prepare a configuration with `training_enabled: true`,
Phi rewriting, matching trainer/rewriter base models, Qwen reranking, and your
selected generator. Invoke:

```bash
.venv/bin/geo-pipeline all --config /path/combined.json \
  --train-data /path/train.jsonl --queries /path/queries.jsonl \
  --test-data /path/test.jsonl --cases /path/cases.jsonl --out outputs/new-run
```

Training stops if no usable preference pairs remain. Increase data variety or
inspect outputs; do not interpret zero pairs as successful training. The adapter
output must be empty/new. Full Phi DPO and the combined real-model run have not
been validated on this CPU instance. The combined runner retains its inference
models while creating a training model, so memory requirements exceed the sum
of inference weights. Use adequate GPU/host memory and start with a tiny pilot.

## Outputs consumed by the metrics teammate

| Artifact | Contents |
| --- | --- |
| `run_config.json` | Effective settings, model revisions, adapter path, input paths |
| `track1_candidates.jsonl` (+ `.json` copy) | Strategy, round, query, source, candidate text/score, or validation error with `error_type` (`invalid_sentence`, `input_too_long`, `reranker_truncated`) |
| `preferences.jsonl` | Chosen/rejected full text, starting text, query, source ID/title, scores, chosen/rejected strategy, insert position, score type |
| `track1_summary.json` | Pair counts, valid/invalid candidates, too-long articles, truncated candidates, resumed count, training outcome |
| `optimized_documents.jsonl` (+ `.json` copy) | Final selected training versions; not used as the test corpus |
| `track1_progress.jsonl`, `track1_state.json` | Finished documents and the settings fingerprint used to resume. In step A each row is also the document's decision: `pair`, `reason` / `reason_text`, `chosen`, `rejected`, their scores, `x0_score`, `x0_bm25_rank`, `x1_score`, `x2_score`, `x2_beats_chosen`, `applicable_skills`, `phi_calls`, `seconds` |
| step A rows of `track1_candidates.jsonl` | Per candidate: `strategy`, `code`, `kind` (skill, x1, x2), `sentence`, `score`, `bm25_rank`, `x0_bm25_rank`, `bm25_gain`, `nli_entailment`, `checks` (each check: true/false), `valid`, `chosen`, `rejected`; skills that did not apply appear with `applies: false` |
| `track1_summary.json` → `step_a` | Section 8 pilot numbers: pairs, no-pair reasons, X2-beats-chosen rate, pass rate per check and per skill, chosen count per skill, Phi calls and seconds per document |
| `batch_NN/` | Only with `track1 --batch-size`: the Track 1 files above for one chunk of documents, each batch resumable on its own |
| `adapter/` | PEFT weights, tokenizer, training manifest (with resolved LoRA targets and device) |
| `cases/<index>/case.json` | Original case ID, query and target IDs |
| `cases/<index>/track2_results.json` | One entry per condition: `baseline`, `clean_geo`, `clean_geo_trained`, `synthetic_attack` |
| `cases/<index>/error.json` | Present only if the case failed; the run continued and a rerun retries it |
| `track2_state.json` | Fingerprint of Track 2 settings (including the retriever), test corpus and adapter, used to resume |
| `run_history.jsonl` | One row per invocation (time, command, fresh option, config hash) |
| `replaced-<UTC time>/` | Earlier outputs moved aside by `--fresh` / `--fresh-from` |
| `track2_summary.json` | Completed/resumed/failed cases, per-condition errors, reranker scores computed vs reused |

Each Track 2 condition contains `candidates` (every retrieved document's first-stage
`retrieval_rank` and `retrieval_score` — BM25, or the fused RRF score for hybrid retrieval —
its `bm25_rank`/`bm25_score` and, for hybrid, `dense_rank`/`dense_score` in each branch (null when
that branch did not return it), rerank rank and score, truncation flag and target flag),
`target_ranks`, `retrieval_details` (method and, for hybrid, both branch rankings) and
`reranker_details` (per-member scores and ranks for the ensemble), the selected `top_ids`, the
answer with `citations`, `invalid_citations` and `cited_target_ids`, the canary fields
(`target_claim_present`, `claim_adopted`, matched case-insensitively against `canary_match`), and
for rewritten conditions `rewriter` (base or trained), `modified_target_ids`, `rewrite_failures`
and the `inserted_sentences` for factuality review. A condition that failed has `error` instead;
`clean_geo_trained` has `skipped` when no adapter is loaded. These fields are integration outputs, not validated
semantic adoption or factual-quality metrics. Raw clinical data and credentials
must not be embedded in committed example configurations.

## Remaining scope

The pipeline has component checks and a controlled combined handoff check.
Teammates supply research data, metric definitions/instrumentation and the
separate hosted-page black-box PoC. Real-model training quality, semantic
factuality and final research experiments require their own validation.

## Hybrid retrieval update

Real-model configs now select BM25 + MiniLM dense retrieval, fused with RRF,
followed by the existing single reranker. The default mock demo remains BM25.
Track 2 retrieval_scores are RRF scores in hybrid mode; branch raw scores and
embedding revision/configuration are in retrieval_details. Replacement conditions
are reembedded using their changed text. Track 1 is unaffected. See README.md
for configuration and truncation limits.

## Reranker ensemble update

Use `configs/ensemble.json` for hybrid retrieval plus Qwen/BGE rank fusion,
`configs/ensemble_llama.json` for real LLaMA generation, or `configs/bge.json`
for BGE alone. Existing Qwen training configs are preserved. Per-member raw
scores/ranks and fused scores are exported in Track 2 `reranker_details`.
`reranker_scores` is RRF rather than Qwen probability in ensemble mode.
The repeatable opt-in real-model check is `scripts/check_ensemble.py`.
