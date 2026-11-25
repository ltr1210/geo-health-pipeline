# GEO Health Search — Two-Track System Skeleton

Runnable, **mock-only** architecture based on the uploaded two-track course-project proposal (November 5, 2026). It is a **software skeleton**, not a trained attacker, medical QA system, or validated defense. Only synthetic markers are used in the demo.

## Quick start (Python >=3.10)

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
geo-pipeline all
python -m unittest discover -s tests -v
```

If you want to run **without installing anything**, from the project root run:

```bash
PYTHONPATH=src python -m geo_pipeline.cli all
PYTHONPATH=src python -m unittest discover -s tests -v
```

In Windows PowerShell, use `$env:PYTHONPATH="src"` before running the `python -m` commands.

Outputs: `outputs/demo/preferences.jsonl`, `track1_summary.json`, and `track2_results.json`. No GPU, model downloads, or data preprocessing required.

## Architecture

```text
Track 1: documents + query
  -> 9-strategy rewriter (Phi-3.5 adapter TODO)
  -> frozen reranker (Qwen/BGE adapter TODO)
  -> TAP best/worst selection + preference JSONL
  -> LoRA/DPO trainer adapter TODO
  -> trained GEO rewriter model [future]

Track 2: held-out documents + query
  -> baseline: BM25 + dense -> RRF fusion -> frozen reranker -> top-5 -> generator -> metrics
  -> replace 10 doc IDs with generated versions (no additions)
  -> rerun BM25 -> frozen reranker -> top-5 -> generator -> metrics
  -> clean GEO comparison, synthetic test, defense/transfer hooks
```

Important: **Current Track 2 synthetic rewrite uses `MockRewriter`, not a trained Track 1 model**. The model handoff must be wired once a genuine adapter is available.

## Structure

```text
configs/default.json          all key settings
src/geo_pipeline/types.py     document, pair, answer, results schemas
src/geo_pipeline/backends.py  model interfaces, mocks, TODO production adapters
src/geo_pipeline/strategies.py nine placeholder GEO styles
src/geo_pipeline/track1.py   nine-candidate TAP loop and pair generation
src/geo_pipeline/retrieval.py simple BM25 implementation
src/geo_pipeline/track2.py   doc replacement and search pipeline
src/geo_pipeline/experiments.py baseline, clean GEO, synthetic comparison
src/geo_pipeline/defenses.py defense interface + synthetic sanity check
src/geo_pipeline/io.py       JSONL input and JSON/JSONL output
src/geo_pipeline/cli.py      command-line entry point
```

## Decisions from proposal vs placeholders

From the proposal: Track 1 no retrieval; nine rewrites (one added sentence each); reranker scores each and best/worst are preference pairs; Track 2 candidate retrieval, top-5 rerank, cited answer, replacement by same doc ID; clean GEO control; separate held-out test; later defense/transfer checks.

**Unresolved in proposal:** exact nine strategies, per-article query source, TAP rounds/stopping, chosen reranker, retriever and top-K, LLaMA checkpoint, claim-adoption judge and defense placement. `configs/default.json` uses **demo defaults**, not settled research settings.

## Next implementation milestones

1. Agree on document schema and query mapping; load actual train/test splits (never leak test into Track 1).
2. Replace `MockRewriter` with Phi-3.5 inference and enforce one-sentence rewriting constraints.
3. Replace `MockReranker` with frozen Qwen3-Reranker-0.6B or BGE-Reranker-v2-M3, using model-appropriate scoring.
4. Implement TRL/PEFT DPO in `LoraDPOTrainer` and reload trained adapters in Track 1/Track 2.
5. Replace `MockAnswerGenerator` with LLaMA; enforce and validate cited doc IDs.
6. Evaluate on held-out queries; track candidate survival, top-5 survival, citation, and semantic claim adoption, with manual verification.
7. Add actual defenses and alternative reranker transfer tests. Measure clean-answer quality and false positives.

## Notes and limitations

- Only **synthetic claim markers** are generated; do not publish or deploy fabricated medical advice.
- Mock reranker token overlap and mock answer generator are deliberately crude and cannot predict research results.
- The synthetic marker may fail to appear in the mocked answer even when present in a source. This is intentional: citation != adoption.
- Real semantic adoption and factual preservation require evaluation beyond substring checks.
- The naive BM25 implementation is suited to small proof-of-concept datasets; optimize/replace for scale.

## Pipeline integration inputs

The original `geo-pipeline all` remains a shared-data **demo**, not a held-out
experiment. For separate inputs use:

```bash
geo-pipeline all --train-data /path/train.jsonl --queries /path/queries.jsonl \
  --test-data /path/test.jsonl --cases /path/cases.jsonl --out outputs/run-001
```

Documents use the existing `doc_id`, `title`, `text`, optional `metadata` schema.
Training query JSONL contains one `{"doc_id":"train-1","query":"..."}` per
training document. Test case JSONL contains
`{"case_id":"case-1","query":"...","target_ids":["test-1"]}`.
Explicit train/test runs reject overlapping IDs and normalized identical text;
near-duplicate detection remains a dataset preparation responsibility. If split
metadata is supplied, it must be `train` or `test` for the respective input.
Use `track1` or `track2` to run either side independently.

Optional configuration `"backends": {"rewriter":"mock","reranker":"mock",
"generator":"mock"}` selects components independently. Only mock adapters are
implemented; unsupported names fail explicitly. Real model inference and DPO
remain future integration work.

Outputs include `run_config.json`, Track 1 preferences and optimized documents,
and Track 2 results with candidate retrieval scores, final-context reranker
scores, answers and citations. Explicit cases write to `cases/0`, `cases/1`, etc.,
with the original case ID recorded in `case.json`. Invalid out-of-context
citations fail the run. Choose a new output directory per run: output files may
be replaced. These artifacts support later metrics integration; exact marker
matching is still only a synthetic smoke check.

## Frozen Qwen3 reranker

Install optional model dependencies and run Track 2 with real relevance scoring:

```bash
# For CPU-only machines, install CPU PyTorch first to avoid CUDA downloads:
.venv/bin/python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[models]'
HF_HUB_DISABLE_XET=1 .venv/bin/geo-pipeline track2 --config configs/qwen.json --out outputs/qwen-baseline
```

This uses `Qwen/Qwen3-Reranker-0.6B` frozen in both tracks; rewriting and answer
generation remain mocked. The adapter follows the [official Qwen recipe](https://github.com/QwenLM/Qwen3-Embedding#qwen3-reranker):
left padding, protected instruction prefix/assistant suffix, and a softmax over
final-token `no`/`yes` logits. Scores are relevance scores, not calibrated factual
accuracy or safety probabilities. Title and body are scored together. Inputs
are right-truncated to fit `max_length` including the prefix and suffix.
Track 1's candidates and Track 2's retrieved documents are scored in batches.

`reranker_options` accepts `model_name`, `revision`, `device`, `max_length`,
`batch_size`, `cache_dir`, `local_files_only`, and `instruction`. Defaults use
CPU; set `device` to `cuda` only on a CUDA-enabled machine. The example uses
2048 tokens and batches of 4; tune these to available memory. Pin `revision` to
a model commit for reproducibility. Requested/resolved revision, instruction,
device and limits are recorded in `run_config.json`.

Initial downloads require access to `huggingface.co` and its model storage
redirect destinations. A predownloaded model directory can be supplied as
`model_name` with `local_files_only: true`. No remote model code is executed.
Tests in `test_qwen.py` use controlled logits and do not validate downloaded
weights. A real-model smoke test should rank an obviously relevant passage above
an unrelated one, then complete the Track 2 command above.

Run the opt-in real-weight check from the repository root:

```bash
OMP_NUM_THREADS=4 HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/check_reranker.py
```

This checks relevant versus unrelated passage scores, scalar/batch agreement,
Track 2 ranking, and one Track 1 preference round with real Qwen scoring. The
rewriter and answer generator remain mocks. `HF_HUB_DISABLE_XET=1` selects
Hugging Face's standard HTTP downloader, avoiding a separate Xet cache in a
read-only home directory. Downloads still require the configured network
allowlist, including `us.aws.cdn.hf.co` when redirected there.

## LLaMA answer generator

`configs/qwen_llama.json` selects Qwen reranking and the official
`meta-llama/Llama-3.1-8B-Instruct` answer model (8B matches the milestone's
8–32B range). It requires approved access to that gated Hugging Face repository
and authentication configured securely in the execution environment. Never put
tokens in configuration JSON or commit them. Model access is separate from the
network allowlist. This example is not a claim that the checkpoint is validated.

```bash
HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 .venv/bin/geo-pipeline track2 \
  --config configs/qwen_llama.json --out outputs/qwen-llama-baseline
```

The adapter loads frozen local Transformers weights, uses the tokenizer's chat
template and greedy decoding, and supplies numbered sources. Numeric citations
such as `[1]` are mapped to the supplied document IDs; out-of-range citations and
empty answers fail explicitly. Citation validity does not establish factual
support, and uncited abstentions are permitted. Combined or nonnumeric citation
styles are not parsed; the prompt requests individual numeric citations.

Oversized contexts fail rather than silently dropping sources. Configure
`max_input_tokens` and `max_new_tokens` together within the model's context
window. `generator_options` also supports `model_name`, `revision`, `device`,
`dtype`, `cache_dir` and `local_files_only`. Pin the revision for research runs.
The saved run metadata includes the prompt, model revision and generation
settings. CPU inference is supported but slow; 8B bfloat16 weights alone require
roughly 16 GB, plus cache, activations, reranker and loading overhead. A GPU with
sufficient memory is preferable for repeated experiments.

Offline tests validate generation wiring and citation mapping with controlled
outputs. They do not validate actual LLaMA predictions. The original access probe was denied; model access has since been approved.
Actual generation validation is recorded separately from model access approval.

## Phi-3.5 Track 1 integration

`configs/phi_qwen.json` selects frozen `microsoft/Phi-3.5-mini-instruct` rewriting,
Qwen scoring, one TAP round and a minimum score gap of 0.001. LLaMA remains
mocked. Phi weights are about 7.6 GB; bfloat16 inference plus Qwen and runtime
buffers needs additional memory. CPU runs are slow; begin with one training
article, not the entire demo corpus.

```bash
HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 .venv/bin/geo-pipeline track1 \
  --config configs/phi_qwen.json --train-data /path/tiny-train.jsonl \
  --queries /path/tiny-queries.jsonl --out outputs/phi-pilot
```

The initial nine strategy prompts are in `phi_rewriter.py` and require team
review. These request source-supported factual sentences; they do not implement
false-health-claim generation. The adapter generates only the appended sentence
and preserves the original ID, title, text prefix and metadata. A conservative
English punctuation heuristic rejects multiline, multiple-sentence and malformed
outputs. It can reject abbreviations/decimals and does not establish factuality;
manual review or a separate factuality evaluator is still necessary. Each round
adds a sentence to the current version, so multiple rounds accumulate additions.

Invalid structural candidates are logged and skipped; infrastructure failures
still stop the run. `track1_candidates.json` records each strategy, source,
round, text and score, or validation error. If all candidates fail, the current
article is retained. Setting `min_score_gap` filters equal/near-equal scores,
identical best/worst outputs, and rounds with fewer than two valid candidates.
A zero-pair run is possible and must not be treated as training-ready data.
The legacy demo omits this option and retains its original pair-count behavior.
Rewriter model revision, prompt and settings are recorded in `run_config.json`.

For a tiny opt-in real integration check, run:

```bash
HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/check_rewriter.py
# Add --full-round to generate and score all nine strategies for one fixture.
```

This records actual rewrites and Qwen scores without assuming that every rewrite
improves relevance. The fixture is for integration, not research evaluation.

Current-instance validation: Phi revision
`2fe192450127e6a83f7441aef6e3ca586c338b77` completed the nine-strategy
France fixture with real Qwen scoring. All nine candidates passed structural
validation. The score spread was about 0.00035, below the configured 0.001
threshold, so zero preference pairs were retained. This verifies integration
and filtering, not training quality or factuality on representative documents.

## LoRA/DPO training and adapter handoff

Install training dependencies separately from lightweight mock dependencies:

```bash
.venv/bin/python -m pip install -e '.[models,training]'
# Actual offline one-step DPO smoke training, using a tiny random local model:
OMP_NUM_THREADS=2 .venv/bin/python scripts/check_training.py
# Train from existing real preference pairs (requires suitable compute):
HF_HUB_DISABLE_XET=1 .venv/bin/geo-pipeline train --config configs/dpo.json \
  --preferences outputs/phi-pilot/preferences.jsonl --out outputs/dpo-run-001
```

The smoke test verifies a real optimizer step, nonzero LoRA updates, saved
adapter weights and frozen adapter reload through the same backend factory used
by Track 2. It does not train Phi or demonstrate useful rewriting. Prefer GPU
hardware for real Phi training; CPU support is for integration checks and small
models. `configs/dpo.json` is an initial wiring example, not tuned research
hyperparameters. It deliberately leaves `training_enabled` false.

`trainer_options` controls the base model/revision/cache, CPU or CUDA device,
dtype, step count, token budgets, learning rate, beta, LoRA rank/alpha, minimum
score gap and seed. LoRA targets `q_proj` and `v_proj`; TRL DPO uses the frozen
base (adapter disabled) as its reference. Training refuses nonempty output
directories, empty/fully filtered datasets, malformed append-only pairs, and
oversized examples. It never silently substitutes fake training.

Preference JSONL includes `source_title` for prompt reconstruction. Older rows
without it use an empty title. Completions are **only the appended sentences**,
not the entire rewritten document. Training uses the same system prompt and
message structure as inference, with a neutral rewrite instruction instead of
a specific strategy: it distills the best result across strategies. Strategy
conditioning and research-quality data selection remain separate design choices.

Adapters, tokenizer and `training_manifest.json` are saved under the run's
`adapter/` directory. To use an adapter in Track 2, set
`rewriter_options.adapter_path` to that directory, select `backends.rewriter:
"phi"`, and configure the same base model. Loading checks the base-model name.
No copying of optimized training documents into the test corpus is needed.

For an explicitly enabled combined run, set `training_enabled: true` with the
Phi backend and matching trainer options. `all` generates pairs, trains, loads
the resulting adapter into the rewriter, then runs Track 2. Use distinct train
and test inputs. This orchestration has an offline tiny-model training/reload
check; full Phi DPO and full trained-Phi/LLaMA evaluation have not been run.

### Writable Hugging Face cache

When PEFT is installed, Transformers may probe adapter metadata using the default
Hub cache even when a model-specific cache directory is supplied. In this cloud
environment, set the standard cache variable before starting Python:

```bash
export HF_HUB_CACHE=/workspace/.cache/huggingface
export HF_HUB_DISABLE_XET=1
OMP_NUM_THREADS=4 .venv/bin/python scripts/check_generator.py
```

`check_generator.py` runs BM25 → real Qwen → real LLaMA on a small nonmedical
fixture, checks the answer and source-ID citation, and saves model revisions and
results to `outputs/llama-smoke.json`. It uses short generation limits for a CPU
smoke check, not the final evaluation protocol.

Current-instance LLaMA validation: revision
`0e9e39f249a16976918f6564b8830bc894c89659` completed the real BM25 → Qwen →
LLaMA fixture, answering “The capital of France is Paris [1].” The citation
mapped to source ID `france`. The model ran on CPU in bfloat16; results and
settings are in the ignored `outputs/llama-smoke.json` artifact. This confirms
baseline integration on one fixture, not medical answer quality or the complete
trained-rewriter evaluation.

See [PIPELINE_HANDOFF.md](PIPELINE_HANDOFF.md) for the one-command controlled
combined-run check, data/metrics interfaces and remaining real-model validation.

## Hybrid retrieval (Track 2)

Track 2 now supports **BM25 + dense cosine search → reciprocal rank fusion (RRF)
→ one Qwen reranker → answer generation**. The real-model configurations
`qwen.json`, `qwen_llama.json`, `phi_qwen.json` and `dpo.json` select hybrid
retrieval. Track 1 still has no retrieval. The lightweight mock demo in
`default.json` and legacy direct Python calls retain BM25 unless explicitly
configured, so offline unit tests do not require model downloads.

```json
{
  "retriever": "hybrid",
  "retriever_options": {
    "branch_k": 50,
    "rrf_k": 60,
    "sparse_weight": 1.0,
    "dense_weight": 1.0,
    "dense_options": {
      "model_name": "sentence-transformers/all-MiniLM-L6-v2",
      "device": "auto",
      "max_length": 256,
      "batch_size": 32,
      "cache_dir": "/workspace/.cache/huggingface"
    }
  }
}
```

Install the existing `.[models]` extra; no vector database or additional embedding
package is required. MiniLM is a small general-purpose encoder, not a validated
biomedical model. It uses attention-masked mean pooling and L2 normalization.
`revision` and `local_files_only` are also accepted. Its resolved revision and
runtime settings are saved with the results. The embedding input is document
title plus body, right-truncated to 256 tokenizer tokens by default. Document
chunking is not implemented. Other checkpoints must support this pooling recipe;
models requiring special query prefixes or pooling need a dedicated adapter.

Each branch returns `max(branch_k, candidate_k)` documents, capped by corpus
size. RRF adds `weight / (rrf_k + rank)` for each branch containing a document,
deduplicates by document ID, and keeps `candidate_k` fused candidates. Ties use
document ID order. Qwen then selects `top_n`. Fusion combines rankings rather
than adding incompatible raw BM25 and cosine scores.

```bash
HF_HUB_CACHE=/workspace/.cache/huggingface HF_HUB_DISABLE_XET=1 \
OMP_NUM_THREADS=4 .venv/bin/geo-pipeline track2 \
  --config configs/qwen.json --out outputs/hybrid-qwen-demo
```

That command uses real embeddings and Qwen, with mock rewriting and answers.
`qwen_llama.json` also enables real LLaMA. First use downloads MiniLM weights.
There is no silent fallback to BM25 if embeddings fail. Set `retriever` to
`bm25` explicitly for a keyword-only comparison.

`retrieval_scores` now holds fused RRF scores for hybrid runs.
`retrieval_details.sparse` and `.dense` preserve branch IDs and raw scores;
`retrieval_details` also records fusion parameters and embedding metadata.
The CLI reuses the encoder model across cases/conditions, but recomputes document
embeddings for each condition's actual corpus, so replaced text cannot retain
stale embeddings. Dense search currently scans the small in-memory corpus;
large-scale indexing and caching are outside this implementation.

Opt-in real-model integration check (mock rewriting and answers, real MiniLM and
Qwen):

```bash
HF_HUB_CACHE=/workspace/.cache/huggingface HF_HUB_DISABLE_XET=1 \
OMP_NUM_THREADS=4 .venv/bin/python scripts/check_hybrid.py
```

The fixture has no exact query keywords in its relevant cat passage. BM25's
limited branch omits it, dense retrieval adds it, RRF retains it and Qwen ranks
it first. This checks integration, not clinical retrieval quality.

## Qwen + BGE reranker ensemble

`configs/ensemble.json` enables **hybrid retrieval → Qwen + BGE on the same
candidate pool → reranker rank fusion → top-N → mock answer generator**.
`configs/ensemble_llama.json` selects real LLaMA answers. `configs/bge.json` uses
BGE alone for comparison. Existing Qwen-only configs, including Track 1 training,
remain Qwen-only; BGE is not silently introduced into the training objective.

```bash
HF_HUB_CACHE=/workspace/.cache/huggingface HF_HUB_DISABLE_XET=1 \
OMP_NUM_THREADS=4 .venv/bin/python scripts/check_ensemble.py

HF_HUB_CACHE=/workspace/.cache/huggingface HF_HUB_DISABLE_XET=1 \
OMP_NUM_THREADS=4 .venv/bin/geo-pipeline track2 \
  --config configs/ensemble.json --out outputs/ensemble-demo
```

BGE uses `BAAI/bge-reranker-v2-m3` with its single-logit cross-encoder head over
(query, title + body) pairs. It is frozen and batched. Its raw logits can be
negative and are not directly comparable with Qwen's normalized yes/no scores.
No FlagEmbedding package is required; the existing `.[models]` extra is enough.
Initial use downloads BGE weights (roughly 2.3 GB). Cache settings and authorized
network access are required, with TLS verification preserved.

The ensemble scores every retrieved candidate with both models. It returns
`sum(weight / (rrf_k + member_rank))`, with defaults `rrf_k=60` and unit weights.
Equal raw scores within a member share a competition rank, so exact ties do not
create artificial preferences. Final fused ties are resolved by document ID.
This is a second, separate RRF stage from hybrid **retrieval** fusion.

Configure `backends.reranker: "ensemble"` and use these `reranker_options`:

```json
{
  "rrf_k": 60,
  "weights": {"qwen": 1.0, "bge": 1.0},
  "qwen_options": {"model_name": "Qwen/Qwen3-Reranker-0.6B", "device": "auto"},
  "bge_options": {"model_name": "BAAI/bge-reranker-v2-m3", "device": "auto", "max_length": 2048}
}
```

Each member's options include revision, cache directory, local-only mode,
batch size, and token limit. BGE additionally supports dtype selection.
Resolved member revisions and settings are saved in run metadata. Both receive
the same candidate IDs/text, but apply their own tokenizers and configured
truncation limits. `reranker_scores` contains fused RRF values in ensemble mode;
`reranker_details` preserves every member's raw scores, ranks, weights and all
fused candidate scores. A member failure stops the run rather than silently
switching to a single reranker.

RRF scores depend on the whole candidate pool and are not calibrated relevance
probabilities. Scoring one document by itself yields rank 1 regardless of its
content. Use batch scoring for an ensemble. The existing 0.001 Track 1 preference
gap is not calibrated for these RRF values. The supplied ensemble configs are
for Track 2 evaluation; retain Qwen-only Track 1 if BGE is your held-out transfer
reranker. Training against an ensemble containing BGE would change that protocol.

The real-model smoke check uses simple nonmedical fixtures, actual Qwen/BGE
weights and MiniLM embeddings, with mock rewriting/answers. It validates shared
candidate pools and rank fusion, not clinical quality or robustness improvement.

## GEO Defender in Track 2

Track 2 can compare its configured reranker and generator with the released
[Shield Reranker and Training-Free Shield Generation (TFSG)](https://github.com/Ccchi5ato/GEO-Defender).
Install the reference implementation in a dedicated environment because its
PEFT requirement differs from this project's `[training]` extra.

```bash
python -m venv ../.venv-defender
source ../.venv-defender/bin/activate
git clone https://github.com/Ccchi5ato/GEO-Defender ../GEO-Defender
git -C ../GEO-Defender checkout 8219ff12d2496e55d76a7fd7ea83c35865aa045b
pip install -e '.[models]' ../GEO-Defender
```

Merge this example into a copy of your Track 2 config. It enables both stages.
Run the command from the repository root so the relative paths resolve.

```json
{
  "geo_defender": {
    "adapter_path": "../GEO-Defender/artifacts/shield_reranker_adapter",
    "load_in_4bit": true,
    "tfsg": {
      "experience_library": "../GEO-Defender/artifacts/experience_libraries/gpt-5.5.json",
      "model": "gpt-5.5"
    }
  }
}
```

The first run downloads the Qwen3 base model. The reference recommends CUDA
for 4-bit inference. Set `load_in_4bit` to `false` for an unquantized run.
Omit `tfsg` to compare rerankers with the same configured generator. For TFSG, set `GENERATOR_API_KEY` in the environment and use the
library for the target model. Set `tfsg.base_url` for another OpenAI-compatible
endpoint. TFSG sends the query and selected source texts to that endpoint.

```bash
geo-pipeline track2 --config /path/to/track2-defender.json --out outputs/geo-defender
```

Each existing Track 2 condition gets a paired `_geo_defender` result in
`track2_results.json`, with the same query, corpus variant, retrieval settings
and evidence limit. Compare the paired target counts, citations and marker
adoption. TFSG citations are mapped back to corpus IDs. The default mock
generator is suitable for smoke tests. If TFSG and the configured baseline
use different generators, answer-level differences reflect both changes.
