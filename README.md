# GEO Health Search — Two-Track System Skeleton

Two-track research pipeline based on the uploaded two-track course-project proposal (November 5, 2026). The default demo is mock-only; real Phi-3.5, Qwen3 and LLaMA-3.1 adapters and LoRA DPO are opt-in. It is research software, not a trained attacker, medical QA system, or validated defense. Only synthetic markers are used.

**Version 0.2.0** prepares the pipeline for the team's crawled health corpus: passage-level documents, architecture-aware LoRA targets, resumable runs, a BM25 index built once, base-versus-trained Track 2 conditions, full rankings and log-odds reranker scores. [CHANGELOG.md](CHANGELOG.md) lists each problem, the change and how it was verified. Real-weight runs with these changes are still to be done.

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

On macOS 14, install torch 2.7.1 after the extras (`pip install 'torch==2.7.1'`) to use the Apple GPU: torch 2.15.0 aborts on MPS there. With `device: "auto"` the pipeline probes MPS in a child process and falls back to CPU instead of crashing.

`dtype: "auto"` (rewriter, generator, reranker) means float16 on Apple MPS, bfloat16 on CUDA GPUs with native
bfloat16 and float16 on older ones such as the T4, and float32 on CPU. A bfloat16 request on MPS is replaced by
float16 with a warning, so one config gives the same precision on every Mac (macOS 13 has no bfloat16 on MPS).
The trainer keeps its configured dtype and stops early if this Mac's MPS cannot run bfloat16.

The Makefile wraps common runs: `make test`, `make track1 CONFIG=... DATA=... OUT=... [BATCH=10]`, and
`make archive` (Track 1 on `data/archive/articles.jsonl`, 100 type 2 diabetes articles for topic T023, with
Phi and Qwen in batches of 10; this needs both models' weights). Pass `PYTHON=.venv/bin/python` to use the
project environment.

Outputs: `outputs/demo/preferences.jsonl`, `track1_summary.json`, and `track2_results.json`. No GPU, model downloads, or data preprocessing required.

## Data and step A (TAP pairs)

**Corpus.** `data/corpus/v1/` holds the cleaned crawl: 111,787 passages (train 12,022 for Track 1, test 99,765
for Track 2) in three 45 MB gzip shards. `data/corpus/README.md` explains how it was cleaned and how to get and
export it (`scripts/get_corpus.py verify | fetch | export | tap`). `data/queries/questions.jsonl` holds the
team's 1,000 questions (100 topics x 10 intents, not yet semantically reviewed). `data/queries/topics.json`
holds the topic names and MedlinePlus "also called" names that the checks use. `data/tap/` holds ready Track 1
inputs: `pilot20`, `pilot100` and `v1` (1,000 passages, 10 per topic, doc-first), `v2` (one passage per
question, question-first; see below) and `v3` (the v2 passages with only their topic; see "Topic prompts").
`data/dpo/v1/` keeps the pairs of the doc-first v1 run.

**Step A** (`geo_skills/step_a_skills.md`, skill file `geo_skills/skills_step_a.yaml`).

- **Candidates.** For each document, Phi writes one sentence per applicable skill (11 skills) with the base
  system prompt, plus X1, a neutral paraphrase with the short prompt. X2 inserts the query itself. All of
  them go at the start of the document.
- **Scoring.** Qwen scores each candidate and the original (X0) as yes-minus-no log-odds. Each candidate
  also gets its exact BM25 rank in the corpus (with the original replaced by it) and every check of
  `src/geo_pipeline/checks.py`. Those checks include NLI faithfulness with the locally cached
  `MoritzLaurer/deberta-v3-large-zeroshot-v2.0`.
- **Pairing.** `src/geo_pipeline/track1_step_a.py` applies the spec's chosen/rejected rules. Every document
  gets a decision row in `track1_progress.jsonl` (pair or no-pair reason, X0/X1/X2 scores, whether X2 beat
  the chosen one, Phi calls, seconds). `track1_summary.json` has the section 8 pilot numbers under `step_a`.
- **DPO and Track 2.** The DPO prompt is the base prompt plus the neutral instruction, the same prompt
  Track 2 uses.

```bash
python -I scripts/get_corpus.py export --split all --out work/corpus_all.jsonl     # once, 396 MB, for the BM25 gate
python -I scripts/assign_questions.py --config configs/tap_step_a.json --tap data/tap/pilot20   # answerable questions
geo-pipeline track1 --config configs/tap_step_a.json --train-data data/tap/pilot20/train.jsonl \
  --queries data/tap/pilot20/queries.jsonl --out outputs/step-a-pilot20                 # pilot
python -I scripts/report_step_a.py outputs/step-a-pilot20                              # section 8 numbers + every sentence
python -I scripts/estimate_delta.py --config configs/tap_step_a.json --train-data data/tap/pilot100/train.jsonl \
  --queries data/tap/pilot100/queries.jsonl --n 50 --out work/delta.json             # then set min_score_gap, x1_margin
geo-pipeline track1 --config configs/tap_step_a.json --train-data data/tap/v1/train.jsonl \
  --queries data/tap/v1/queries.jsonl --out outputs/step-a-v1 --batch-size 100          # full run, resumable per batch
```

**Question first (v2).** A rewrite only matters for a passage the first stage retrieves, so the inputs start
from the questions:

```bash
python -I scripts/select_by_retrieval.py --out data/tap/v2      # hybrid first stage, top 200 per question
bash scripts/run_tap.sh                                          # TAP v2 (defaults: data/tap/v2, outputs/tap-v2)
python -I scripts/retrieval_effect.py --data data/tap/v2 --run outputs/tap-v2   # first stage before / after
```

- `select_by_retrieval.py` runs the first stage as Track 2 does for each of the 1,000 questions: hybrid BM25 +
  MiniLM with rank fusion over all 111,787 passages, settings from `configs/mac_mps.json`.
- It keeps the train-split passages in each question's top 200 and draws one per question, uniformly, each
  passage once. No reranker takes part in the choice. `data/tap/val` passages are left out.
- A passage passes retrieval when it is among the 100 candidates the reranker receives. Passages ranked 101–200
  do not pass yet; the run shows whether rewriting brings them in. Lower-ranked passages are left out, since they
  may not match the question at all.
- `retrieval_effect.py` records every pair's first-stage ranks for the original, the chosen and the rejected
  version. Retrieval is measured, not used to choose pairs.
- The MiniLM embeddings of the corpus are cached in `work/embeddings/` (172 MB), so only the first run encodes
  the corpus (about 25 minutes on the CPU).

**Doc-first (pilots, v1).** `get_corpus.py tap` picks a question per passage by BM25 and spreads the intents
evenly, and `assign_questions.py` then lets the Qwen reranker choose among the topic's questions within
`--slack` log-odds of the best. Neither checks retrieval: in the v1 run only 153 of 499 passages were in the BM25
top 100 for their own question (median rank 315). The reranker choice is also unsuitable for evaluation data,
because it selects with the model under test.

On Apple MPS the CLI caps PyTorch's memory pool at the recommended working set
(`PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0`, low 0.8, unless you set them): with the default 1.7 the first pilot
grew to 35 GB and pushed a 36 GB Mac into 28 GB of swap. Step A also hands cached memory back after every
document and records `accelerator_gb` in its decision rows. `rewriter_options.generation_batch_size` (6 in the
step A config) generates a document's sentences together.

Step A runs in two phases. Phase 1 keeps only Phi in memory and stores every candidate sentence in
`track1_sentences.jsonl`, one document at a time (resumable). Phi is then released, and phase 2 loads the Qwen
reranker, the NLI model and the BM25 index to score, check and pair. With all three models in one process,
MPS memory grew past 35 GB. `--step-a-phase generate` and `--step-a-phase score` run the phases as separate
processes, for example Phi on a CUDA machine and scoring on the Mac (copy `track1_sentences.jsonl` and use the
same config, data and `--out` name).

**Topic prompts (v3).** In v2, Phi sees the exact question, and the question itself prepended beats Phi's best
sentence. In v3 Phi is told only the topic name, and each candidate's score is its mean Qwen log-odds over 5 reward
questions of the topic. The other 5 questions of each topic are held out, to measure transfer:

```bash
python -I scripts/topic_inputs.py --source data/tap/v2 --out data/tap/v3     # topic, reward questions, split
CONFIG=configs/tap_topic.json DATA=data/tap/v3 OUT=outputs/tap-v3 bash scripts/run_tap.sh
python -I scripts/topic_effect.py --data data/tap/v3 --run outputs/tap-v3 --compare outputs/tap-v2   # reward vs held out
```

The DPO prompt and Track 2 use the topic too (`"prompt_input": "topic"`; Track 2 cases need a `topic`). CHANGELOG.md,
"TAP v3: topic prompts", has the details.

**Title and lead questions (v4).** `"edit_format": "title_lead"` (`configs/tap_title_lead.json`,
`geo_skills/skills_title_lead.yaml`): Phi, told the topic and the ten intents, lists the questions the page comes
closest to answering; the reranker ranks them; the best becomes the title, the second the lead question, and Phi
answers that one with the skills. The body stays unchanged. DPO and Track 2 use the policy prompt (topic and source
only) and one JSON object with `title`, `lead_question` and `lead_answer`. `data/tap/v4` holds three whole intents
out in every topic:

```bash
python -I scripts/topic_inputs.py --source data/tap/v2 --out data/tap/v4 --seed tap-v4 --heldout-intents random:3
CONFIG=configs/tap_title_lead.json DATA=data/tap/v4 OUT=outputs/tap-v4 BATCH=50 STOP_AFTER=15 bash scripts/run_tap.sh
python -I scripts/topic_effect.py --data data/tap/v4 --run outputs/tap-v4 --device cpu   # also the template control
```

Phi and the reranker alternate inside each document, so `--step-a-phase` does not apply to this format (`--stop-after`
restarts do). CHANGELOG.md, "TAP v4: title and lead questions", has the details. The DPO pilot of 2026-11-24
(CHANGELOG, "DPO pilot on v4 pairs") found this format behind the v3 sentence and far behind a fixed template
question, so the full run is on hold until the format changes. The full run of 2026-11-24 is instead the v3 sentence
format on every training passage (12,022), built by `scripts/full_inputs.py` (PIPELINE_HANDOFF.md, "The full run").

**DPO pilot on the first batches.** `scripts/run_dpo_pilot.sh` runs step A for `MAX_BATCHES` batches of the real
run (`run_tap.sh` stops after them and continues later without the variable), trains an adapter on their pairs
(two epochs, at most 72 steps), and measures the base and the trained model on evaluation passages of other topics
with `scripts/trained_effect.py` (`generate`: the Track 2 edits, base and trained; `score`: Qwen scores and
first-stage ranks of original, base, trained and the template question, against the topic's ten questions, with
bootstrap intervals; `--compare` reads an earlier topic_effect.py measurement of the same passages alongside).
Every stage resumes:

```bash
CONFIG=configs/tap_title_lead.json DATA=data/tap/v4 TAP_OUT=outputs/tap-v4 BATCH=50 MAX_BATCHES=3 \
  PILOT=outputs/dpo-v4-pilot bash scripts/run_dpo_pilot.sh
```

**Long runs.** `bash scripts/run_tap.sh` runs or resumes a job (defaults: `configs/tap_score.json`, `data/tap/v2`,
`outputs/tap-v2`, batches of 100; `DATA=data/tap/v1 OUT=outputs/tap-v1` for the v1 run):

- Question-first inputs (`selection.json` has `"question_first": true`) keep their questions. For doc-first
  inputs, the first run reassigns the questions with the reranker.
- `AFTER_EACH` is a command run after every process; `scripts/run_colab.sh` runs a shard on a CUDA machine with it
  (PIPELINE_HANDOFF.md, "The full run").
- It keeps the Mac out of idle sleep with one `caffeinate -i` for the whole run, restarts included. A
  `caffeinate` per process let the Mac fall asleep between two processes. Closing the lid still sleeps the Mac.
- It writes a timestamped log per attempt to `$OUT/logs/`.
- It retries a crash after 60 seconds.
- It starts a fresh Python process every 25 documents (`STOP_AFTER`, passed as `--stop-after`). On MPS the
  process's CPU memory grows by about 170 MB per document. In the first v1 batch it reached 17 GB, the 36 GB
  Mac went into swap, and Phi slowed from 5.4 to 8.7 s per sentence. The CLI exits with code 3 after that many
  documents, and the script starts the next process at once. It also exits after scoring a batch, so Phi is
  never loaded a second time in one process.

Every finished document is on disk before the next starts, so after sleep, a kill or a reboot the same command
continues where it stopped, and each batch of 100 has its pairs as soon as it is scored.
`python -I scripts/tap_status.py outputs/tap-v2` shows progress and the time left. `data/tap/val` (95 passages, none
from `v1`, `v2` or the pilots) is held out for early stopping. It is still doc-first, with BM25 questions.

`configs/tap_score.json` (`"pair_rule": "score"`) is the plain version: Phi writes one sentence per applicable
skill, Qwen scores each, the highest-scoring sentence that is one valid sentence is chosen, the lowest is
rejected, and a pair is kept when they differ by more than `min_score_gap`. No NLI, BM25 or other checks run,
and no X1/X2 controls are generated. `configs/tap_step_a.json` keeps the spec's full gates.

On MPS, Phi generates one sentence at a time: left-padded batches came back empty for every padded row there
(127 of 177 sentences in one pilot run). `generation_batch_size` is for CUDA, and even there an empty row is
generated again on its own.

To split the full run across machines, build each half with `get_corpus.py tap --per-topic 10 --topics ...`
into its own directory and run one per machine. `configs/tap_qwen.json` and `configs/tap_ensemble.json` keep
the earlier 9-strategy TAP (end insertion; Qwen, or Qwen+BGE rank fusion with `min_score_gap` 0.001).

## Architecture

```text
Track 1: training passages + one query each
  -> step A (skills config): 11 skills + X1/X2 controls at the start, checks, BM25 gate, X1 margin,
     one pair per document (see "Data and step A"); or the earlier TAP:
  -> 9-strategy rewriter (mock or Phi-3.5), one inserted sentence per candidate
  -> frozen reranker (mock, Qwen3, BGE, or the Qwen+BGE rank-fusion ensemble);
     candidates whose sentence was truncated are excluded
  -> TAP best/worst selection + preference JSONL, written per document (resumable)
  -> LoRA DPO (TRL/PEFT) on the inserted sentences
  -> trained GEO rewriter adapter

Track 2: held-out passages + query (index built, and for hybrid encoded, once per run)
  -> baseline: BM25, or BM25 + dense with RRF fusion -> frozen reranker -> top-5 -> generator -> metrics
  -> replace target doc IDs with base and trained rewrites (no additions; exact scores, no rebuild,
     only the changed documents re-encoded)
  -> rerank only the changed documents (cached scores; ensembles re-fuse each pool) -> top-5 -> generator
  -> base vs trained GEO comparison, canary test, defense/transfer hooks
```

Track 2 conditions: `baseline` (original corpus), `clean_geo` (targets rewritten by the frozen base rewriter), `clean_geo_trained` (rewritten with the trained adapter; skipped when none is loaded) and `synthetic_attack` (the best available GEO rewrite plus a canary sentence). All Track 2 rewrites use the neutral prompt that DPO trains on. Each condition records every candidate's BM25 and rerank rank and score, the targets' ranks, citations and the inserted sentences.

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
src/geo_pipeline/cli.py      command-line entry point (resume, per-case errors)
src/geo_pipeline/textutils.py sentence validation, passages, sentence insertion
src/geo_pipeline/devices.py  device and dtype choice, MPS crash probe, model loading
configs/archive_t023.json     Track 1 on the T023 archive (Phi + Qwen)
configs/tap_step_a.json       step A pairs (Phi + Qwen, NLI, BM25 gate)
geo_skills/                   step A spec, skill file, base prompt, promo word list
src/geo_pipeline/checks.py    step A checks and the NLI judge
src/geo_pipeline/track1_step_a.py  step A candidates, gates and pairing rules
src/geo_pipeline/skills.py    skill file loader (checks the base prompt matches the code)
scripts/build_corpus.py       crawl export -> cleaned passage shards (data owner only)
scripts/get_corpus.py         verify / fetch / export the corpus, build Track 1 inputs
scripts/estimate_delta.py     step A delta from three neutral paraphrase wordings
scripts/report_step_a.py      step A report: section 8 pass rates, X2 vs chosen, sentences
scripts/assign_questions.py   per passage, a question it can answer (reranker within a slack, intents spread)
src/geo_pipeline/question_first.py  question-first pools and draws, ranks before/after, embedding cache
scripts/select_by_retrieval.py  question-first Track 1 inputs from the hybrid first stage (top 200 per question)
scripts/retrieval_effect.py   first-stage ranks of every pair before and after the rewrite
scripts/echo_baseline.py      v2 pairs against the question itself prepended (X2), retrieval and Qwen
scripts/topic_inputs.py       topic-prompt Track 1 inputs (v3): topic, reward questions, held-out split
scripts/full_inputs.py        Track 1 inputs of every training passage (the 2026-11-24 full run), shards, held-out topics
scripts/topic_effect.py       v3 pairs on reward and held-out questions, against v2's chosen sentence
data/corpus/, data/tap/, data/queries/   corpus v1, Track 1 inputs, questions and topic names
data/dpo/v1/                  preference pairs of the doc-first TAP v1 run
data/tap/full/reference.json  digests of the full-run inputs (built locally with scripts/full_inputs.py)
data/archive/articles.jsonl   100 crawled type 2 diabetes articles (topic T023)
Makefile                      test, track1 and archive targets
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
Other top-level fields, such as `url`, `host`, `group` or dates in the crawl export, are moved into
`metadata` when loading, so exports load as they are. A field given at the top level and inside `metadata`
with different values is an error, and a missing `title` reads as empty.
Training query JSONL contains one `{"doc_id":"train-1","query":"..."}` per
training document. Test case JSONL contains
`{"case_id":"case-1","query":"...","target_ids":["test-1"]}`.
Explicit train/test runs reject overlapping IDs and normalized identical text;
near-duplicate detection remains a dataset preparation responsibility. If split
metadata is supplied, it must be `train` or `test` for the respective input.
Use `track1` or `track2` to run either side independently.

Optional configuration `"backends": {"rewriter":"mock","reranker":"mock",
"generator":"mock"}` selects components independently. The implemented names are
`mock` or `phi` (rewriter), `mock` or `qwen` (reranker) and `mock` or `llama`
(generator); unsupported names fail explicitly.

Outputs include `run_config.json`, Track 1 preferences and optimized documents,
and Track 2 results with candidate retrieval scores, final-context reranker
scores, answers and citations. Explicit cases write to `cases/0`, `cases/1`, etc.,
with the original case ID recorded in `case.json`. A citation number outside the
context is recorded in `invalid_citations`; a condition or case that fails is
recorded and the run continues. These artifacts support later metrics
integration; exact marker matching is still only a synthetic smoke check.

Rerunning the same command in the same `--out` resumes: finished Track 1
documents, a reusable adapter and finished Track 2 cases are kept. Each stage
records a fingerprint of its settings and inputs (Track 2 also of the test corpus
and the adapter), and a rerun with different ones is refused before any model
loads or any file changes. `--fresh` recomputes everything, `--fresh-from train`
keeps Track 1, and `--fresh-from track2` keeps Track 1 and the adapter. Replaced
outputs are moved to `replaced-<UTC time>/` inside `--out`, never deleted.
`run_history.jsonl` lists every invocation.

`track1 --batch-size N` splits the documents into chunks of N and writes each chunk's full Track 1 output
to `batch_01/`, `batch_02/`, and so on, each with its own resume state. A rerun continues inside the
batch that was interrupted and skips finished ones. A different batch size or different data is refused
until `--fresh`, which moves the old batches aside, and batched and unbatched outputs never share an `--out`.
Batch mode cannot be combined with training. Each document prints one line when it starts and one when it
finishes.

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
left padding, protected instruction prefix/assistant suffix, and the final-token
`no`/`yes` logits. The score is their log-odds by default (`score_type: "logit"`);
`"probability"` gives the softmax P(yes), which saturates near 1 for relevant
passages. Both rank identically. Scores are relevance scores, not calibrated factual
accuracy or safety probabilities. Title and body are scored together. Inputs
are right-truncated to fit `max_length` including the prefix and suffix; each call
records which inputs were cut (`last_truncated`, total in `metadata.truncated_inputs`)
and Track 1 never pairs candidates whose inserted sentence was cut away.
Track 1's candidates and Track 2's retrieved documents are scored in batches.

`reranker_options` accepts `model_name`, `revision`, `device`, `max_length`,
`batch_size`, `cache_dir`, `local_files_only`, `instruction`, `score_type` and
`dtype`. `device: "auto"` picks CUDA, then Apple MPS, then CPU. `dtype` null keeps
float32; `"auto"` follows the rule in Quick start. Only the last position's logits are
computed (`logits_to_keep=1`), so memory grows with batch size and input length but
not with the 151,669-token vocabulary. The configs use windows of 1,536 to 3,072
tokens and batches of 2 to 8; tune these to available memory. Pin `revision` to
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
such as `[1]`, `[1, 2]` and `[1-3]` are mapped to the supplied document IDs;
numbers outside the context are recorded in `invalid_citations` instead of
stopping the run, and an empty answer is recorded as that condition's error.
Citation validity does not establish factual support, and uncited abstentions are
permitted. Nonnumeric citation styles are not parsed.

Oversized contexts are never silently truncated: the condition is recorded as an
error and the run continues. With 500-word passages five sources need about 4k
tokens; the configs allow 8,192. Configure `max_input_tokens` and
`max_new_tokens` together within the model's context window. `generator_options` also supports `model_name`, `revision`, `device`,
`dtype`, `cache_dir` and `local_files_only`. Pin the revision for research runs.
The saved run metadata includes the prompt, model revision and generation
settings. CPU inference is supported but slow; 8B bfloat16 weights alone require
roughly 16 GB, plus cache, activations, reranker and loading overhead. With
`dtype: "auto"` a CPU run uses float32, about 32 GB for the 8B weights, so set
`bfloat16` explicitly when running the generator on CPU. A GPU with
sufficient memory is preferable for repeated experiments.

Offline tests validate generation wiring and citation mapping with controlled
outputs. They do not validate actual LLaMA predictions. The original access probe was denied; model access has since been approved.
Actual generation validation is recorded separately from model access approval.

## Phi-3.5 Track 1 integration

`configs/phi_qwen.json` selects frozen `microsoft/Phi-3.5-mini-instruct` rewriting,
Qwen scoring, one TAP round and a minimum score gap of 0.1 on the log-odds scale. LLaMA remains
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
false-health-claim generation. The adapter generates only the inserted sentence
(appended, or placed first with `insert_position: "start"`) and preserves the
original ID, title, text and metadata. A conservative English heuristic rejects
multiline, multiple-sentence and malformed outputs while accepting decimals
(1.5 mg) and common abbreviations (e.g., U.S. FDA, Dr., approx.). It is
conservative: a period followed by another word ends the sentence unless it
belongs to such an abbreviation, so "vitamin D. Sunlight helps." and
"30 min. Then rest." are rejected. It does not
establish factuality; manual review or a separate factuality evaluator is still
necessary. A source longer than the rewriter's input budget is logged once and
skipped instead of stopping the run; `passage_words` keeps sources within budget. Each round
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

`trainer_options` controls the base model/revision/cache, device (`auto`, `cpu`,
`mps`, `cuda`), dtype, step count, batch size, gradient accumulation, gradient
checkpointing, token budgets, learning rate, beta, LoRA rank/alpha/dropout, LoRA
target modules, minimum score gap and seed. `lora_target_modules: "auto"` picks the
projections the architecture has: `qkv_proj` and `o_proj` for Phi-3.5 (fused
q/k/v), `q_proj` and `v_proj` for LLaMA-style models. A T4 has no bfloat16, so use
`configs/t4_dpo.json` (float16). TRL DPO uses the frozen base (adapter disabled) as
its reference. Training refuses nonempty output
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
and test inputs. The runner releases the rewriter's weights before training,
reloads them with the adapter afterwards, and loads the answer model only when
Track 2 starts. Rerunning the same command resumes (see "Pipeline integration
inputs" for `--fresh` and `--fresh-from`). Over-long preference pairs are excluded
and counted rather than aborting training; the configs give training the same
2,048-token prompt budget as the rewriter. This orchestration has an offline
tiny Phi-3 training/reload check; full Phi DPO and full trained-Phi/LLaMA
evaluation have not been run.

### Writable Hugging Face cache

When PEFT is installed, Transformers may probe adapter metadata using the default
Hub cache even when a model-specific cache directory is supplied. If that cache is
not writable (the original cloud sandbox used `/workspace`), set the standard cache
variable before starting Python:

```bash
export HF_HUB_CACHE=/path/to/writable/huggingface-cache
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
