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

The Track 1 preference job on the shared corpus (`configs/tap_score.json`) runs unattended. Its inputs are
question-first (`data/tap/v2`, from `scripts/select_by_retrieval.py`): one passage per question from the
question's hybrid top 200, so every passage is retrievable for its question. Start or resume it with the command
below and check it with `python -I scripts/tap_status.py outputs/tap-v2`:

```bash
bash scripts/run_tap.sh
```

Each batch of 100 writes `outputs/tap-v2/batch_NN/preferences.jsonl` as soon as it is scored (README, "Long runs").
`python -I scripts/retrieval_effect.py --data data/tap/v2 --run outputs/tap-v2` adds every pair's first-stage
ranks before and after the rewrite. The doc-first v1 run stopped after 6 of 10 batches; its pairs are in
`data/dpo/v1/`.

Since 2026-11-22 the job is TAP v3 (`configs/tap_topic.json`, `data/tap/v3`, `outputs/tap-v3`). Phi is told only
the topic, never a question, and each candidate's score is its mean Qwen log-odds over 5 reward questions of that
topic. The other 5 questions per topic are held out for `scripts/topic_effect.py`. v2 stopped after 8 of 10 batches
(799 pairs in `outputs/tap-v2`).

The full v3 run is 1,000 passages in 10 batches of 100. The command below starts it, and after any stop the same
command continues it. On the development Mac (Apple M-series, 36 GB) Phi runs on MPS and Qwen on the CPU (below), so
the run needs about 27 hours; with Qwen on MPS a batch had taken about 130 minutes. The models must be in the Hugging Face cache first, because `run_tap.sh` runs offline:
`microsoft/Phi-3.5-mini-instruct` and `Qwen/Qwen3-Reranker-0.6B` (README, "Frozen Qwen3 reranker" and "Phi-3.5
Track 1 integration").

```bash
CONFIG=configs/tap_topic.json DATA=data/tap/v3 OUT=outputs/tap-v3 bash scripts/run_tap.sh
```

Afterwards, this measures every pair on the 5 reward and the 5 held-out questions of its topic (CPU; it needs
`sentence-transformers/all-MiniLM-L6-v2` and `work/corpus_all.jsonl` for the first-stage ranks):

```bash
python -I scripts/topic_effect.py --data data/tap/v3 --run outputs/tap-v3 --device cpu
```

Since 2026-11-23 the Qwen reranker never scores on Apple MPS: device `auto` uses CUDA, and otherwise the CPU. On
MPS about 7% of v3's scores were wrong, with SDPA and with eager attention alike (CHANGELOG, TAP v3). The first
v3 run on the development Mac (paused 11:12 on 2026-11-22: 300 pairs in batches 1–3, and 48 passages of batch 4)
was scored before the fix. Its output folder is not in Git, so a run in a new checkout starts from the
beginning.

Since 2026-11-24 the next job is TAP v4 (`configs/tap_title_lead.json`, `data/tap/v4`, `outputs/tap-v4`): the title
becomes a question about the topic and a lead question with one answering sentence goes before the body (README,
"Title and lead questions"). The v3 full run should not be started; its 348 pairs stay in `outputs/tap-v3` for
comparison. Per passage v4 makes about 8 Phi calls and about 90 Qwen inputs (CPU), so expect a little more than
v3's time per passage (the smoke run: about 145 s and 21–22 GB of MPS memory, hence `STOP_AFTER=15`); the same
`run_tap.sh` command resumes after any stop. The v4 run uses batches of 50 (`BATCH=50`; a run's batch size cannot
change later), so that its first two batches (topics T001–T010) feed the DPO pilot of `scripts/run_dpo_pilot.sh`
(README, "DPO pilot on the first batches"); the pilot's evaluation passages (`outputs/dpo-v4-pilot/eval_passages.json`,
the v3 pilot's 100 passages of topics T031–T100) are later part of the training data, which is fine for the pilot
but means its adapter must not be read as a held-out result once the run has passed T031:

```bash
CONFIG=configs/tap_title_lead.json DATA=data/tap/v4 OUT=outputs/tap-v4 BATCH=50 STOP_AFTER=15 bash scripts/run_tap.sh
python -I scripts/topic_effect.py --data data/tap/v4 --run outputs/tap-v4 --device cpu
```

State on 2026-11-24: the development Mac's `outputs/tap-v4` holds batches 1–2 (T001–T010, 100 pairs from 100
passages, 168 s per passage) and 5 passages of batch 3, made for the DPO pilot. A run on another machine that starts
from an empty `outputs/tap-v4` repeats them. The resume fingerprint covers the settings, the inputs and the batch
size but not the device, so copying those batch directories (and the top-level `run_config.json`,
`run_history.jsonl`) into the other machine's `outputs/tap-v4` before the first start lets the same command continue
from batch 3; `BATCH=50` must stay. The reranker options say `device: cpu`, which also works on a CUDA machine.
**Do not start the v4 full run in this form.** The pilot's measurement (CHANGELOG, "DPO pilot on v4 pairs", result
of 2026-11-24 12:06) found the trained v4 edit at +0.57 against +1.25 for the v3 trained sentence and +2.29 for a
fixed template question on the same passages.

## The full run (2026-11-24): every training passage, v3 sentences

The user chose all 12,022 training passages of the corpus (split "train") on 2026-11-24. The format is the v3 sentence
format (`configs/tap_topic.json`: Phi is told only the topic and writes one sentence for the start of the body),
because the v4 title and lead format lost to it in the pilot (CHANGELOG, "DPO pilot on v4 pairs"). An earlier plan on
this page (1,000 passages, commands for CUDA, an evaluation on topics that were also trained on) was wrong and is
replaced by this section; CHANGELOG lists what was wrong with it.

**Inputs** are built locally from the corpus in Git (a few seconds, 52 MB in `work/`, not committed):

```bash
.venv/bin/python -I scripts/full_inputs.py --out work/tap_full --expect data/tap/full/reference.json
```

`--expect` compares the build with the reference digests (order, topics, held-out topics, file hashes). What is in it:

- Topics: the 1,000 v4 passages keep their v4 topic; 7,160 others that some question's first-stage top 200 contains
  get the topic of one of those questions (seeded draw); 3,862 keep the topic of their title or URL. The reward
  questions and the question split are v4's (`data/tap/v4/question_split.jsonl`).
- Order: rounds over the topics with v4's passages first, so a run stopped early has pairs of every topic. The 1,937
  passages of 20 held-out topics (`selection.json`: `heldout_topics`) come last; they are for evaluation, not for DPO.
- `eval_passages.json`: 5 passages of each held-out topic, the pilots' evaluation passages first.

**Run on several machines.** The passages are cut into shards (`--shard K/N` gives machine K every N-th block of 100
passages; each shard is its own input directory and its own `OUT`). Jacky's machine is a Mac (confirmed 2026-11-24);
the user has Google Colab. A suggested split is four shards, Jacky's Mac on 1/4 and Colab on 2/4, then whichever is free
takes the next; one machine alone runs `1/1`. Shards keep the order of the whole run, so the passages
of the 20 held-out topics come last inside each shard. Every shard resumes with the same command, and the pairs are the
concatenation of every `OUT/batch_*/preferences.jsonl` of all machines. `BATCH=100` must not change during a run.

*Mac (Jacky; Apple Silicon: Phi on MPS, Qwen on the CPU, a fresh process every 25 passages because MPS memory grows):*

```bash
.venv/bin/python -I scripts/full_inputs.py --out work/tap_full_1of4 --shard 1/4 --expect data/tap/full/reference.json
HF_HUB_OFFLINE=0 CONFIG=configs/tap_topic.json DATA=work/tap_full_1of4 OUT=outputs/tap-full-1of4 BATCH=100 STOP_AFTER=25 bash scripts/run_tap.sh
```

Use `HF_HUB_OFFLINE=0` only on the first start: it downloads `microsoft/Phi-3.5-mini-instruct` (7.6 GB) and
`Qwen/Qwen3-Reranker-0.6B` (1.2 GB). Later starts leave it out, so a network outage cannot fail the restarts. Progress:
`.venv/bin/python -I scripts/tap_status.py outputs/tap-full-1of4`. A Mac alone may take all passages: build the inputs
without `--shard` (into `work/tap_full`) and use that directory.

*Colab (CUDA; the user):* the repository is private and Colab cannot read it, so make the code package on the Mac and
upload `geo-health.zip` to the top of Google Drive:

```bash
git fetch origin && git archive --format=zip -o ~/Downloads/geo-health.zip origin/main
```

In a new Colab notebook choose Runtime > Change runtime type > T4 GPU (or a better one), then run these cells. Free
notebooks run for at most 12 hours depending on availability and usage (Google Colab FAQ) and everything outside Drive
is lost when the runtime ends, so the run copies its output to Drive after every process and continues from it when the
same cells run again (`SHARD` unchanged):

```
from google.colab import drive; drive.mount('/content/drive')
!nvidia-smi -L
!mkdir -p /content/geo && unzip -q -o /content/drive/MyDrive/geo-health.zip -d /content/geo
%cd /content/geo
!pip install -q -e '.[models]'
```

```
# first session only: compare the CUDA scores with the CPU before trusting them (MPS was wrong by several log-odds)
!python3 -I scripts/full_inputs.py --out work/tap_full_2of4 --shard 2/4 --expect data/tap/full/reference.json
!HF_HUB_OFFLINE=0 python3 -I scripts/check_score_devices.py --data work/tap_full_2of4 --a cpu --b cuda --n 5
```

```
# every session: the run itself; the check above must have said "cuda agrees with cpu"
!SHARD=2/4 bash scripts/run_colab.sh
```

`GEN_BATCH` (default 4) sentences are generated together on the GPU; on an out-of-memory error set `GEN_BATCH=1` and a
new `DRIVE_DIR` (a different batch size is a different run setting, which the run refuses to continue). Progress:
`!python3 -I scripts/tap_status.py /content/out_2of4`. The output is in Drive under `geo-full/out_2of4` (`DRIVE_DIR`
changes the folder). Speed on a T4 has not been measured; the Mac took about 102 s per passage (Phi 57 s, Qwen on the CPU
44.5 s), so 3,000 passages are about 85 hours there. A run of this size does not need to be one session. Nothing of the
Colab path ran on a GPU yet: the shard, restore and sync logic ran with the mock models, the device check with the real
Qwen on a CPU.

**After the generation** (not prepared for this size):

- Training pairs: the concatenated pairs without those of the held-out topics (a pair's topic comes from `queries.jsonl`
  through its `source_doc_id`).
- DPO: about 10,000 pairs at accumulation 4 are about 5,000 steps for two epochs. `LoraDPOTrainer` neither saves
  checkpoints nor resumes, and on the Mac its memory grew from 17.6 to 39.5 GB over 72 steps (the v3 pilot), so a Mac
  needs a resumable trainer first. `configs/dpo_topic.json` has 450 steps, for 900 pairs.
- Evaluation: `scripts/trained_effect.py generate` and `score` on `work/tap_full/eval_passages.json` with
  `--data work/tap_full` (score needs `work/corpus_all.jsonl` and, on a Mac, `--device cpu`). Those topics are not in
  the training pairs, unlike the 100 pilot passages of the earlier plan.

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
