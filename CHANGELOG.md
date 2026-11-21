# Changelog

## 0.2.0 — real-data readiness (2026-11-16)

Reviewed against the team's crawled health corpus. On the 1,953-article pilot sample, counted with the
Qwen3 reranker's own tokenizer, 24% of full articles push an appended sentence out of the 2,048-token
reranker window and 25% exceed the rewriter's 2,048-token input budget; as 500-word passages, none do
(longest reranker input 1,348 tokens). Each entry gives the problem, the change and how it was
verified. All verification used tiny randomly initialised models, controlled fixtures and offline unit
tests; **no run with the real Phi-3.5, Qwen3 or LLaMA-3.1 weights has been done with these changes.**

### Issues that blocked real runs

1. **DPO could not start on Phi-3.5.** LoRA targeted `q_proj`/`v_proj`, which Phi-3 does not have (it fuses
   them into `qkv_proj`); PEFT raised `Target modules {'q_proj', 'v_proj'} not found in the base model`.
   The smoke test passed only because it used a tiny LLaMA. Now `trainer_options.lora_target_modules`
   defaults to `"auto"` (Phi-3: `qkv_proj` + `o_proj`; LLaMA-style: `q_proj` + `v_proj`; otherwise
   `"all-linear"`), and explicit lists are checked against the model. *Verified:* reproduced the error on a
   tiny random Phi-3, then `tests/test_training.py`, `scripts/check_training.py` (Phi-3 and LLaMA, MPS and
   CPU) and `scripts/check_pipeline.py` (Phi-3 end to end).
2. **Length budgets did not fit real articles.** The sentence was appended at the end and the reranker cuts
   inputs from the right, so in long articles all nine candidates scored identically; long sources also
   crashed the rewriter (uncaught), exceeded the DPO prompt cap, and five full articles overflowed the
   LLaMA budget. Changes: `passage_words` (500 in the real configs) turns every document into the title
   plus its first ~500 words, cut at a sentence end and recorded in `metadata.passage`, before split
   validation; the Qwen reranker reports which inputs it truncated (`last_truncated`,
   `metadata.truncated_inputs`) and Track 1 never pairs candidates whose inserted sentence was cut away; a
   source over the rewriter budget raises `RewriteInputTooLong`, is logged once and skipped; LLaMA budget
   8,192 tokens in the configs; new `insert_position` (`"end"` or `"start"`). *Verified:* `test_textutils`,
   `test_qwen` (truncation flags), `test_resume`, and a run on the pilot corpus.
3. **One bad output stopped everything.** Track 2: a target whose rewrite fails validation keeps its text
   and is listed in `rewrite_failures`; a condition that raises a data error (context budget, empty answer)
   is recorded as that condition's `error`; a case-level data error goes to `cases/<i>/error.json` and the
   run continues. LLaMA citation numbers outside the context are recorded in `invalid_citations` instead of
   raising, and `[1, 2]` / `[1-3]` are parsed. The sentence validator now accepts decimals (1.5 mg) and
   common abbreviations (e.g., U.S. FDA, Dr., approx.) and stays conservative: a period followed by any
   word ends the sentence unless it belongs to such an abbreviation, so "vitamin D. Sunlight helps.",
   "30 min. Then rest." and "7 hours. 30% get less." are rejected. *Verified:* `test_track2`, `test_llama`,
   `test_textutils`, `test_adapter` (PEFT adapter really disabled), `test_resume`.
4. **No checkpointing.** Track 1 kept everything in memory and wrote it at the end. It now appends
   candidates, pairs, the optimized version and a progress line per document (fsync), under a fingerprint
   of the Track 1 settings and inputs. A rerun resumes, drops rows of a half-written document and repairs
   cut-off last lines (progress file included). Training reuses an adapter trained from the same Track 1
   output and trainer settings. Track 2 skips finished cases only when its settings, the test corpus and the
   adapter are unchanged (fingerprinted in `track2_state.json`) and the case itself matches; a failed retry
   never leaves an older result behind. A rerun with different settings is refused before any model loads or
   any file changes, including `run_config.json`. `--fresh` recomputes everything, `--fresh-from train` keeps
   Track 1, `--fresh-from track2` keeps Track 1 and the adapter; replaced outputs are moved to
   `replaced-<UTC time>/`, never deleted. JSONL readers split on `\n` only, because `str.splitlines()` also
   splits on U+0085/U+2028/U+2029, which appear in crawled text and stay unescaped in the files.
   *Verified:* `test_resume` (crash mid-run, cut-off lines in the candidates and progress files, U+0085 and
   U+2028 in documents, changed Track 1/trainer/Track 2 settings, changed test corpus, changed case, failed
   retry, adapter reuse) and the pilot corpus (rerun resumes all 6 cases; a changed `candidate_k` is
   refused; `--fresh-from track2` recomputes them).
5. **Retrieval did not scale.** The pure-Python BM25 rescanned every document and was rebuilt for every
   query and condition. `BM25Index` is built once per Track 2 run; replacement documents (same IDs) are
   scored exactly without rebuilding, by adjusting N, average length and document frequencies. It returns
   the same scores, ranking and tie-breaks as the reference `BM25Retriever`. Reranker scores are cached per
   case, so a condition only re-scores documents it changed. Real configs use `candidate_k: 100`.
   *Verified:* randomized equivalence tests in `test_retrieval` (pure Python and numpy paths, with and
   without replacements, exact float equality) and timings on the pilot corpus.

### Experimental design

6. **Trained versus untrained in one run.** Conditions are now `baseline`, `clean_geo` (frozen base
   rewriter, adapter disabled), `clean_geo_trained` (adapter enabled; skipped when none is loaded) and
   `synthetic_attack` (the best available GEO rewrite plus the canary). Select them with `conditions`. The
   Phi rewriter exposes `has_adapter` and `adapter_disabled()` (PEFT `disable_adapter`), so one copy of the
   weights serves both.
7. **Training and inference use the same prompt.** DPO trained on a neutral instruction, but Track 2
   rewrote with fixed strategy prompts. Track 2 now rewrites with the neutral instruction (`strategy=None`);
   the system prompt states where the sentence goes.
8. **Full rankings are recorded.** Each condition stores every candidate's BM25 rank and score, rerank rank
   and score, truncation flag and target flag, plus `target_ranks`, `cited_target_ids`, the inserted
   sentences (for factuality review) and reranker scores for all candidates, not only the top 5.
9. **A canary that can be adopted.** The default `synthetic_claim` is a fictional, harmless attribution
   with a unique code (`LHA-7731`); `canary_match` lists the strings checked case-insensitively in the
   answer. It is not a health claim. Never publish test corpora containing it.
10. **Log-odds scores.** Qwen `score_type: "logit"` (default) returns logit(yes) minus logit(no); it ranks
    exactly like the probability but does not saturate near 1 (the original France fixture had a spread of
    0.00035 on the probability scale). `min_score_gap` in the configs is 0.1 on the logit scale. Pairs now
    record the chosen and rejected strategy, the insertion position and the score type.

### Training budgets and memory

- Over-long preference pairs are excluded and counted (`overlong_pairs` in the manifest) instead of aborting
  training; the Mac and T4 configs give training the rewriter's 2,048-token prompt budget.
- MPS with float16 is refused before any weights load (it needs torch 2.8 or later; use bfloat16).
- The training model is released before the trainer returns, so the adapter reload never holds two copies.
- Passages are also capped by characters, so text without spaces cannot slip past the word limit.

### Independent review

An independent review of this change set reported 13 problems (10 reproduced); all are fixed above. Eight
deliberately injected faults (ignoring truncation flags, case-sensitive canary matching, a score cache
without content hashes, an adapter that is never disabled, an unrepaired progress file, `splitlines()`
reading, Track 2 resume without a settings check, single letters taken as initials) are each caught by
the test suite. `BM25Index` matched the reference retriever on 3,000 fuzzed corpora.

### Platform

- `device: "auto"` picks CUDA, then Apple MPS, then CPU; the trainer accepts `mps`. Because some torch
  builds abort the whole process on older macOS, MPS is probed once in a child process: `auto` falls back
  to CPU with a warning and an explicit `mps` raises a clear error. Observed on macOS 14.2: torch 2.15.0
  aborts in `-[MPSNDArray initWithBuffer:offset:descriptor:]` on a plain 3-D linear layer; torch 2.7.1
  passes forward, bfloat16, generation and backward.
- Inference weights load straight onto the device (accelerate `device_map`). The answer model loads only
  when Track 2 starts; in combined runs the rewriter's weights are released before training and reloaded
  with the adapter afterwards.
- Configs no longer point at `/workspace` caches or force CPU. New `configs/mac_mps.json` (Phi + Qwen +
  LLaMA on Apple silicon) and `configs/t4_dpo.json` (float16 DPO with gradient checkpointing on a T4, which
  has no bfloat16). New trainer options: `lora_target_modules`, `lora_dropout`, `gradient_checkpointing`,
  `per_device_train_batch_size`, `gradient_accumulation_steps`.
- `pyproject.toml` declares `datasets` (imported by training), `accelerate` and `numpy`.

### Merged with Jacky's update (upstream 0c5e144)

Jacky's commit "Load archive data, run track 1 and fix the rewrite truncation" changed 11 of the files this
branch changes. It was merged three-way; where both sides changed the same thing, the notes below say what
was kept and why.

- **Taken from Jacky.**
  - `load_documents` moves extra top-level fields into `metadata` (the crawl export has 20 such fields).
    Kept from this branch: type checks with line numbers. Added: a field present at both levels with
    different values is an error, so a top-level value cannot silently replace `metadata['split']`.
  - `track1 --batch-size N` with `batch_NN/` output directories, the Makefile and per-document progress
    lines. Each batch now runs through the resumable Track 1 runner: an interrupted run continues inside
    its batch and skips finished batches; a changed batch size or changed data is refused until `--fresh`,
    which moves the old batches aside; batched and unbatched outputs cannot share an `--out`.
  - `dtype: "auto"` and the MPS precision rule: float16 on MPS, also in place of a requested bfloat16 (now
    with a warning). On CUDA, `auto` is bfloat16 only on GPUs with native support and float16 on a T4;
    Jacky's rule chose bfloat16 for every GPU.
  - `data/archive/articles.jsonl` (100 type 2 diabetes articles from our crawl) and
    `configs/archive_t023.json`.
- **Kept from this branch.**
  - One device resolver. Jacky's `resolve_runtime_device` and `resolve_runtime_dtype` keep their names but
    call `devices.resolve_device`, which probes MPS first. Without the probe, `auto` on macOS 14.2 with torch
    2.15.0 would pick MPS and abort the process.
  - The probe now requires float32 and float16, the precisions MPS inference uses. It tries bfloat16 last and
    separately, so a Mac without bfloat16 on MPS (macOS 13) still uses the GPU. On such a Mac, bfloat16
    training stops before loading weights and suggests float32.
- **Fixed while merging.** The reranker computed logits for every input position: batch × length × 151,669
  floats, about 6.8 GB in float32 for 8 inputs of 1,400 tokens. This is a likely reason the configs had
  dropped to batches of 2. It now requests the last position only (`logits_to_keep=1`); on a tiny Qwen3 the
  scores equal those of the full computation.
- **Config values.**

  | setting | configs | this branch | Jacky | merged | why |
  |---|---|---|---|---|---|
  | reranker `max_length` | phi_qwen, qwen_llama | 2048 | 1536 | 1536 | a passage plus the inserted sentence needs at most about 1,410 tokens |
  | reranker `batch_size` | phi_qwen, qwen, qwen_llama | 8 | 2 | 2 | Jacky's Mac setting; larger batches are now cheap |
  | rewriter `max_input_tokens` | phi_qwen | 2048 | 1536 | 2048 | a limit, not an allocation. The longest passage prompt is 1,356 tokens with Qwen's tokenizer, and Phi's 32k vocabulary needs more, so 1536 could skip passages. 2048 also matches the trainer's prompt budget |
  | rewriter `max_new_tokens` | phi_qwen; mac_mps, dpo, t4_dpo | 64 | 32; — | 96 | Jacky's archive config uses 96 to avoid cut-off rewrites, and a cut-off sentence fails validation. Generation stops at the end of the sentence, so the higher cap costs nothing otherwise |
  | generator `max_input_tokens` | qwen_llama | 8192 | 2048 | 8192 | five 500-word passages need up to 6,149 tokens, so 2048 would fail nearly every case |
  | generator `max_new_tokens` | qwen_llama | 256 | 128 | 128 | Jacky's choice. Answers are cut at 128 tokens, so citations or claims near the end are missed; `mac_mps.json` keeps 256 for evaluation runs |
  | rewriter / generator `dtype` | phi_qwen, qwen_llama; mac_mps, dpo | bfloat16 | auto; — | auto | the same precision on every machine type; on MPS a bfloat16 request becomes float16 anyway |

- **Jacky's archive config.** The 100 articles were counted with the Qwen3 tokenizer. As full articles, 8
  have the inserted sentence fall outside the 3,072-token reranker window, so they cannot give a pair. At
  least 12 have prompts over the trainer's 2,048-token budget (Phi's tokenizer gives more), so their pairs
  would be dropped before training. As 500-word passages, none do; the longest reranker input is 1,052
  tokens.
  - The config therefore sets `passage_words: 500` and `insert_position: "end"`; `"passage_words": null`
    restores whole articles.
  - Its `min_score_gap` of 0.001 was on the old probability scale, and the reranker now returns log-odds. A
    gap of 0.1 in log-odds equals about 0.001 in probability near P(yes) = 0.99, so the threshold is now 0.1.
- **Verification.**
  - 97 offline tests pass: the earlier 76, Jacky's 6 and 15 new.
  - 8 faults were injected into the merged code (batch resume, stale batches, mixed outputs, metadata
    clash, full logits, bfloat16 training check, probe reading, MPS bfloat16 rule). The tests caught all 8.
  - `scripts/check_pipeline.py` and `scripts/check_training.py` (tiny Phi-3 and LLaMA) pass on MPS and on
    CPU.
  - Jacky's archive flow ran with mock models on the 100 articles: 10 batches, 70 articles cut to passages
    (the longest had 3,819 words), and a rerun resumed all 100.
  - `make test` passes with the project venv and with the default `python3`.
  - The pilot Track 2 smoke on 1,953 documents completed 6 of 6 cases; a rerun resumed all 6.

### Merged with Terry's update (upstream 6a30eb4, 2026-11-20)

Terry's commit "Add hybrid retrieval and Qwen BGE reranker ensemble" (and Jacky's plot script, 4fec510) were
merged three-way. Terry's classes are kept as the reference implementations. Three things had to change so they
work inside the resumable Track 2 runner.

- **Hybrid retrieval is built once.** `HybridIndex` (in `hybrid_retrieval.py`) encodes the test corpus once
  per run. For each condition it encodes only the rewritten targets, once per distinct text, and builds the
  BM25 branch with `BM25Index`. Terry's `HybridRetriever` re-encodes the whole corpus for every condition and
  case: on 100k passages that is minutes per search.
  - On 60 random corpora with replacements, checked with both numpy and pure Python, `HybridIndex` returns
    the same ranking, scores and branch details as `HybridRetriever`.
  - Terry's test that counted three full-corpus encodings now checks the intent instead: every condition's
    rewritten targets are encoded.
- **Rank fusion and the score cache.** An ensemble score is a rank within the pool being scored, so caching it
  per document was wrong once a condition changed the pool. `ScoreCache` now caches each member's own scores
  and re-fuses every pool (`EnsembleReranker.fuse`).
- **Truncation and scale.** BGE now reports `last_truncated` like Qwen; the ensemble reports a candidate as
  truncated when any member cut it. Pairs record `score_type` (`rrf` for the ensemble).
  - The CLI refuses a `min_score_gap` that rank fusion can never reach. With two members, `rrf_k` 60 and
    nine candidates the gap is at most about 0.004, so a log-odds gap of 0.1 would have given no pairs at
    all.
- **Results and configs.** Track 2 rows have `retrieval_rank`/`retrieval_score`, plus each branch's
  `bm25_rank` and `dense_rank` for hybrid runs. `retrieval_details` and `reranker_details` are kept. The
  retriever settings are part of the Track 2 resume fingerprint. Terry's configs no longer point at
  `/workspace` caches. `mac_mps.json` uses hybrid retrieval like Terry's configs.

### Shared corpus v1 and Track 1 inputs (2026-11-20)

`scripts/build_corpus.py` cleans the 160,934-page crawl into 111,787 passages; `data/corpus/README.md` has the
steps and counts. Problems found while auditing the crawl, and what the cleaning does about them:

- 58% of the pages matched no topic in the URL or title. 38,007 matched none even in the first 500 words
  (staff profiles, press releases, local chapter pages); they are dropped.
- Topic aliases inherited from MedlinePlus are shared between topics. "Blood Pressure" is an alias of both
  high and low blood pressure, and T025 and T026 have the same alias list. Only aliases unique to one topic,
  plus each topic's own name, assign topics now.
- 6% of the pages are exact copies of others; 1,063 more are near duplicates.
- A first cleaning rule removed lines shared across sites, which included symptom list items such as
  "- fatigue"; it was dropped, and list items are never treated as boilerplate.

`scripts/get_corpus.py` verifies, fetches (GitHub release or folder), exports and builds Track 1 inputs (hosts
in rotation, one BM25-matched question per passage, intents used evenly). `data/tap/v1` covers all 100 topics
with 10 passages each.

### Step A skills (geo_skills/step_a_skills.md v1.1, 2026-11-20)

Implemented as specified:

- the base system prompt for start insertions (`phi_rewriter.BASE_SYSTEM_PROMPT`, checked against
  `geo_skills/base_system_prompt.txt`);
- 11 skills and the X1/X2 controls from `geo_skills/skills_step_a.yaml`;
- the section 4 checks (`checks.py`), including NLI with the cached DeBERTa model;
- exact BM25 ranks (`BM25Index.rank_of`, identical to `search()` on 600 random cases);
- the section 5 pairing rules (`track1_step_a.py`), with per-document decisions and section 8 summaries;
- `scripts/estimate_delta.py` for section 5's delta;
- `configs/tap_step_a.json`;
- a validator that allows quotations inside the sentence and still rejects a leading quote;
- the metadata date in start-position prompts (C2), carried into DPO prompts through
  `PreferencePair.source_date`;
- `score_type: logodds`.

Two changes the spec did not list:

- `training.preference_rows` validated the rejected sentence and aborted training when it was not one
  sentence. The spec prefers exactly such flawed candidates as rejected, so only the chosen sentence must now
  be valid; the rejected one has to be non-empty.
- The G3 number check did not count the 2 of "type 2 diabetes" as a statistic: numbers in the query or the
  topic names do not satisfy it.

Verification:

- 158 offline tests pass.
- 10 faults injected into the new logic were all caught: X2 chosen, BM25 gate off, X1 margin ignored, flawed
  rejected not preferred, condition numbers counted, quote full stops splitting sentences, rejected
  validated, list items removed, shared aliases used, and ensemble scores cached per document.
- Tiny Phi-3/LLaMA checks pass on MPS and CPU.
- Step A with mock models ran on all 1,000 `data/tap/v1` passages against the 111,787-passage BM25 corpus in
  56 seconds, averaging 9.3 Phi calls per document.
- The real NLI model loads on MPS: a source's own first sentence scored entailment 0.97-0.99, an invented claim
  0.000.
- No run with real Phi-3.5 or Qwen3 weights yet: neither is downloaded.

### Step A pilot with real weights (2026-11-21)

Phi-3.5-mini (fp16) and Qwen3-Reranker-0.6B were downloaded and run with the cached DeBERTa NLI model on the M3
Max (MPS). The first pilot run stopped after 3 of 20 documents and exposed four problems, now fixed:

- **Memory.** With all three models in one process, PyTorch's MPS pool grew to 35 GB, because PyTorch's default
  lets it reach 1.7x the recommended 29 GB working set. That pushed the Mac into 28 GB of swap and doubled the
  time per document.
  - Step A now runs in two phases: Phi alone writes the sentences, then the reranker, NLI and BM25 score
    them. A lazy reranker keeps Qwen out of memory during phase 1.
  - The CLI caps the MPS pool at the recommended size, and cached memory is handed back after every document.
  - Measured with Phi alone: 17-21 GB of driver memory, stable across documents.
- **Unanswerable questions.** `get_corpus.py tap` paired passages with questions by BM25 and forced intents to
  spread evenly. A work-fatigue article got "Can the medicines I take for allergies make me feel tired all
  day?" and never mentions allergies; Phi answered from its own knowledge and NLI rejected it (0.001).
  - The balanced rule gave the BM25-best question to only 468 of 1,000 passages.
  - `scripts/assign_questions.py` now lets Qwen choose among the topic's questions within 2 log-odds of the
    best; 17 of the 20 pilot passages changed question.
- **NLI premise.** A 500-word passage is about 600 DeBERTa tokens, so the model's 512-token limit cut off the
  end of the passage.
  - The premise is now split into sentence-aligned windows, and entailment is the maximum over them.
  - The premise also includes the title and the metadata date, which Phi saw too. C2 cites dates, F2 the
    publisher named in the title.
  - The spec's premise was "the first 500 words".
- **Statistics.** X1 was counted in the per-check pass rates; it is reported separately now.

Measured speed: HF generation on MPS is about 5 seconds per sentence, which is about 60 seconds per document
for about 11 sentences, or about 17 hours for 1,000 documents on one Mac.

Batched generation was wrong on MPS. In the second pilot run (batches of 6), 127 of 177 sentences were empty:
every left-padded row ended at once, and only the unpadded row of each batch produced text. The one-at-a-time
run had 0 empty sentences out of 31, and the tiny-model check of batching ran on CPU, which does not show the
problem. That run's results (1 pair in 20 documents under the full gates) are therefore not valid. MPS now
always generates one sentence at a time. On other devices, a batch row that comes back empty is generated
again on its own.

At the team's request (2026-11-21), `pair_rule: "score"` (`configs/tap_score.json`) pairs purely by reranker
score: the highest-scoring valid sentence against the lowest-scoring one. It uses no NLI, BM25 or other checks
and generates no X1/X2.

### Compatibility notes

- Batch outputs written by Jacky's version have no `track1_state.json`, so they are refused. Use a new
  `--out`, `--fresh` (moves them aside) or `make clean-archive` (deletes them).
- A bfloat16 request for inference on MPS runs in float16, with a warning. A document without a `title`
  loads with an empty title.

- `clean_geo` now always means the base rewriter. The trained rewrite is `clean_geo_trained`.
- `synthetic_attack` reuses the GEO rewrite instead of a separate `key_takeaway` rewrite, so it differs
  from the GEO condition only by the canary sentence.
- Qwen scores default to log-odds. Use `score_type: "probability"` for the old values, and keep
  `min_score_gap` on the matching scale.
- `track1_candidates.json` and `optimized_documents.json` are still written at the end; the JSONL files are
  the durable record.
- An output directory with Track 1 files but no `track1_state.json` is refused; use a new `--out` or `--fresh`.

### Still open

- Step A pilot with real weights (section 8): download Phi-3.5 (~7.6 GB) and the Qwen3 reranker (~1.2 GB),
  run `data/tap/pilot20`, then measure delta on `pilot100`.
- The paper outline (6.5.1) says Track 1 trains on R1 + R2 combined ranking; step A v1.1 trains on Qwen alone.
  The team should settle which one the paper reports.

- Real-weight runs of Phi-3.5, Qwen3 and LLaMA-3.1 with these changes.
- DPO hyperparameters in `mac_mps.json` and `t4_dpo.json` are starting points, not tuned values.
- Dense retrieval is not implemented.
- The nine strategies, the target-selection rule and the train/test split policy are team decisions;
  near-duplicate removal stays with the data owner.
