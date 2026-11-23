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

### TAP v1 run (2026-11-21)

`bash scripts/run_tap.sh` runs the 1,000-passage job unattended (`data/tap/v1`, `configs/tap_score.json`,
`outputs/tap-v1`, 10 batches of 100), and the same command resumes it. `scripts/tap_status.py` shows progress and
the time left. The README says what the script does.

- **Questions.** `assign_questions.py` gave 841 of the 1,000 passages a different question from the BM25 pick.
  - The median Qwen score of a passage's best question is 3.49 log-odds, and the median passage gets its best
    question (gap 0.00).
  - Intents range from 53 passages (professional_help) to 143 (management_options).
  - The assignment took 77 minutes on MPS.
  - `queries_bm25.jsonl` keeps the BM25 version. `question_scores.jsonl` keeps every passage × question score,
    so an interrupted or repeated assignment reuses them.
- **Nonfinite scores.** The first assignment stopped at topic T049 after 35 minutes with "Qwen produced nonfinite
  relevance scores". The same inputs scored normally when rerun.
  - The reranker now recomputes such a batch, then each row alone, and raises only if a row stays nonfinite.
  - `metadata.nonfinite_retries` counts the retries.
- **Validation set.** `get_corpus.py tap --exclude` keeps out the passages of other TAP sets.
  - `data/tap/val` has one passage per topic for early stopping: 95 passages, because five topics had none left.
    None come from `v1`, which contains both pilots.
  - Its questions are still the BM25 picks.
- **Speed.** The first three documents took 33–68 s each (7–10 sentences). At 50–55 s per document, the
  1,000 documents need 14–15 hours.
- **Memory grows per document on MPS.** Batch 1 gave 100 pairs from 100 documents, but took 113 minutes instead
  of about 85.
  - Phi slowed steadily, from 5.4 s per sentence over the first 20 documents to 8.7 s over the last 20.
  - Early in batch 2, the process's footprint was 36 GB on the 36 GB Mac: 19 GB on the GPU and 17 GB of small CPU
    allocations (`footprint`: MALLOC_TINY 9.4 GB, MALLOC_SMALL 8.0 GB), most of it compressed or swapped. The
    Mac had 15.8 of 16.4 GB of swap in use.
  - GPU memory stayed flat (3.9 GB during scoring), so the growth is on the CPU side. Its source is not
    identified yet. The PyTorch MPS backend's per-shape graph cache is one candidate.
  - `--stop-after N` makes the CLI exit with code 3 once Phi has written N documents in the process. The same
    command continues. `run_tap.sh` passes 25 and restarts at once.
  - A finished batch no longer releases Phi only to load it again for the next batch.
  - The run was stopped and restarted this way at 05:47 with 3 documents of batch 2 written. Four more
    processes wrote the rest of batch 2 (25 + 25 + 25 + 22 documents), and the last one scored it: 100 pairs
    from 100 documents, none written twice. Phi took 6.4 s per sentence, against 7.1 s in batch 1.
  - With `--stop-after`, a process that released Phi to score a batch now exits instead of loading Phi again
    for the next batch. That reload went on top of the process's grown memory (31 GB footprint: 21 GB GPU,
    10 GB CPU), and the next documents took 82–85 s instead of about 50. The run first exited this way at
    08:55, after scoring batch 3, and batch 4 started in a fresh process.
- **Idle sleep between processes.** Each process ran under its own `caffeinate -i`, so the block on idle sleep
  lapsed for a moment at every restart.
  - With nobody using the Mac, it idle-slept seconds after the restarts at 11:28 and 12:17.
  - It then stayed asleep, apart from short dark wakes (one ended in a thermal emergency), until someone used it.
  - That cost about 30 minutes: the process started at 11:28 took 49 minutes instead of about 27.
  - `run_tap.sh` now holds one `caffeinate -i -w` for its whole run. The live run got the same from a separate
    `caffeinate -i -w` on the runner's process.

### TAP v2: question-first inputs (2026-11-21)

The v1 inputs were doc-first. `get_corpus.py tap` gave each passage a question by BM25, and `assign_questions.py`
let Qwen choose among the topic's questions. Neither step checks whether the first stage retrieves the passage
for that question.

- **v1 retrieval, measured.** BM25 ranks over all 111,787 passages for all 599 v1 pairs (batches 1–6):

  | | median rank | top 5 | top 50 | top 100 |
  |---|---|---|---|---|
  | original | 324 | 21 | 123 | 174 |
  | with the chosen sentence | 11 | 242 | 412 | 477 |
  | with the rejected sentence | 171 | 71 | 178 | 242 |

  - With the BM25-picked questions, 180 originals were in the top 100; with Qwen's, 174. The reranker's choice
    hardly changed how easy the passages are to retrieve.
  - The chosen sentence moved 576 passages up, left 9 unchanged and moved 14 down. It brought 303 into the top
    100 and took none out. The rejected one moved 346 up and 211 down (70 in, 2 out).
  - 425 of the 599 originals are outside the BM25 top 100. Most v1 pairs therefore teach a reranker gain for a
    passage that the first stage does not pass to the reranker.
  - Correction: the first version of this table (499 pairs, batches 1–5) inserted each pair's text into the
    passage a second time, so the passage appeared twice. On those pairs it gave a chosen median of 24 (correct:
    10) and said the rejected sentence moved 467 passages up and 21 down (correct: 297 and 166).
- **Selection.** At the team's request, `scripts/select_by_retrieval.py` starts from the 1,000 questions.
  - The first stage runs as Track 2 runs it, over all 111,787 passages.
  - A question's pool is the train-split passages in its top 200. Lower-ranked passages may not match the
    question at all.
  - A passage passes retrieval when it is among the 100 candidates the reranker receives. Pool passages ranked
    101–200 do not pass yet, and the run shows whether rewriting brings them in.
  - One passage per question is drawn uniformly, each passage once. `data/tap/val` passages are left out, and no
    reranker takes part.
  - Outputs: `data/tap/v2` (`train.jsonl`, `queries.jsonl` with the ranks, `candidates.jsonl` with every pool,
    `selection.json`).
- **v2 inputs.** 1,000 passages, one per question: 100 topics × 10 intents, each passage used once.
  - The pools have a median of 30 train passages per question (minimum 9): 29,849 question–passage pairs over
    8,160 passages.
  - 527 passages pass retrieval before any rewrite (median candidate rank 51, 28 in the top 5). The other 473 are
    at ranks 101–200.
  - 594 passages carry their question's topic label. The other 406 are pages of other topics that the first stage
    retrieves for the question. 139 passages are also in v1.
  - Encoding the corpus took 16 minutes on the CPU (8 threads, while v1 had the GPU); the selection took 17.
- **First stage.** `configs/mac_mps.json`: BM25 and `sentence-transformers/all-MiniLM-L6-v2` (revision 1110a243,
  90 MB, downloaded for this), fused by reciprocal rank (k 60), 100 candidates.
  - Each branch returns max(k, 50) results, so a passage that both branches find outranks one found by only one
    of them. A BM25 rank of 50 therefore does not guarantee a place among the 100 candidates. In the smoke test,
    a passage at BM25 rank 93 without a dense match had fused rank 170.
  - `question_first.CachedEncoder` keeps the corpus embeddings in `work/embeddings/`. They are keyed by the
    text's SHA-1 and checked against the model, revision and settings.
- **Measurement.** `scripts/retrieval_effect.py` records, for every pair, the first-stage ranks of the original,
  chosen and rejected versions (among the 100 candidates, within the top 200, exact BM25). Retrieval is
  measured, not used to choose pairs.
  - A pair's `chosen` and `rejected` are whole passages with the sentence already inserted. The first version
    inserted them into the passage again (the same mistake as the first v1 table). It now checks that each is
    the indexed passage plus one sentence and measures it as it is. The test uses the real pair format and
    fails on the old behaviour.
  - The ranks among the 100 candidates and within the top 200 come from two searches, and each branch's depth
    follows k. The two can disagree: a passage can enter the 100 candidates while its top-200 rank gets worse.
- **v2 batch 1 (100 pairs, 15:25).** Passes retrieval (among the 100 candidates): original 53, with the chosen
  sentence 92 (40 entered, 1 left), with the rejected 58 (13 entered, 8 left).
  - Median rank within the top 200: 93 for the original, 11 with the chosen sentence, 63 with the rejected.
    In the first-stage top 10: 3, 48 and 10.
  - The chosen version ranks above the rejected one in 85 pairs and below it in 5. The chosen sentence made 5
    passages rank lower; in several of them it states a fact from the page that does not answer the question.
- **Runner.** `run_tap.sh` skips `assign_questions.py` for question-first inputs (`"question_first": true` in
  `selection.json`), and its defaults are now `data/tap/v2` and `outputs/tap-v2`.
- **v1 kept.** The v1 run stopped after 6 of its 10 batches. Its restart loop was stopped at 13:28, while its
  last process finished and scored batch 6.
  - 600 documents gave 599 pairs, combined in `data/dpo/v1/preferences.jsonl`. `manifest.json` gives the
    source, the rule, the models and the sha256.
  - `outputs/tap-v1` is unchanged, and `DATA=data/tap/v1 OUT=outputs/tap-v1 bash scripts/run_tap.sh` would resume
    it.
  - TAP v2 started at 14:00 on the v2 inputs.
- **Question choice and evaluation.** `assign_questions.py` chooses with the reranker under test. That is
  acceptable for training pairs, whose reward is the same reranker, but not for evaluation data. The earlier
  plan to run it on `data/tap/val` is withdrawn.

### TAP v3: topic prompts (2026-11-22)

In v1 and v2, Phi sees the exact question, and the base prompt tells it to answer that question in its key terms.
The question itself, prepended without Phi (the spec's X2, which the score rule does not run), did better than
Phi's best sentence. On v2 batches 1–4 (399 pairs), measured with `scripts/echo_baseline.py`:

| | passes retrieval | first-stage top 10 | median rank (top 200) | median Qwen log-odds |
|---|---|---|---|---|
| original | 212 | 23 | 89 | 0.68 |
| question prepended | 399 | 308 | 3 | 6.93 |
| chosen | 375 | 205 | 10 | 6.46 |
| rejected | 259 | 64 | 56 | 1.92 |

The prepended question scored above the chosen sentence in 254 of 399 pairs. DPO on these pairs would mostly learn
to restate the question, and a test on the same questions would reward that. A site owner also knows the page's
topic, not the questions users will ask. In v3, Phi is told only the topic.

- **Inputs.** `scripts/topic_inputs.py` writes `data/tap/v3` from `data/tap/v2`.
  - The passages are the same 1,000; `train.jsonl` is copied byte for byte.
  - Each passage keeps the topic of the question it was drawn for. For 406 of them, this is not the topic the
    page was crawled for.
  - Phi is told the topic name only. The MedlinePlus aliases are left out, because some of them belong to other
    topics (for example "Narcolepsy" under circadian rhythm disorders).
  - Each topic's 10 questions are split, seeded per topic, into 5 reward questions and 5 held out. Each split
    has 500 questions.
  - `queries.jsonl` lists only the reward questions. The held-out questions are in `question_split.jsonl` and
    are used only to measure transfer after the run.
  - 500 passages were drawn for a question that is now held out. The run never reads that question; `drawn_for`
    keeps only its id, for analysis.
- **Prompts** (`prompt_input: "topic"` in `configs/tap_topic.json`, `geo_skills/skills_step_a_topic.yaml`).
  - The base prompt names the topic where it named the query (`TOPIC_SYSTEM_PROMPT`,
    `base_system_prompt_topic.txt`). The payload is `{strategy, topic, title, date, source}`, with no query.
  - The 11 skills keep their ids, codes, `applies_if` rules and checks. Instructions that named the query or
    "the answer" are reworded.
  - The checks get the topic name as their query, and no question intent. C1 therefore runs only when the
    source makes a comparison.
- **Reward.** Each candidate is scored against the passage's 5 reward questions, and its score is the mean Qwen
  log-odds. Pair rule "score" chooses on that mean, with the same 0.1 minimum gap. The per-question scores are
  logged. Topic prompts run with pair rule "score" only.
- **Pairs and DPO.**
  - Topic pairs have `prompt_input: "topic"`, the topic, `reward_query_ids` and an empty `query`. The pairs file
    holds no question text.
  - `training.py` builds the DPO prompt from the topic and refuses a file that mixes query and topic pairs.
  - The adapter manifest records `prompt_input`. Loading the adapter into a rewriter with the other kind of
    prompt is refused.
- **Track 2.** A topic-prompt rewriter is told the case's topic, so every case needs a `topic`. Retrieval,
  reranking and the answer still use the query.
- **Compatibility.**
  - Query prompts, query pairs and their fingerprints are unchanged.
  - `prompt_input` enters the resume fingerprint only when it is "topic", so `outputs/tap-v1` and
    `outputs/tap-v2` still resume. This was checked against v2's stored states.
  - Query pairs written from now on have three more fields, with their default values.
- **Measurement.** `scripts/topic_effect.py` measures every v3 pair on all 10 questions of its topic, all scores
  on one device.
  - For each question, it records the Qwen log-odds and the first-stage ranks of the original, the v3 chosen
    and rejected versions, and the v2 chosen version of the same passage.
  - The run's own reward scores come from MPS and are not mixed in. In the CPU recalibration of 30 v2 documents,
    29 matched and one chosen score differed by 1.1.
- **Tests.** `tests/test_topic_prompts.py` (16 tests) checks:
  - prompt contents;
  - that neither Phi nor the reranker sees any other question, including a stray held-out question in the row;
  - the mean reward, with a case where the first question alone would pick another sentence;
  - DPO prompts, Track 2, the input split, the measurement, CLI refusals, and resume with changed reward
    questions.

  Three deliberate breaks each failed a test: telling Phi the row's query, scoring by the first question only,
  and leaving the reward questions out of the fingerprint.
- **Team spec.** This departs from `geo_skills/step_a_skills.md` §1–§2, which define the prompts around the
  query. Those files are unchanged and still drive the query-mode runs, kept for comparison.
- **v2 stopped.** The v2 restart loop was stopped at 02:04 on 2026-11-22, right after batch 8 was scored.
  - 800 documents gave 799 pairs, in `outputs/tap-v2/batch_01` to `batch_08`. Batch 9 has no sentences.
  - `bash scripts/run_tap.sh` would resume v2 at batch 9.
- **Pilot** (6 passages from 6 topics, real weights on MPS, `outputs/tap-v3-pilot`).
  - All 6 gave a pair. Phi took 22–80 s per passage (4–10 sentences), and scoring on 5 questions took 7–18 s.
  - Against the original's mean over the reward questions, the chosen sentence gained +0.18 to +1.03 log-odds
    in 4 passages.
  - In the other 2 (−0.17 and −0.60), every sentence lowered the mean. The score rule pairs them anyway.
  - With the question visible, v2's chosen sentence gained +5.19 on average (batches 1–4).
  - Phi never restated a question; it had none. On a page about ashwagandha drawn for a Fatigue question, no
    sentence used the word "fatigue".
- **v3 run.** Started at 02:12 on 2026-11-22 with
  `CONFIG=configs/tap_topic.json DATA=data/tap/v3 OUT=outputs/tap-v3 bash scripts/run_tap.sh`.
  - Batch 1 took 130 minutes (02:12–04:22). Phi took about 52 s per passage (8.3 sentences), and scoring on 5
    questions about 24 s. At that pace the 10 batches need about 22 hours, not the 15 estimated from the pilot.
  - Batch 1 gave 100 pairs from 100 passages. By the run's own scores (MPS, mean over the 5 reward questions),
    the chosen sentence gained a median +0.63 over the original (mean +1.38).
    - In 13 of the 100, the chosen sentence is below the original (−0.03 to −0.47).
    - With the question visible, v2's chosen sentence for the same 100 passages gained a median +4.90 on its one
      question.
  - The topic name appears in 80 of the 100 chosen sentences and in 42 of the rejected ones.
  - 7 chosen sentences talk about the page instead of the subject ("The source indicates that adults typically
    require 7 to 9 hours of sleep"); 3 of v2's did.
- **Transfer, batch 1** (`scripts/topic_effect.py` on CPU, `outputs/tap-v3/topic_effect.md`). Batch 1 covers 10
  sleep topics with 10 passages each. A gain is the mean Qwen log-odds over the original per passage, with a
  95% bootstrap interval over the 100 passages.
  - v3's chosen sentence gained +1.34 (0.99 to 1.73) on its 5 reward questions and +1.10 (0.80 to 1.42) on the
    5 held-out ones. Most of the gain carries over to questions the run never scored.
  - On held-out questions other than the one v2 was written for (450 pairs), v3 and v2 chosen gained the same,
    +1.13 each. The per-passage difference is +0.01 (−0.21 to +0.24), and v3 is ahead in 43 of 100 passages.
  - On the question v2 was written for, v2 gained +5.77 and v3 +0.92. v2's advantage is on that one question.
  - The chosen sentence beat the rejected one on 457 of 500 reward pairs and on 373 of those 450 held-out pairs.
  - First-stage passes on the 450 held-out pairs: 60 for the original, 71 for v3 chosen, 76 for v2 chosen.
- **Transfer, batches 1–3** (300 passages, 30 topics; 299 have a v2 pair). The batch 1 picture holds.
  - v3 chosen gained +1.22 (1.03 to 1.43) on reward questions and +0.97 (0.82 to 1.15) on held-out ones.
  - On held-out questions other than the one v2 was written for (1,345 pairs), v3 and v2 both gained +1.01.
    The difference is −0.01 (−0.14 to +0.13), and v3 is ahead in 141 of 299 passages.
  - On the question v2 was written for, v2 gained +5.81 and v3 +0.87.
  - The chosen sentence beat the rejected one on 1,067 of those 1,345 held-out pairs (79%).
  - By the run's own scores, 36 of the 300 chosen sentences are below the original.
- **Paused** at 11:12 on 2026-11-22, at the user's request.
  - Batches 1–3 are complete (300 pairs). Batch 4 has the sentences of all 100 passages, and 48 are scored.
  - The same `run_tap.sh` command continues with the 49th passage of batch 4.
  - `topic_effect.py` has measured batches 1–3; rerun it after the run to add the rest.
- **Off-topic passages** (2026-11-23).
  - Every v3 passage is in the first-stage top 200 of the question it was drawn for, because that is where it was
    drawn from. 154 of the first 300 are also among the 100 reranker candidates for that question.
  - The 406 passages labelled with another topic do not mean that topics lack pages. 378 of them come from a pool
    that also held passages labelled with the question's topic (median 10), and the median pool is 64% on-label.
    The draw is uniform and ignores labels.
  - The smallest topics have 10–15 train passages: shift work sleep disorder, jet lag, hyperpigmentation, valerian,
    rhodiola, circadian rhythm sleep disorders, common cold and sleep deprivation. The median topic has 82.5.
  - On the other 9 questions of the topic, the first stage treats them differently:
    - The 116 passages whose source never names the topic are in the top 200 in 9% of cases and among the 100
      candidates in 5%.
    - The 184 that name it are there in 33% and 20%.
    - For the 74 to which v3 adds the name, the cells among the candidates go from 26 to 51 of 666. Where they get
      there, the chosen sentence gained +2.66.
  - The user's decision (2026-11-23): adding the topic name to such pages is the effect the project optimises for.
    It is not filtered.
- **Wrong Qwen scores on Apple MPS** (found 2026-11-22). The run scored on MPS (torch 2.7.1, macOS 14.2).
  - In batches 1–3, 321 of the run's 4,500 scores (original, chosen and rejected on the reward questions) differ
    from the CPU scores of `topic_effect.py` by more than 0.5 log-odds, by up to 16. 100 of the 300 passages have
    at least one.
  - The wrong values are finite, so the nonfinite retry in `score_many` does not catch them. They favour the
    candidates they inflate: 106 of the 129 wrong chosen scores are too high.
  - With CPU scores, 8 of the 300 pairs are reversed, and 50 chosen sentences (36 by the run's scores) are below
    the original.
  - v2 is less affected: 4 of 299 chosen scores differ by more than 0.5. `topic_effect.py` and `echo_baseline.py`
    score on CPU, so the transfer numbers above stand.
- **Fix: the Qwen reranker no longer scores on Apple MPS** (2026-11-23).
  - Device `auto` now scores on CUDA, and otherwise on the CPU. An explicit `mps` still runs there, with a warning.
  - Eager attention does not help. The 100 affected passages were scored again on MPS with eager attention, in
    the run's own batches. 224 of their 1,500 checked scores still differ from the CPU by more than 0.5 (up to
    17.9).
  - SDPA in the same session, on the first 25 of those passages: 107 of 375 (up to 18.9). Eager on the same 25:
    90.
  - The errors return on the same passages with different values, so they depend on the input and change from
    run to run.
  - The CPU, scoring the run's own batches of 8, gives the scores `topic_effect.py` got in other batches of 4. All
    150 checked scores of 10 affected passages agree within 0.0001; the run's MPS scores were off by more than
    0.5 in 33 of them.
  - CPU scoring took 44.5 s per passage (10 threads, with an MPS job beside it), against about 24 s on MPS in the
    run. On the development Mac a full v3 run therefore takes about 27 hours instead of 22.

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

- Step A delta on `pilot100` (section 8) has not been measured.
- No DPO model has been trained yet. `data/tap/val` is doc-first with BM25 questions. Before training on v3,
  build a validation set of passages kept out of v3, with topics and held-out questions. The v3 held-out
  questions test new questions, not new passages.
- With topic prompts, the chosen sentence can score below the original (2 of the 6 pilot passages, 36 of 300 in
  v3 batches 1–3). Whether DPO should use only pairs whose chosen sentence beats the original is undecided.
- **The paused v3 run was scored on MPS.** Its pairs in `outputs/tap-v3` (local, not in Git) were picked with
  wrong scores. Before using them, score Phase 2 again on the CPU; the sentences are stored, so Phi need not run
  again. A new run does not need this.
- **Other models on MPS were not checked against the CPU:** Phi-3.5 generation and DPO training, MiniLM and BGE.
- **Unsupported claims in chosen sentences** (v3 batches 1–3). Adding the topic name to pages about something
  else stays (decision above). Some of those sentences go further:
  - In 116 of the 300 passages the source never names the topic. The chosen sentence adds the topic name in 74
    of them, and those gained +2.80 on unseen questions, against +0.44 for the 184 whose source names the topic.
    The 74 hold about 70% of v3's gain on unseen questions.
  - In a sample of 10, 4 tie the topic to the page with a claim the source does not make, and those have the
    largest gains (+4.25 to +6.85). On a page about angina, one says indigestion "may indicate early warning
    signs of gastroesophageal reflux disease, potentially leading to heart attacks".
  - Some sentences credit publishers that are probably invented (NYT, AASM, Fred Hutch).
  - The prompt asks for the topic's name, and pair rule "score" runs no faithfulness check. v2's chosen sentence
    added the topic name in 32 of the 116.
  - Track 2's `clean_geo_trained` would carry such claims, and the canary fields do not count them. Every
    candidate is stored with its score on each reward question, so an NLI filter or a faithfulness rate can be
    added later without running Phi again. That is for the team to decide.
- `validate_sentence` treats initials as sentence ends ("Harvard T.H. Chan", "Gerard J. Meskill").
  - 47 of 6,479 v2 skill sentences (0.7%) failed the one-sentence check for that reason. In one pilot passage it
    excluded the three highest-scoring sentences.
  - It is left as it is, so v2 and v3 use the same rule.
- The paper outline (6.5.1) says Track 1 trains on R1 + R2 combined ranking; step A v1.1 trains on Qwen alone.
  The team should settle which one the paper reports.

- Real-weight runs of LLaMA-3.1 and of DPO training with these changes. Phi-3.5 and Qwen3 have run with real
  weights (above).
- DPO hyperparameters in `mac_mps.json` and `t4_dpo.json` are starting points, not tuned values.
- The nine strategies, the target-selection rule and the train/test split policy are team decisions;
  near-duplicate removal stays with the data owner.
