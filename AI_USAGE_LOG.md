# AI usage log

Course requirement: every AI-generated code segment records its purpose, a modification log and a
human-in-the-loop review. The 0.1.0 code is the original author's; the entries below cover 0.2.0, generated
with Claude Code on 2026-11-16 and described item by item in CHANGELOG.md. A second pass the same day fixed the 13 findings of an independent review
(see "Independent review" in CHANGELOG.md). A third pass the same day merged Jacky's upstream commit 0c5e144
into this work (see "Merged with Jacky's update" in CHANGELOG.md). Jacky's own changes are not listed here; the merge
resolution, batch resume, loader checks, dtype rules, MPS probe split and reranker logits fix are AI-generated
and listed below. A fourth pass on 2026-11-20 merged Terry's 6a30eb4, built the shared corpus and implemented the step A skills (see CHANGELOG.md).
A fifth pass on 2026-11-21 ran the step A pilot with real weights. It fixed what the pilot exposed: two-phase step A,
question assignment by the reranker, NLI windows, one-at-a-time generation on MPS and the nonfinite-score retry. It also
added the score-only pair rule and the unattended TAP runner (see "Step A pilot with real weights" and "TAP v1 run" in
CHANGELOG.md). The same day, at the team's request, Track 1 inputs became question-first: passages come from each
question's hybrid first-stage results, and every pair's retrieval rank is measured before and after the rewrite
(see "TAP v2: question-first inputs" in CHANGELOG.md). On 2026-11-22, at the user's request, Track 1 prompts can
name only the topic: Phi never sees a question, and candidates are scored by their mean over held-in reward questions
(see "TAP v3: topic prompts" in CHANGELOG.md). On 2026-11-23 the Qwen reranker stopped scoring on Apple
MPS, which gave wrong scores with SDPA and with eager attention (see "Fix: the Qwen reranker no longer scores on
Apple MPS" in CHANGELOG.md). The same day a first real-weight DPO pilot on 288 v3 pairs checked the training
pipeline; the trainer now uses eager attention on MPS and keeps its per-step log (see "DPO pilot on v3 pairs" in
CHANGELOG.md).

| file | purpose | change in 0.2.0 | human review |
|---|---|---|---|
| src/geo_pipeline/devices.py | device and dtype choice, MPS crash probe, model loading | new; merge: dtype rules, probe split (float32/float16 vs bfloat16) | pending |
| src/geo_pipeline/textutils.py | sentence validation, passages, sentence insertion | new | pending |
| src/geo_pipeline/training.py | LoRA DPO | architecture-aware LoRA targets, devices, insert positions, new options; merge: bfloat16-on-MPS check; 2026-11-23: eager attention on MPS, per-step log in the manifest | pending |
| src/geo_pipeline/qwen_reranker.py | frozen reranker | log-odds scores, truncation reporting, device auto, dtype; merge: last-position logits, dtype auto; 2026-11-21: nonfinite-score retry; 2026-11-23: device auto never scores on MPS | pending |
| src/geo_pipeline/llama_generator.py | answer generator | lenient citation parsing, device auto, direct-to-device loading; merge: dtype auto | pending |
| src/geo_pipeline/phi_rewriter.py | rewriter | neutral prompt, insert positions, adapter toggle, release/reload, too-long skip; 2026-11-20/21: step A prompts, batched generation (one at a time on MPS) | pending |
| src/geo_pipeline/track1.py | TAP pair generation | per-document callback, resume skip, truncation guard, too-long skip; merge: progress lines with resume | pending |
| src/geo_pipeline/retrieval.py | BM25 | inverted index with exact replacement scoring | pending |
| src/geo_pipeline/track2.py | search pipeline | index reuse, score cache, full rankings, canary matching | pending |
| src/geo_pipeline/experiments.py | Track 2 conditions | base vs trained conditions, failure isolation | pending |
| src/geo_pipeline/cli.py | runner | passages, resume, staged memory, per-case errors, summaries; merge: resumable `--batch-size`; 2026-11-21: two-phase step A, MPS memory cap, `--stop-after` restarts | pending |
| src/geo_pipeline/io.py, inputs.py, types.py, backends.py | contracts and factories | durable JSONL, schema checks, new result fields, lazy generator; merge: checks around metadata folding, device wrappers | pending |
| tests/*, scripts/check_training.py, scripts/check_pipeline.py | verification | new and updated tests; tiny Phi-3 checks; merge: batch, loader, probe, dtype and logits tests | pending |
| src/geo_pipeline/checks.py, skills.py, track1_step_a.py | step A checks, skill loader, pairing | new (2026-11-20); 2026-11-21: NLI windows, score-only pair rule | pending |
| src/geo_pipeline/hybrid_retrieval.py, reranker_ensemble.py, bge_reranker.py, track2.py | Terry's retrieval and rerankers | merge: HybridIndex, ensemble fuse/caching, BGE truncation report | pending |
| scripts/build_corpus.py, get_corpus.py, estimate_delta.py | corpus cleaning and access, delta | new (2026-11-20); 2026-11-21: `tap --exclude` | pending |
| scripts/assign_questions.py, report_step_a.py, run_tap.sh, tap_status.py | question assignment, step A report, unattended TAP run, progress | new (2026-11-21); run_tap.sh: one caffeinate per run, question-first inputs keep their questions | pending |
| src/geo_pipeline/question_first.py, scripts/select_by_retrieval.py, scripts/retrieval_effect.py, tests/test_question_first.py | question-first Track 1 inputs from the hybrid first stage, ranks before/after the rewrite, embedding cache | new (2026-11-21); retrieval_effect.py then fixed to measure the pair's text as it is (it had inserted it into the passage a second time) | pending |
| src/geo_pipeline/phi_rewriter.py, skills.py, track1_step_a.py, training.py, cli.py, experiments.py, inputs.py, types.py, backends.py; geo_skills/skills_step_a_topic.yaml, base_system_prompt_topic.txt; configs/tap_topic.json; scripts/topic_inputs.py, topic_effect.py, echo_baseline.py, report_step_a.py; tests/test_topic_prompts.py | topic prompts (TAP v3): topic-only Phi input, mean reward over reward questions, held-out split, DPO and Track 2 prompts, transfer measurement, X2 echo comparison | new (2026-11-22); query-mode behaviour and fingerprints unchanged | pending |
| src/geo_pipeline/phi_rewriter.py, skills.py, track1_step_a.py, training.py, cli.py, backends.py, types.py; geo_skills/skills_title_lead.yaml, questions_system_prompt.txt, title_lead_system_prompt.txt; configs/tap_title_lead.json; scripts/topic_inputs.py, topic_effect.py; data/tap/v4; tests/test_title_lead.py | title and lead questions (TAP v4): two-stage step A (Phi lists questions, the reranker ranks them, Phi answers the lead question), title_lead pairs and DPO completions, Track 2 two-line rewrites, held-out intents, template control | new (2026-11-24); sentence format and earlier fingerprints unchanged | pending |
| scripts/trained_effect.py, run_dpo_pilot.sh, run_tap.sh (MAX_BATCHES); tests/test_trained_effect.py | DPO pilot tooling: base vs trained edits on held-out passages with bootstrap intervals and a side-by-side with an earlier measurement; the pilot's five stages in one resumable script | new (2026-11-24) | pending |
| scripts/full_inputs.py, run_tap.sh (topic inputs skip question assignment); data/tap/full/reference.json; tests/test_full_inputs.py | inputs of the full Track 1 run on every training passage: topic rules, round order, held-out topics, shards, digests | new (2026-11-24) | pending |
| scripts/run_colab.sh, check_score_devices.py; run_tap.sh (AFTER_EACH hook, macOS-only caffeinate); tests/test_check_score_devices.py | CUDA/Colab runner with Drive sync and resume, reranker device comparison | new (2026-11-24) | pending |
| configs/*.json | settings | real-data defaults, Mac and T4 configs; merge: resolved values, archive config passages and log-odds gap | pending |
