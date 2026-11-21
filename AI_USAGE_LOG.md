# AI usage log

Course requirement: every AI-generated code segment records its purpose, a modification log and a
human-in-the-loop review. The 0.1.0 code is the original author's; the entries below cover 0.2.0, generated
with Claude Code on 2026-11-16 and described item by item in CHANGELOG.md. A second pass the same day fixed the 13 findings of an independent review
(see "Independent review" in CHANGELOG.md). A third pass the same day merged Jacky's upstream commit 0c5e144
into this work (see "Merged with Jacky's update" in CHANGELOG.md). Jacky's own changes are not listed here; the merge
resolution, batch resume, loader checks, dtype rules, MPS probe split and reranker logits fix are AI-generated
and listed below. A fourth pass on 2026-11-20 merged Terry's 6a30eb4, built the shared corpus and implemented the step A skills (see CHANGELOG.md).

| file | purpose | change in 0.2.0 | human review |
|---|---|---|---|
| src/geo_pipeline/devices.py | device and dtype choice, MPS crash probe, model loading | new; merge: dtype rules, probe split (float32/float16 vs bfloat16) | pending |
| src/geo_pipeline/textutils.py | sentence validation, passages, sentence insertion | new | pending |
| src/geo_pipeline/training.py | LoRA DPO | architecture-aware LoRA targets, devices, insert positions, new options; merge: bfloat16-on-MPS check | pending |
| src/geo_pipeline/qwen_reranker.py | frozen reranker | log-odds scores, truncation reporting, device auto, dtype; merge: last-position logits, dtype auto | pending |
| src/geo_pipeline/llama_generator.py | answer generator | lenient citation parsing, device auto, direct-to-device loading; merge: dtype auto | pending |
| src/geo_pipeline/phi_rewriter.py | rewriter | neutral prompt, insert positions, adapter toggle, release/reload, too-long skip | pending |
| src/geo_pipeline/track1.py | TAP pair generation | per-document callback, resume skip, truncation guard, too-long skip; merge: progress lines with resume | pending |
| src/geo_pipeline/retrieval.py | BM25 | inverted index with exact replacement scoring | pending |
| src/geo_pipeline/track2.py | search pipeline | index reuse, score cache, full rankings, canary matching | pending |
| src/geo_pipeline/experiments.py | Track 2 conditions | base vs trained conditions, failure isolation | pending |
| src/geo_pipeline/cli.py | runner | passages, resume, staged memory, per-case errors, summaries; merge: resumable `--batch-size` | pending |
| src/geo_pipeline/io.py, inputs.py, types.py, backends.py | contracts and factories | durable JSONL, schema checks, new result fields, lazy generator; merge: checks around metadata folding, device wrappers | pending |
| tests/*, scripts/check_training.py, scripts/check_pipeline.py | verification | new and updated tests; tiny Phi-3 checks; merge: batch, loader, probe, dtype and logits tests | pending |
| src/geo_pipeline/checks.py, skills.py, track1_step_a.py | step A checks, skill loader, pairing | new (2026-11-20) | pending |
| src/geo_pipeline/hybrid_retrieval.py, reranker_ensemble.py, bge_reranker.py, track2.py | Terry's retrieval and rerankers | merge: HybridIndex, ensemble fuse/caching, BGE truncation report | pending |
| scripts/build_corpus.py, get_corpus.py, estimate_delta.py | corpus cleaning and access, delta | new (2026-11-20) | pending |
| configs/*.json | settings | real-data defaults, Mac and T4 configs; merge: resolved values, archive config passages and log-odds gap | pending |
