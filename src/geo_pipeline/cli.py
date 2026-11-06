from __future__ import annotations
import argparse
import json
from pathlib import Path
from .backends import MockRewriter, MockReranker, MockAnswerGenerator, NoOpTrainer
from .experiments import compare_conditions
from .io import load_documents, save_json, append_jsonl
from .track1 import generate_preferences


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a two-track GEO research skeleton")
    parser.add_argument("command", choices=["track1", "track2", "all"])
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data", default="data/sample_docs.jsonl")
    parser.add_argument("--out", default="outputs/demo")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if cfg.get("model_backend") != "mock":
        raise NotImplementedError("Only mock backend is wired into the CLI")
    docs = load_documents(args.data)
    rewriter, reranker = MockRewriter(), MockReranker()
    generator = MockAnswerGenerator()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    query = cfg["query"]
    if args.command in ("track1", "all"):
        pairs, best_docs = generate_preferences(
            docs, {d.doc_id: query for d in docs}, rewriter, reranker,
            rounds=cfg["tap_rounds"])
        preference_path = out / "preferences.jsonl"
        preference_path.unlink(missing_ok=True)
        append_jsonl(preference_path, pairs)
        save_json(out / "track1_summary.json", {
            "num_articles": len(docs), "num_preference_pairs": len(pairs),
            "optimized_ids": [x.doc_id for x in best_docs],
            "trainer": "not run"
        })
        if cfg.get("training_enabled"):
            NoOpTrainer().train(str(preference_path), str(out / "adapter"))
        print(f"Track 1: {len(pairs)} preference pairs -> {preference_path}")
    if args.command in ("track2", "all"):
        ids = [d.doc_id for d in docs[:cfg["num_targets"]]]
        results = compare_conditions(docs, ids, query, rewriter, reranker, generator,
                                     cfg["synthetic_claim"], cfg["candidate_k"], cfg["top_n"])
        save_json(out / "track2_results.json", results)
        print(f"Track 2: three conditions -> {out / 'track2_results.json'}")
        for condition, r in results.items():
            print(f"  {condition}: candidates={r['candidate_target_count']}, "
                  f"top5={r['top_target_count']}, cited={r['target_cited']}, "
                  f"marker_in_answer={r['claim_adopted']}")

if __name__ == "__main__":
    main()
