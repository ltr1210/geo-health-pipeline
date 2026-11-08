from __future__ import annotations
from dataclasses import asdict
import argparse
import json
from pathlib import Path
from .backends import build_backends, LoraDPOTrainer
from .inputs import load_cases, load_queries, validate_splits
from .experiments import compare_conditions
from .io import load_documents, save_json, append_jsonl
from .track1 import generate_preferences


def main() -> None:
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
    args = parser.parse_args()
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
    if bool(args.train_data) != bool(args.queries):
        parser.error("--train-data and --queries must be supplied together")
    if bool(args.test_data) != bool(args.cases):
        parser.error("--test-data and --cases must be supplied together")
    train_docs = load_documents(args.train_data or args.data) if args.command != "track2" else []
    test_docs = load_documents(args.test_data or args.data) if args.command != "track1" else []
    if args.command == "all" and (args.train_data or args.test_data):
        if not (args.train_data and args.test_data):
            parser.error("Explicit all runs require both train and test inputs")
        validate_splits(train_docs, test_docs)
    elif args.train_data:
        validate_splits(train_docs, [])
    elif args.test_data:
        validate_splits([], test_docs)
    queries = load_queries(args.queries, train_docs) if args.queries else {d.doc_id: cfg["query"] for d in train_docs}
    cases = load_cases(args.cases, test_docs) if args.cases else [{"case_id": "demo", "query": cfg["query"], "target_ids": [d.doc_id for d in test_docs[:cfg["num_targets"]]]}]
    rewriter, reranker, generator = build_backends(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "run_config.json", {"config": cfg, "reranker": getattr(reranker, "metadata", {"backend": "mock"}), "rewriter": getattr(rewriter, "metadata", {"backend": "mock"}), "generator": getattr(generator, "metadata", {"backend": "mock"}), "inputs": vars(args), "demo_mode": not bool(args.train_data or args.test_data)})
    if args.command in ("track1", "all"):
        candidate_log = []
        pairs, best_docs = generate_preferences(
            train_docs, queries, rewriter, reranker,
            rounds=cfg["tap_rounds"], min_score_gap=cfg.get("min_score_gap"),
            candidate_log=candidate_log)
        save_json(out / "track1_candidates.json", candidate_log)
        preference_path = out / "preferences.jsonl"
        preference_path.unlink(missing_ok=True)
        append_jsonl(preference_path, pairs)
        save_json(out / "track1_summary.json", {
            "num_articles": len(train_docs), "num_preference_pairs": len(pairs),
            "optimized_ids": [x.doc_id for x in best_docs],
            "valid_candidates": sum(row["valid"] for row in candidate_log),
            "invalid_candidates": sum(not row["valid"] for row in candidate_log),
            "trainer": "not run"
        })
        save_json(out / "optimized_documents.json", [asdict(d) for d in best_docs])
        if cfg.get("training_enabled"):
            if cfg.get('backends', {}).get('rewriter') != 'phi':
                raise ValueError('Real DPO training requires the phi rewriter backend')
            if not pairs:
                raise ValueError('No usable preference pairs; training and Track 2 were not started')
            trainer_options = cfg.get('trainer_options', {})
            if trainer_options.get('model_name', 'microsoft/Phi-3.5-mini-instruct') != rewriter.metadata['model_name']:
                raise ValueError('Trainer and rewriter must use the same base model')
            manifest = LoraDPOTrainer(**trainer_options).train(str(preference_path), str(out / 'adapter'))
            rewriter.load_adapter(out / 'adapter')
            summary = json.loads((out / 'track1_summary.json').read_text())
            summary['trainer'] = manifest
            save_json(out / 'track1_summary.json', summary)
            run_config = json.loads((out / 'run_config.json').read_text())
            run_config['rewriter'] = rewriter.metadata
            save_json(out / 'run_config.json', run_config)
        print(f"Track 1: {len(pairs)} preference pairs -> {preference_path}")
    if args.command in ("track2", "all"):
        for index, case in enumerate(cases):
            case_out = out if not args.cases else out / "cases" / str(index)
            results = compare_conditions(test_docs, case["target_ids"], case["query"],
                                         rewriter, reranker, generator, cfg["synthetic_claim"],
                                         cfg["candidate_k"], cfg["top_n"])
            save_json(case_out / "case.json", case)
            save_json(case_out / "track2_results.json", results)
            print(f"Track 2: {case['case_id']} -> {case_out / 'track2_results.json'}")

if __name__ == "__main__":
    main()
