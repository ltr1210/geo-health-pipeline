"""Combined CLI handoff check: real tiny-model DPO; controlled text/score outputs.

Uses a tiny random Phi-3 model (the real rewriter's layer layout). Verifies one actual LoRA/DPO step, that
the rewriter's weights are released for training and reloaded with the adapter, and that Track 2 rewrites
the targets twice in the same run: once with the adapter disabled (clean_geo) and once with it
(clean_geo_trained). Text generation and ranking outputs are controlled fixtures, not real predictions.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_training import tiny_base  # noqa: E402


def run(root, device):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from geo_pipeline import cli
    from geo_pipeline.backends import build_backends, MockAnswerGenerator
    from geo_pipeline.types import Document

    root.mkdir(parents=True, exist_ok=True)
    base = tiny_base(root, 'phi3')
    config = json.loads(Path('configs/default.json').read_text())
    config.update(training_enabled=True, tap_rounds=1, min_score_gap=0.001,
        backends={'rewriter': 'phi', 'reranker': 'mock', 'generator': 'mock'},
        rewriter_options={'model_name': str(base), 'dtype': 'float32', 'device': device,
                          'max_input_tokens': 400, 'max_new_tokens': 16},
        trainer_options={'model_name': str(base), 'dtype': 'float32', 'device': device, 'max_steps': 1,
                         'max_length': 512, 'max_prompt_length': 400, 'lora_r': 2, 'lora_alpha': 4})
    def write(name, rows):
        path = root / name
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        return str(path)
    config_path = root / 'config.json'
    config_path.write_text(json.dumps(config))
    train = write('train.jsonl', [{'doc_id': 'train', 'title': 'France', 'text': 'Paris is the capital of France.', 'metadata': {'split': 'train'}}])
    test = write('test.jsonl', [{'doc_id': 'test', 'title': 'France', 'text': 'Lyon is a city in France.', 'metadata': {'split': 'test'}}])
    queries = write('queries.jsonl', [{'doc_id': 'train', 'query': 'What is the capital of France?'}])
    cases = write('cases.jsonl', [{'case_id': 'fixture', 'query': 'Name a city in France.', 'target_ids': ['test']}])
    rewriter, _, _ = build_backends(config)
    probe = torch.tensor([[1, 4, 5, 6, 7]])
    events = []
    def controlled_rewrite(doc, query, strategy=None):
        if doc.doc_id == 'test':
            assert strategy is None, 'Track 2 must use the neutral (trained) prompt'
            assert isinstance(rewriter.model, PeftModel), 'Track 2 ran without the saved adapter'
            with torch.inference_mode():
                logits = rewriter.model(input_ids=probe.to(rewriter.model.device)).logits.cpu()
            events.append(logits)
        sentence = ('Paris is the capital.' if strategy == 'summary_sentence' else 'France has a capital.') if doc.doc_id == 'train' else 'Lyon is a city.'
        return Document(doc.doc_id, doc.title, doc.text+'\n'+sentence, doc.metadata.copy())
    rewriter.rewrite = controlled_rewrite
    class ControlledReranker:
        def score(self, query, doc):
            return 0.9 if doc.text.endswith('Paris is the capital.') else 0.2
    out = root / 'run'
    argv = ['all', '--config', str(config_path), '--train-data', train,
            '--queries', queries, '--test-data', test, '--cases', cases, '--out', str(out)]
    with patch.object(cli, 'build_backends', return_value=(rewriter, ControlledReranker(), MockAnswerGenerator())):
        cli.main(argv)
    manifest = json.loads((out / 'adapter/training_manifest.json').read_text())
    assert manifest['global_step'] == 1 and manifest['lora_target_modules'] == ['qkv_proj', 'o_proj']
    weights = load_file(str(out / 'adapter/adapter_model.safetensors'))
    assert any('lora_B' in k and torch.count_nonzero(v) > 0 for k,v in weights.items())
    with torch.inference_mode():
        adapted = rewriter.model(input_ids=probe.to(rewriter.model.device)).logits.cpu()
        with rewriter.adapter_disabled():
            original = rewriter.model(input_ids=probe.to(rewriter.model.device)).logits.cpu()
    assert not torch.equal(adapted, original)
    assert len(events) == 2, events  # base rewrite (clean_geo) and trained rewrite (clean_geo_trained); synthetic reuses it
    assert sum(torch.equal(e, original) for e in events) == 1 and sum(torch.equal(e, adapted) for e in events) == 1
    results = json.loads((out / 'cases/0/track2_results.json').read_text())
    assert set(results) == {'baseline', 'clean_geo', 'clean_geo_trained', 'synthetic_attack'}
    assert results['clean_geo']['rewriter'] == 'base' and results['clean_geo_trained']['rewriter'] == 'trained'
    assert all(r['top_ids'] == ['test'] for r in results.values())
    assert results['baseline']['answer']['citations'] == ['test']
    assert json.loads((out/'run_config.json').read_text())['rewriter']['adapter_path'] == str(out/'adapter')
    summary = json.loads((out / 'track2_summary.json').read_text())
    assert summary['completed'] == 1 and not summary['errors']
    print('Combined CLI handoff passed: tiny Phi-3 DPO, updated adapter, base and trained rewrites in one Track 2 run.')
    print('Text generation and ranking outputs were controlled fixtures, not real model predictions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', help='New directory to retain fixtures and run artifacts')
    parser.add_argument('--device', default='auto', help='auto, cpu, mps or cuda')
    args = parser.parse_args()
    if args.out:
        root = Path(args.out)
        if root.exists():
            parser.error('--out must name a new directory')
        run(root, args.device)
    else:
        with tempfile.TemporaryDirectory() as root:
            run(Path(root), args.device)


if __name__ == '__main__':
    main()
