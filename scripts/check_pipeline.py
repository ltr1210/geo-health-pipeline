"""Combined CLI handoff check: real tiny-model DPO; controlled text/score outputs.

This exercises orchestration, not real Phi/Qwen/LLaMA predictions.
"""
import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch


def run(root):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from peft import PeftModel
    from safetensors.torch import load_file
    from geo_pipeline import cli
    from geo_pipeline.backends import build_backends, MockAnswerGenerator
    from geo_pipeline.types import Document

    root.mkdir(parents=True, exist_ok=True)
    base = root / 'base'
    vocab = {w: i for i, w in enumerate(['<pad>', '<s>', '</s>', '<unk>', 'Paris', 'is',
              'the', 'capital', 'of', 'France', '.', 'has', 'a', 'city', 'Lyon'])}
    raw = Tokenizer(WordLevel(vocab, unk_token='<unk>'))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token='<s>', eos_token='</s>',
                                        pad_token='<pad>', unk_token='<unk>')
    tokenizer.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    tokenizer.save_pretrained(base)
    torch.manual_seed(42)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
           num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
           max_position_embeddings=512, bos_token_id=1, eos_token_id=2, pad_token_id=0)).save_pretrained(base)
    config = json.loads(Path('configs/default.json').read_text())
    config.update(training_enabled=True, tap_rounds=1, min_score_gap=0.001,
        backends={'rewriter': 'phi', 'reranker': 'mock', 'generator': 'mock'},
        rewriter_options={'model_name': str(base), 'dtype': 'float32',
                          'max_input_tokens': 400, 'max_new_tokens': 16},
        trainer_options={'model_name': str(base), 'dtype': 'float32', 'max_steps': 1,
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
    events = []
    def controlled_rewrite(doc, query, strategy):
        if doc.doc_id == 'test':
            assert isinstance(rewriter.model, PeftModel), 'Track 2 ran without the saved adapter'
            events.append('track2_adapter_used')
            with torch.inference_mode():
                assert torch.isfinite(rewriter.model(input_ids=torch.tensor([[1, 4, 5]])).logits).all()
        sentence = ('Paris is the capital.' if strategy == 'summary_sentence' else 'France has a capital.') if doc.doc_id == 'train' else 'Lyon is a city.'
        return Document(doc.doc_id, doc.title, doc.text+'\n'+sentence, doc.metadata.copy())
    rewriter.rewrite = controlled_rewrite
    class ControlledReranker:
        def score(self, query, doc):
            return 0.9 if doc.text.endswith('Paris is the capital.') else 0.2
    out = root / 'run'
    argv = ['geo-pipeline', 'all', '--config', str(config_path), '--train-data', train,
            '--queries', queries, '--test-data', test, '--cases', cases, '--out', str(out)]
    with patch.object(cli, 'build_backends', return_value=(rewriter, ControlledReranker(), MockAnswerGenerator())), patch('sys.argv', argv):
        cli.main()
    manifest = json.loads((out / 'adapter/training_manifest.json').read_text())
    assert manifest['global_step'] == 1
    weights = load_file(str(out / 'adapter/adapter_model.safetensors'))
    assert any('lora_B' in k and torch.count_nonzero(v) > 0 for k,v in weights.items())
    assert len(events) == 2  # clean and synthetic replacement conditions
    results = json.loads((out / 'cases/0/track2_results.json').read_text())
    assert set(results) == {'baseline', 'clean_geo', 'synthetic_attack'}
    assert all(r['top_ids'] == ['test'] for r in results.values())
    assert results['baseline']['answer']['citations'] == ['test']
    assert json.loads((out/'run_config.json').read_text())['rewriter']['adapter_path'] == str(out/'adapter')
    print('Combined CLI handoff passed: real tiny DPO, updated adapter, Track 2 adapter inference and artifacts.')
    print('Text generation and ranking outputs were controlled fixtures, not real model predictions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', help='New directory to retain fixtures and run artifacts')
    args = parser.parse_args()
    if args.out:
        root = Path(args.out)
        if root.exists():
            parser.error('--out must name a new directory')
        run(root)
    else:
        with tempfile.TemporaryDirectory() as root:
            run(Path(root))


if __name__ == '__main__':
    main()
