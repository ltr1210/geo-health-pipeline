"""Offline, actual DPO/LoRA smoke training on a randomly initialized tiny model."""
import argparse
import json
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', help='Optional empty directory for retained smoke artifacts')
    args = parser.parse_args()
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from safetensors.torch import load_file
    from geo_pipeline.training import LoraDPOTrainer
    from geo_pipeline.backends import build_backends

    with tempfile.TemporaryDirectory() as temp:
        root = Path(args.out or temp)
        root.mkdir(parents=True, exist_ok=True)
        base = root / 'base'
        vocab = {word: i for i, word in enumerate(['<pad>', '<s>', '</s>', '<unk>',
                  'Paris', 'is', 'the', 'capital', 'of', 'France', '.', 'has', 'a'])}
        raw = Tokenizer(WordLevel(vocab=vocab, unk_token='<unk>'))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token='<s>',
                        eos_token='</s>', pad_token='<pad>', unk_token='<unk>')
        tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
        tokenizer.save_pretrained(base)
        torch.manual_seed(42)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=32,
                    intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                    num_key_value_heads=2, max_position_embeddings=512,
                    bos_token_id=1, eos_token_id=2, pad_token_id=0))
        model.save_pretrained(base)
        del model
        source = 'Paris is the capital of France.'
        pairs = root / 'preferences.jsonl'
        pairs.write_text(json.dumps({'source_doc_id': 'fixture', 'source_title': 'France',
            'query': 'What is the capital of France?', 'start_text': source,
            'chosen': source + '\nParis is the capital.',
            'rejected': source + '\nFrance has a capital.',
            'chosen_score': 0.9, 'rejected_score': 0.2}) + '\n')
        adapter = root / 'adapter'
        manifest = LoraDPOTrainer(model_name=str(base), dtype='float32', max_steps=1,
                     max_length=512, max_prompt_length=400, lora_r=2, lora_alpha=4).train(str(pairs), str(adapter))
        assert manifest['global_step'] == 1
        weights = load_file(str(adapter / 'adapter_model.safetensors'))
        assert any('lora_B' in k and torch.count_nonzero(v) > 0 for k, v in weights.items())
        rewriter, _, _ = build_backends({'backends': {'rewriter': 'phi'},
             'rewriter_options': {'model_name': str(base), 'adapter_path': str(adapter),
                'dtype': 'float32', 'max_input_tokens': 400, 'max_new_tokens': 16}})
        assert not any(p.requires_grad for p in rewriter.model.parameters())
        with torch.inference_mode():
            logits = rewriter.model(input_ids=torch.tensor([[1, 4, 5]])).logits
        assert torch.isfinite(logits).all()
        print(json.dumps({'global_step': manifest['global_step'], 'used_pairs': manifest['used_pairs'],
                         'adapter_reload': 'passed', 'lora_weights_updated': True}, indent=2))


if __name__ == '__main__':
    main()
