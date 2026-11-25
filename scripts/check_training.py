"""Offline, actual DPO/LoRA smoke training on randomly initialized tiny models.

Phi-3 is the default because it has the same layer layout as Phi-3.5-mini (fused qkv_proj), which is what
the real rewriter trains; LLaMA-style layers are checked too.
"""
import argparse
import json
import tempfile
from pathlib import Path


def tiny_base(root: Path, family: str) -> Path:
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, Phi3Config, Phi3ForCausalLM, PreTrainedTokenizerFast
    base = root / f'base-{family}'
    vocab = {word: i for i, word in enumerate(['<pad>', '<s>', '</s>', '<unk>', 'Paris', 'is', 'the',
                                                 'capital', 'of', 'France', '.', 'has', 'a', 'city', 'Lyon'])}
    raw = Tokenizer(WordLevel(vocab=vocab, unk_token='<unk>'))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token='<s>', eos_token='</s>',
                                        pad_token='<pad>', unk_token='<unk>')
    tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    tokenizer.save_pretrained(base)
    torch.manual_seed(42)
    sizes = dict(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                 num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512,
                 bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = Phi3ForCausalLM(Phi3Config(**sizes)) if family == 'phi3' else LlamaForCausalLM(LlamaConfig(**sizes))
    model.save_pretrained(base)
    return base


def check(root: Path, family: str, device: str) -> dict:
    import torch
    from safetensors.torch import load_file
    from geo_pipeline.training import LoraDPOTrainer
    from geo_pipeline.backends import build_backends
    base = tiny_base(root, family)
    source = 'Paris is the capital of France.'
    pairs = root / f'preferences-{family}.jsonl'
    pairs.write_text(json.dumps({'source_doc_id': 'fixture', 'source_title': 'France',
        'query': 'What is the capital of France?', 'start_text': source,
        'chosen': source + '\nParis is the capital.',
        'rejected': source + '\nFrance has a capital.',
        'chosen_score': 2.2, 'rejected_score': -1.4, 'insert_position': 'end', 'score_type': 'logit'}) + '\n')
    adapter = root / f'adapter-{family}'
    manifest = LoraDPOTrainer(model_name=str(base), dtype='float32', device=device, max_steps=1,
                              max_length=512, max_prompt_length=400, lora_r=2, lora_alpha=4,
                              min_score_gap=0.1).train(str(pairs), str(adapter))
    assert manifest['global_step'] == 1
    expected = ['qkv_proj', 'o_proj'] if family == 'phi3' else ['q_proj', 'v_proj']
    assert manifest['lora_target_modules'] == expected, manifest['lora_target_modules']
    weights = load_file(str(adapter / 'adapter_model.safetensors'))
    assert any('lora_B' in k and torch.count_nonzero(v) > 0 for k, v in weights.items())
    rewriter, _, _ = build_backends({'backends': {'rewriter': 'phi'},
         'rewriter_options': {'model_name': str(base), 'adapter_path': str(adapter), 'device': device,
            'dtype': 'float32', 'max_input_tokens': 400, 'max_new_tokens': 16}})
    assert rewriter.has_adapter and not any(p.requires_grad for p in rewriter.model.parameters())
    ids = torch.tensor([[1, 4, 5, 6, 7]], device=rewriter.model.device)
    with torch.inference_mode():
        adapted = rewriter.model(input_ids=ids).logits
        with rewriter.adapter_disabled():
            original = rewriter.model(input_ids=ids).logits
    assert torch.isfinite(adapted).all() and not torch.equal(adapted, original), 'adapter must change the outputs'
    return {'family': family, 'device': manifest['resolved_device'], 'global_step': manifest['global_step'],
            'lora_target_modules': manifest['lora_target_modules'], 'used_pairs': manifest['used_pairs'],
            'adapter_reload': 'passed', 'base_vs_adapter_outputs_differ': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', help='Optional empty directory for retained smoke artifacts')
    parser.add_argument('--arch', choices=['phi3', 'llama', 'both'], default='both')
    parser.add_argument('--device', default='auto', help='auto, cpu, mps or cuda')
    args = parser.parse_args()
    families = ['phi3', 'llama'] if args.arch == 'both' else [args.arch]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(args.out or temp)
        root.mkdir(parents=True, exist_ok=True)
        results = [check(root, family, args.device) for family in families]
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
