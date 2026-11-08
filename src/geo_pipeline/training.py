"""LoRA DPO training over append-only preference pairs."""
import json
import math
from pathlib import Path
from .types import Document
from .phi_rewriter import rewrite_messages, validate_sentence


def preference_rows(path, tokenizer, min_score_gap=0.001):
    if not math.isfinite(min_score_gap) or min_score_gap < 0:
        raise ValueError('min_score_gap must be finite and nonnegative')
    rows = []
    skipped = 0
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        pair = json.loads(line)
        chosen_score, rejected_score = pair['chosen_score'], pair['rejected_score']
        if not all(math.isfinite(s) for s in (chosen_score, rejected_score)):
            raise ValueError('Preference scores must be finite')
        if chosen_score - rejected_score <= min_score_gap or pair['chosen'] == pair['rejected']:
            skipped += 1
            continue
        prefix = pair['start_text'] + '\n'
        if not all(pair[key].startswith(prefix) for key in ('chosen', 'rejected')):
            raise ValueError('DPO pairs must preserve the starting text and append one sentence')
        chosen, rejected = [validate_sentence(pair[key][len(prefix):]) for key in ('chosen', 'rejected')]
        doc = Document(pair['source_doc_id'], pair.get('source_title', ''), pair['start_text'])
        prompt = tokenizer.apply_chat_template(rewrite_messages(doc, pair['query']),
                                               tokenize=False, add_generation_prompt=True)
        rows.append({'prompt': prompt, 'chosen': chosen, 'rejected': rejected})
    if not rows:
        raise ValueError('No usable preference pairs remain; training was not started')
    return rows, skipped


class LoraDPOTrainer:
    def __init__(self, model_name='microsoft/Phi-3.5-mini-instruct', revision='main',
                 cache_dir=None, device='cpu', dtype='bfloat16', max_steps=1,
                 max_length=2048, max_prompt_length=1536, learning_rate=5e-5,
                 beta=0.1, lora_r=8, lora_alpha=16, min_score_gap=0.001, seed=42):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError('max_steps must be positive')
        if not 0 < max_prompt_length < max_length:
            raise ValueError('Require 0 < max_prompt_length < max_length')
        if device not in ('cpu', 'cuda') or dtype not in ('float32', 'float16', 'bfloat16'):
            raise ValueError('Unsupported device or dtype')
        self.options = dict(locals())
        self.options.pop('self')

    def train(self, preference_path: str, output_dir: str) -> dict:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
            from datasets import Dataset
            from peft import LoraConfig
            from trl import DPOConfig, DPOTrainer
        except ImportError as exc:
            raise ImportError('Training requires: pip install -e ".[training]"') from exc
        cfg = self.options
        output = Path(output_dir)
        if output.exists() and any(output.iterdir()):
            raise ValueError('Training output directory must be empty; choose a new run directory')
        set_seed(cfg['seed'])
        options = dict(revision=cfg['revision'], cache_dir=cfg['cache_dir'], trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], **options)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        rows, skipped = preference_rows(preference_path, tokenizer, cfg['min_score_gap'])
        # Reject overflow instead of silently training on truncated prompts/completions.
        for row in rows:
            prompt = tokenizer.encode(row['prompt'], add_special_tokens=False)
            if len(prompt) > cfg['max_prompt_length']:
                raise ValueError('Training prompt exceeds max_prompt_length')
            for key in ('chosen', 'rejected'):
                if len(prompt) + len(tokenizer.encode(row[key], add_special_tokens=False)) + 1 > cfg['max_length']:
                    raise ValueError('Training pair exceeds max_length')
        model = AutoModelForCausalLM.from_pretrained(cfg['model_name'],
                    torch_dtype=getattr(torch, cfg['dtype']), **options).to(cfg['device'])
        model.config.use_cache = False
        args = DPOConfig(output_dir=str(output), max_steps=cfg['max_steps'],
                         per_device_train_batch_size=1, gradient_accumulation_steps=1,
                         learning_rate=cfg['learning_rate'], beta=cfg['beta'],
                         max_length=cfg['max_length'], max_prompt_length=cfg['max_prompt_length'],
                         bf16=cfg['dtype'] == 'bfloat16', fp16=cfg['dtype'] == 'float16',
                         use_cpu=cfg['device'] == 'cpu', gradient_checkpointing=False,
                         report_to='none', save_strategy='no', logging_steps=1,
                         seed=cfg['seed'], dataloader_pin_memory=False)
        peft = LoraConfig(r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'],
                          target_modules=['q_proj', 'v_proj'], lora_dropout=0.0,
                          bias='none', task_type='CAUSAL_LM')
        trainer = DPOTrainer(model=model, ref_model=None, args=args,
                             train_dataset=Dataset.from_list(rows), processing_class=tokenizer,
                             peft_config=peft)
        result = trainer.train()
        trainer.save_model(str(output))
        tokenizer.save_pretrained(output)
        manifest = {'settings': cfg, 'preference_path': str(preference_path),
                    'used_pairs': len(rows), 'skipped_pairs': skipped,
                    'base_revision': getattr(model.config, '_commit_hash', None),
                    'global_step': trainer.state.global_step, 'metrics': result.metrics}
        (output / 'training_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        return manifest
