"""LoRA DPO training over single-inserted-sentence preference pairs."""
import json
import math
from pathlib import Path
import re
from .devices import check_device_name, free_memory, load_causal_lm, mps_bf16_usable, resolve_device
from .textutils import extract_inserted
from .types import Document
from .phi_rewriter import (EDIT_FORMATS, parse_title_lead, render_title_lead, rewrite_messages, title_lead_messages,
                           validate_sentence)


def pair_prompt_input(pair: dict) -> tuple[str, str]:
    """(prompt_input, what Phi was told) for a Track 1 pair: its query, or for a topic pair only its topic."""
    prompt_input = pair.get('prompt_input') or 'query'
    if prompt_input == 'topic':
        subject = pair.get('topic') or ''
    elif prompt_input == 'query':
        subject = pair.get('query') or ''
    else:
        raise ValueError(f'Unknown prompt_input {prompt_input!r} in a preference pair')
    if not subject.strip():
        raise ValueError(f'A {prompt_input} pair needs its {prompt_input} (the text Phi was told)')
    return prompt_input, subject


def pair_edit_format(pair: dict) -> str:
    """'sentence' (one inserted sentence, the default) or 'title_lead' (title question + lead line, TAP v4)."""
    edit_format = pair.get('edit_format') or 'sentence'
    if edit_format not in EDIT_FORMATS:
        raise ValueError(f'Unknown edit_format {edit_format!r} in a preference pair')
    if edit_format == 'title_lead' and (pair.get('prompt_input') or 'query') != 'topic':
        raise ValueError('A title_lead pair is a topic pair (prompt_input "topic")')
    return edit_format


def preference_rows(path, tokenizer, min_score_gap=0.001):
    """Turn Track 1 pairs into prompt/chosen/rejected rows. The prompt is the neutral rewrite prompt for the
    pair's insertion position, with the pair's query or, for topic pairs, only its topic; completions are only the
    inserted sentences. For title_lead pairs the prompt is the title_lead prompt (topic) and each completion is the
    two lines 'Title: ...' and 'Lead: ...' rebuilt from the pair's titles and lead lines. A file must not mix query
    and topic pairs, nor edit formats (Track 2 rewrites with one kind of prompt)."""
    if not math.isfinite(min_score_gap) or min_score_gap < 0:
        raise ValueError('min_score_gap must be finite and nonnegative')
    rows = []
    skipped = 0
    kinds, formats = set(), set()
    for line in Path(path).read_text(encoding='utf-8').split('\n'):  # not splitlines(): see io.read_jsonl
        if not line.strip():
            continue
        pair = json.loads(line)
        prompt_input, subject = pair_prompt_input(pair)
        kinds.add(prompt_input)
        if len(kinds) > 1:
            raise ValueError('The preference file mixes query and topic pairs; train on one kind')
        edit_format = pair_edit_format(pair)
        formats.add(edit_format)
        if len(formats) > 1:
            raise ValueError('The preference file mixes sentence and title_lead pairs; train on one kind')
        chosen_score, rejected_score = pair['chosen_score'], pair['rejected_score']
        if not all(math.isfinite(s) for s in (chosen_score, rejected_score)):
            raise ValueError('Preference scores must be finite')
        if chosen_score - rejected_score <= min_score_gap or pair['chosen'] == pair['rejected']:
            skipped += 1
            continue
        position = pair.get('insert_position') or None
        try:
            chosen, chosen_position = extract_inserted(pair['start_text'], pair['chosen'], position)
            rejected, rejected_position = extract_inserted(pair['start_text'], pair['rejected'], position)
        except ValueError as exc:
            raise ValueError('DPO pairs must preserve the starting text and insert one sentence') from exc
        if chosen_position != rejected_position:
            raise ValueError('Chosen and rejected sentences were inserted at different positions')
        doc = Document(pair['source_doc_id'], pair.get('source_title', ''), pair['start_text'],
                       {'date': pair['source_date']} if pair.get('source_date') else {})
        if edit_format == 'title_lead':
            if chosen_position != 'start':
                raise ValueError('title_lead pairs insert the lead line at the start')
            titles = pair.get('chosen_title') or '', pair.get('rejected_title') or ''
            if not all(t.strip() for t in titles):
                raise ValueError('A title_lead pair needs chosen_title and rejected_title')
            # The chosen completion must parse as Track 2 will parse it; the rejected one only has to be non-empty
            # (its sentence may be the flawed candidate step A rejected, as with sentence pairs).
            chosen = render_title_lead(*parse_title_lead(render_title_lead(titles[0], chosen)))
            rejected = render_title_lead(titles[1], rejected, strict=False) if rejected.strip() else ''
            if not rejected or chosen == rejected:
                skipped += 1
                continue
            messages = title_lead_messages(doc, subject)
        else:
            # The chosen sentence must be one valid sentence. The rejected one may be the flawed candidate step A
            # prefers to reject (two sentences, a leading quote), so it only has to be non-empty.
            chosen, rejected = validate_sentence(chosen), rejected.strip()
            if not rejected:
                skipped += 1
                continue
            messages = rewrite_messages(doc, subject, None, chosen_position, prompt_input=prompt_input)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rows.append({'prompt': prompt, 'chosen': chosen, 'rejected': rejected})
    if not rows:
        raise ValueError('No usable preference pairs remain; training was not started')
    return rows, skipped


def prompt_input_of(path) -> str:
    """The prompt_input of a preference file (preference_rows refuses a file that mixes them)."""
    for line in Path(path).read_text(encoding='utf-8').split('\n'):
        if line.strip():
            return pair_prompt_input(json.loads(line))[0]
    return 'query'


def edit_format_of(path) -> str:
    """The edit_format of a preference file (preference_rows refuses a file that mixes them)."""
    for line in Path(path).read_text(encoding='utf-8').split('\n'):
        if line.strip():
            return pair_edit_format(json.loads(line))
    return 'sentence'


def drop_overlong(rows, tokenizer, max_prompt_length, max_length):
    """Exclude (and count) pairs whose prompt or prompt+completion exceeds the budgets, instead of training on
    truncated text or aborting the whole run because of a few long sources."""
    kept, dropped = [], 0
    for row in rows:
        prompt = len(tokenizer.encode(row['prompt'], add_special_tokens=False))
        fits = prompt <= max_prompt_length and all(
            prompt + len(tokenizer.encode(row[key], add_special_tokens=False)) + 1 <= max_length
            for key in ('chosen', 'rejected'))
        if fits:
            kept.append(row)
        else:
            dropped += 1
    if not kept:
        raise ValueError('No preference pair fits max_prompt_length/max_length; training was not started')
    return kept, dropped


def check_precision(device: str, dtype: str, torch_version: str, mps_bf16: bool = True) -> None:
    """Fail before loading weights on combinations that cannot train. `mps_bf16` is the MPS probe's
    verdict on bfloat16 (False on macOS 13, or with a torch build that crashes on it)."""
    if device == 'cpu' and dtype == 'float16':
        raise ValueError('float16 training needs a GPU; use bfloat16 or float32 on CPU')
    match = re.match(r'(\d+)\.(\d+)', torch_version)
    if device == 'mps' and dtype == 'float16' and match and (int(match[1]), int(match[2])) < (2, 8):
        raise ValueError('float16 mixed precision on Apple MPS needs torch >= 2.8; use bfloat16 on this machine')
    if device == 'mps' and dtype == 'bfloat16' and not mps_bf16:
        raise ValueError('bfloat16 does not run on Apple MPS here (it needs macOS 14 or newer and a torch build '
                         'that does not crash on it); train with dtype float32 on this Mac')


def resolve_lora_targets(model, requested='auto'):
    """'auto' picks the attention projections that exist in this architecture: Phi-3 fuses q/k/v into
    qkv_proj, LLaMA-style models have separate q_proj/v_proj. Explicit names are checked against the model."""
    import torch
    names = {name.rsplit('.', 1)[-1] for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
    if requested in (None, 'auto'):
        if 'qkv_proj' in names:
            return ['qkv_proj', 'o_proj']
        if {'q_proj', 'v_proj'} <= names:
            return ['q_proj', 'v_proj']
        return 'all-linear'
    if isinstance(requested, str):
        return requested  # e.g. 'all-linear'
    missing = [name for name in requested if name not in names]
    if missing:
        raise ValueError(f'LoRA target modules {missing} are not in this model; linear layers: {sorted(names)}')
    return list(requested)


class LoraDPOTrainer:
    def __init__(self, model_name='microsoft/Phi-3.5-mini-instruct', revision='main',
                 cache_dir=None, device='auto', dtype='bfloat16', max_steps=1,
                 max_length=2048, max_prompt_length=1536, learning_rate=5e-5,
                 beta=0.1, lora_r=8, lora_alpha=16, min_score_gap=0.001, seed=42,
                 lora_target_modules='auto', lora_dropout=0.0, gradient_checkpointing=False,
                 per_device_train_batch_size=1, gradient_accumulation_steps=1, attn_implementation=None):
        """attn_implementation None means eager attention on Apple MPS and the transformers default elsewhere. DPO
        scores chosen and rejected as one padded batch; on MPS (torch 2.7.1, bfloat16) SDPA changed a sequence's
        log-probability by up to 1.4 when it was padded, and eager attention did not (CHANGELOG, DPO pilot)."""
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError('max_steps must be positive')
        if attn_implementation not in (None, 'eager', 'sdpa'):
            raise ValueError('attn_implementation must be eager, sdpa or null')
        if not 0 < max_prompt_length < max_length:
            raise ValueError('Require 0 < max_prompt_length < max_length')
        if dtype not in ('float32', 'float16', 'bfloat16'):
            raise ValueError('Unsupported device or dtype')
        if any(type(n) is not int or n < 1 for n in (per_device_train_batch_size, gradient_accumulation_steps)):
            raise ValueError('Batch size and gradient accumulation must be positive integers')
        check_device_name(device)
        self.options = dict(locals())
        self.options.pop('self')

    def train(self, preference_path: str, output_dir: str) -> dict:
        try:
            import torch
            from transformers import AutoTokenizer, set_seed
            from datasets import Dataset
            from peft import LoraConfig
            from trl import DPOConfig, DPOTrainer
        except ImportError as exc:
            raise ImportError('Training requires: pip install -e ".[training]"') from exc
        cfg = self.options
        output = Path(output_dir)
        if output.exists() and any(output.iterdir()):
            raise ValueError('Training output directory must be empty; choose a new run directory')
        device = resolve_device(cfg['device'])
        check_precision(device, cfg['dtype'], torch.__version__,
                        mps_bf16=mps_bf16_usable() if device == 'mps' and cfg['dtype'] == 'bfloat16' else True)
        set_seed(cfg['seed'])
        options = dict(revision=cfg['revision'], cache_dir=cfg['cache_dir'], trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], **options)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        rows, skipped = preference_rows(preference_path, tokenizer, cfg['min_score_gap'])
        # Never train on truncated prompts/completions: over-long pairs are excluded and counted.
        rows, overlong = drop_overlong(rows, tokenizer, cfg['max_prompt_length'], cfg['max_length'])
        if overlong:
            print(f'Training: {overlong} preference pairs exceed the token budgets and were excluded', flush=True)
        attention = cfg['attn_implementation'] or ('eager' if device == 'mps' else None)
        model = load_causal_lm(cfg['model_name'], device, cfg['dtype'], direct=False,
                               **({**options, 'attn_implementation': attention} if attention else options))
        model.config.use_cache = False
        targets = resolve_lora_targets(model, cfg['lora_target_modules'])
        args = DPOConfig(output_dir=str(output), max_steps=cfg['max_steps'],
                         per_device_train_batch_size=cfg['per_device_train_batch_size'],
                         gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
                         learning_rate=cfg['learning_rate'], beta=cfg['beta'],
                         max_length=cfg['max_length'], max_prompt_length=cfg['max_prompt_length'],
                         bf16=cfg['dtype'] == 'bfloat16', fp16=cfg['dtype'] == 'float16',
                         use_cpu=device == 'cpu', gradient_checkpointing=cfg['gradient_checkpointing'],
                         report_to='none', save_strategy='no', logging_steps=1,
                         seed=cfg['seed'], dataloader_pin_memory=False)
        peft = LoraConfig(r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'],
                          target_modules=targets, lora_dropout=cfg['lora_dropout'],
                          bias='none', task_type='CAUSAL_LM')
        trainer = DPOTrainer(model=model, ref_model=None, args=args,
                             train_dataset=Dataset.from_list(rows), processing_class=tokenizer,
                             peft_config=peft)
        result = trainer.train()
        trainer.save_model(str(output))
        tokenizer.save_pretrained(output)
        manifest = {'settings': cfg, 'resolved_device': device, 'lora_target_modules': targets,
                    'attn_implementation': getattr(model.config, '_attn_implementation', None) or attention,
                    'log_history': trainer.state.log_history,
                    'preference_path': str(preference_path), 'prompt_input': prompt_input_of(preference_path),
                    'edit_format': edit_format_of(preference_path),
                    'used_pairs': len(rows), 'skipped_pairs': skipped, 'overlong_pairs': overlong,
                    'base_revision': getattr(model.config, '_commit_hash', None),
                    'global_step': trainer.state.global_step, 'metrics': dict(result.metrics)}
        (output / 'training_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        # Release the training copy now, so a following adapter reload never holds two copies of the weights.
        del trainer, model, result
        free_memory()
        return manifest
