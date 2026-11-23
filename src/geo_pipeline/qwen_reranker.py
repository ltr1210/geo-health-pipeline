"""Frozen Qwen3 scoring, following QwenLM/Qwen3-Embedding's official recipe."""
from .devices import check_device_name, load_causal_lm, resolve_device, resolve_dtype
from .types import Document

PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
DEFAULT_INSTRUCTION = 'Given a web search query, retrieve relevant passages that answer the query'
SCORE_TYPES = ('logit', 'logodds', 'probability')  # logit and logodds: the same yes-minus-no log-odds
MPS_WRONG = ('Qwen3-Reranker on Apple MPS (torch 2.7.1, macOS 14.2) gave scores off by up to 19 log-odds for a few '
             'percent of inputs, with SDPA and with eager attention, differently from run to run; the CPU gave '
             'consistent scores (CHANGELOG, TAP v3).')


def last_position_logits(model) -> dict:
    """Forward arguments that make the model return logits for the last position only.

    Only the last position is scored, and full logits are batch x length x vocabulary (151,669 for Qwen3):
    about 6.8 GB of float32 for 8 inputs of 1,400 tokens. transformers >= 4.50 accepts logits_to_keep; the class
    signature is checked because loader hooks can wrap the instance's forward.
    """
    import inspect
    forward = getattr(type(model), 'forward', None) or getattr(type(model), '__call__', None)
    try:
        parameters = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return {}
    return {'logits_to_keep': 1} if 'logits_to_keep' in parameters else {}


class QwenReranker:
    """Scores are the yes-vs-no log-odds by default ('logit'). 'probability' gives softmax P(yes), which saturates
    near 1 for relevant passages and compresses the differences that preference selection depends on. Both
    produce the same ranking.

    Inputs longer than max_length are cut from the right (the end of the document). Each score_many call
    records which inputs were cut in `last_truncated`, so callers can tell when an appended sentence was not
    seen; the running total is in metadata['truncated_inputs'].

    dtype None keeps the checkpoint loader's default (float32); 'auto' follows devices.resolve_dtype.

    device 'auto' never picks Apple MPS: it scores on CUDA, else on the CPU (MPS_WRONG). An explicit 'mps' still
    runs there, with a warning.
    """

    def __init__(self, model_name='Qwen/Qwen3-Reranker-0.6B', device='auto',
                 max_length=2048, batch_size=4, revision='main',
                 cache_dir=None, local_files_only=False, instruction=DEFAULT_INSTRUCTION,
                 score_type='logit', dtype=None):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if type(max_length) is not int or max_length < 1:
            raise ValueError('max_length must be a positive integer')
        if score_type not in SCORE_TYPES:
            raise ValueError(f'score_type must be one of {SCORE_TYPES}')
        if dtype not in (None, 'auto', 'float32', 'float16', 'bfloat16'):
            raise ValueError('dtype must be auto, float32, float16, bfloat16 or null')
        requested = check_device_name(device)
        try:
            import torch
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError('Qwen requires optional dependencies: pip install -e ".[models]"') from exc
        self.torch = torch
        self.device = resolve_device(device)
        if str(self.device).startswith('mps'):
            import warnings
            if requested == 'auto':
                warnings.warn(MPS_WRONG + ' Device "auto" scores on the CPU instead.', stacklevel=2)
                self.device = 'cpu'
            else:
                warnings.warn(MPS_WRONG + ' Device "mps" was requested, so its scores may be wrong.', stacklevel=2)
        self.dtype = None if dtype is None else resolve_dtype(self.device, dtype)
        self.batch_size, self.max_length = batch_size, max_length
        self.instruction, self.score_type = instruction, score_type
        options = dict(revision=revision, cache_dir=cache_dir,
                       local_files_only=local_files_only, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left', **options)
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        if max_length <= len(self.prefix) + len(self.suffix):
            raise ValueError('max_length must leave room for query/document tokens')
        self.no_id = self.tokenizer.convert_tokens_to_ids('no')
        self.yes_id = self.tokenizer.convert_tokens_to_ids('yes')
        if self.no_id == self.yes_id or None in (self.no_id, self.yes_id):
            raise ValueError('Tokenizer must provide distinct yes/no token IDs')
        self.model = load_causal_lm(model_name, self.device, self.dtype, **options).eval()
        self.model.requires_grad_(False)
        self._last_only = last_position_logits(self.model)
        self.last_truncated: list[bool] = []
        loaded_dtype = getattr(self.model, 'dtype', None)
        self.metadata = dict(model_name=model_name, requested_revision=revision,
                             resolved_revision=getattr(self.model.config, '_commit_hash', None),
                             device=str(self.model.device),
                             dtype=str(loaded_dtype).replace('torch.', '') if loaded_dtype is not None else self.dtype,
                             requested_device=requested, requested_dtype=dtype, max_length=max_length,
                             batch_size=batch_size, instruction=instruction, score_type=score_type,
                             truncated_inputs=0)

    def score(self, query: str, doc: Document) -> float:
        return self.score_many(query, [doc])[0]

    def _forward(self, rows):
        inputs = self.tokenizer.pad(rows, padding=True, return_tensors='pt').to(self.model.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs, **self._last_only).logits[:, -1, :]
            pair = logits[:, [self.no_id, self.yes_id]].float()
            return pair[:, 1] - pair[:, 0] if self.score_type != 'probability' else pair.softmax(dim=-1)[:, 1]

    def score_many(self, query: str, docs: list[Document]) -> list[float]:
        scores, truncated = [], []
        budget = self.max_length - len(self.prefix) - len(self.suffix)
        for offset in range(0, len(docs), self.batch_size):
            batch = docs[offset:offset + self.batch_size]
            texts = [f'<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {d.title}\n{d.text}' for d in batch]
            encoded = self.tokenizer(texts, padding=False, truncation=False,
                                     add_special_tokens=False, return_attention_mask=False)
            rows = []
            for ids in encoded['input_ids']:
                truncated.append(len(ids) > budget)
                rows.append({'input_ids': self.prefix + ids[:budget] + self.suffix})
            values = self._forward(rows)
            if not self.torch.isfinite(values).all():
                # Seen once on Apple MPS (one batch of a 1,000-question run; the same inputs scored fine when
                # rerun): recompute the batch, then each row alone, and fail only if a row stays nonfinite.
                self.metadata['nonfinite_retries'] = self.metadata.get('nonfinite_retries', 0) + 1
                from .devices import release_cache
                release_cache()
                values = self._forward(rows)
                if not self.torch.isfinite(values).all():
                    values = self.torch.cat([self._forward([row]) for row in rows])
                if not self.torch.isfinite(values).all():
                    raise ValueError('Qwen produced nonfinite relevance scores')
            scores.extend(values.cpu().tolist())
        self.last_truncated = truncated
        self.metadata['truncated_inputs'] += sum(truncated)
        return scores
