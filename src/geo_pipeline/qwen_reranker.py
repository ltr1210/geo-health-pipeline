"""Frozen Qwen3 scoring, following QwenLM/Qwen3-Embedding's official recipe."""
from .backends import resolve_runtime_device
from .types import Document

PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
DEFAULT_INSTRUCTION = 'Given a web search query, retrieve relevant passages that answer the query'


class QwenReranker:
    def __init__(self, model_name='Qwen/Qwen3-Reranker-0.6B', device='auto',
                 max_length=2048, batch_size=4, revision='main',
                 cache_dir=None, local_files_only=False, instruction=DEFAULT_INSTRUCTION):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if type(max_length) is not int or max_length < 1:
            raise ValueError('max_length must be a positive integer')
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError('Qwen requires optional dependencies: pip install -e ".[models]"') from exc
        self.torch = torch
        self.device = resolve_runtime_device(device)
        self.batch_size, self.max_length = batch_size, max_length
        self.instruction = instruction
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
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **options).to(self.device).eval()
        self.model.requires_grad_(False)
        self.metadata = dict(model_name=model_name, requested_revision=revision,
                             resolved_revision=getattr(self.model.config, '_commit_hash', None),
                             device=str(self.model.device), max_length=max_length,
                             batch_size=batch_size, instruction=instruction)

    def score(self, query: str, doc: Document) -> float:
        return self.score_many(query, [doc])[0]

    def score_many(self, query: str, docs: list[Document]) -> list[float]:
        scores = []
        for offset in range(0, len(docs), self.batch_size):
            batch = docs[offset:offset + self.batch_size]
            texts = [f'<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {d.title}\n{d.text}' for d in batch]
            encoded = self.tokenizer(texts, padding=False, truncation=True,
                                     add_special_tokens=False, return_attention_mask=False,
                                     max_length=self.max_length-len(self.prefix)-len(self.suffix))
            rows = [{'input_ids': self.prefix + ids + self.suffix} for ids in encoded['input_ids']]
            inputs = self.tokenizer.pad(rows, padding=True, return_tensors='pt').to(self.model.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits[:, -1, :]
                probabilities = logits[:, [self.no_id, self.yes_id]].float().softmax(dim=-1)[:, 1]
            if not self.torch.isfinite(probabilities).all():
                raise ValueError('Qwen produced nonfinite relevance scores')
            scores.extend(probabilities.cpu().tolist())
        return scores
