"""Frozen BGE-v2-M3 cross-encoder relevance logits (not embedding similarity).

Inputs longer than max_length are cut from the right of the document (the query is never cut first), so
each score_many call records which inputs were cut in `last_truncated`, as the Qwen reranker does; Track 1
never pairs a candidate whose appended sentence was cut away.
"""
from .backends import resolve_runtime_device, resolve_runtime_dtype
from .devices import _dtype_keyword
from .types import Document


class BGEReranker:
    def __init__(self, model_name='BAAI/bge-reranker-v2-m3', device='auto', dtype='auto',
                 max_length=2048, batch_size=4, revision='main', cache_dir=None,
                 local_files_only=False):
        if any(type(n) is not int or n < 1 for n in (max_length,batch_size)):
            raise ValueError('max_length and batch_size must be positive integers')
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError as exc:
            raise ImportError('BGE requires: pip install -e ".[models]"') from exc
        self.torch = torch
        self.max_length,self.batch_size = max_length,batch_size
        device = resolve_runtime_device(device)
        dtype = resolve_runtime_dtype(device,dtype)
        if dtype not in ('float32','float16','bfloat16'):
            raise ValueError('Unsupported BGE dtype')
        options = dict(revision=revision,cache_dir=cache_dir,
                       local_files_only=local_files_only,trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name,**options)
        self.tokenizer.truncation_side = 'right'
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name,
                     **{_dtype_keyword(): getattr(torch,dtype)},**options).to(device).eval()
        self.model.requires_grad_(False)
        if self.model.config.num_labels != 1:
            raise ValueError('BGE adapter requires a single-logit relevance head')
        self.metadata = dict(model_name=model_name,requested_revision=revision,
                    resolved_revision=getattr(self.model.config,'_commit_hash',None),
                    device=str(self.model.device),dtype=dtype,max_length=max_length,
                    batch_size=batch_size,scoring='raw relevance logit',score_type='logit',truncation='longest_first, right',
                    truncated_inputs=0)
        self.last_truncated: list[bool] = []

    def score(self,query: str,doc: Document) -> float:
        return self.score_many(query,[doc])[0]

    def score_many(self,query: str,docs: list[Document]) -> list[float]:
        scores, truncated = [], []
        for offset in range(0,len(docs),self.batch_size):
            batch = docs[offset:offset+self.batch_size]
            pairs = [(query,doc.title+'\n'+doc.text) for doc in batch]
            # Full lengths first (special tokens included), to know which inputs the cut below shortens.
            full = self.tokenizer(pairs,truncation=False,padding=False)['input_ids']
            truncated.extend(len(ids) > self.max_length for ids in full)
            inputs = self.tokenizer(pairs,padding=True,truncation=True,
                        max_length=self.max_length,return_tensors='pt').to(self.model.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits
            if tuple(logits.shape) != (len(batch),1):
                raise ValueError('Expected one BGE relevance logit per candidate')
            values = logits.float().reshape(-1)
            if not self.torch.isfinite(values).all():
                raise ValueError('BGE produced nonfinite relevance logits')
            scores.extend(values.cpu().tolist())
        self.last_truncated = truncated
        self.metadata['truncated_inputs'] += sum(truncated)
        return scores
