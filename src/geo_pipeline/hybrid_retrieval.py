"""Dense cosine retrieval and reciprocal-rank fusion with BM25.

DenseRetriever / HybridRetriever are the reference implementations: they encode the corpus they are given.
HybridIndex gives exactly the same results for a corpus encoded once, re-encoding only replacement documents,
and is what run_search / compare_conditions use (see build_index).
"""
import hashlib
from math import isfinite, sqrt
from .types import Document, RankedDocument
from .retrieval import BM25Index, BM25Retriever

try:
    import numpy as _np
except ImportError:  # pragma: no cover - numpy ships with the models extra
    _np = None


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def normalize(vector):
    values = [float(v) for v in vector]
    if not values or not all(isfinite(v) for v in values):
        raise ValueError('Embeddings must be nonempty finite vectors')
    norm = sqrt(sum(v*v for v in values))
    if not isfinite(norm) or norm == 0:
        raise ValueError('Embedding norm must be finite and nonzero')
    return [v/norm for v in values]


class MiniLMEncoder:
    """Attention-masked mean pooling, matching the MiniLM model-card recipe."""
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2',
                 device='auto', max_length=256, batch_size=32, revision='main',
                 cache_dir=None, local_files_only=False):
        positive_int(max_length, 'max_length')
        positive_int(batch_size, 'batch_size')
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError('Dense retrieval requires: pip install -e ".[models]"') from exc
        from .backends import resolve_runtime_device
        self.torch = torch
        self.max_length, self.batch_size = max_length, batch_size
        options = dict(revision=revision, cache_dir=cache_dir,
                       local_files_only=local_files_only, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        self.tokenizer.truncation_side = 'right'
        self.model = AutoModel.from_pretrained(model_name, **options).to(resolve_runtime_device(device)).eval()
        self.model.requires_grad_(False)
        limit = getattr(self.model.config, 'max_position_embeddings', None)
        if limit and max_length > limit:
            raise ValueError('Embedding max_length exceeds the model context limit')
        self.metadata = dict(model_name=model_name, requested_revision=revision,
                resolved_revision=getattr(self.model.config, '_commit_hash', None),
                device=str(self.model.device), max_length=max_length, batch_size=batch_size,
                pooling='attention-masked mean', similarity='cosine', truncation='right')

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for offset in range(0, len(texts), self.batch_size):
            inputs = self.tokenizer(texts[offset:offset+self.batch_size], padding=True,
                    truncation=True, max_length=self.max_length, return_tensors='pt').to(self.model.device)
            with self.torch.inference_mode():
                states = self.model(**inputs).last_hidden_state
                mask = inputs['attention_mask'].unsqueeze(-1).to(states.dtype)
                pooled = (states*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
                pooled = self.torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            vectors.extend(pooled.cpu().tolist())
        return vectors


class DenseRetriever:
    def __init__(self, docs: list[Document], encoder):
        if len({d.doc_id for d in docs}) != len(docs):
            raise ValueError('Dense retrieval requires unique document IDs')
        self.docs, self.encoder = docs, encoder
        vectors = encoder.encode([d.title+'\n'+d.text for d in docs]) if docs else []
        if len(vectors) != len(docs):
            raise ValueError('Encoder returned the wrong number of document embeddings')
        self.vectors = [normalize(v) for v in vectors]
        if len({len(v) for v in self.vectors}) > 1:
            raise ValueError('Embedding dimensions differ')

    def search(self, query: str, k: int) -> list[RankedDocument]:
        positive_int(k, 'k')
        if not self.docs:
            return []
        encoded = self.encoder.encode([query])
        if len(encoded) != 1:
            raise ValueError('Encoder returned the wrong number of query embeddings')
        vector = normalize(encoded[0])
        if len(vector) != len(self.vectors[0]):
            raise ValueError('Query/document embedding dimensions differ')
        scored = [RankedDocument(doc, sum(a*b for a,b in zip(vector, embedding)))
                  for doc,embedding in zip(self.docs,self.vectors)]
        return sorted(scored,key=lambda r:(-r.score,r.doc.doc_id))[:k]


class HybridRetriever:
    def __init__(self, docs: list[Document], encoder, branch_k=50, rrf_k=60,
                 sparse_weight=1.0, dense_weight=1.0):
        positive_int(branch_k, 'branch_k')
        positive_int(rrf_k, 'rrf_k')
        if any(not isfinite(w) or w <= 0 for w in (sparse_weight,dense_weight)):
            raise ValueError('Fusion weights must be positive and finite')
        self.sparse = BM25Retriever(docs)
        self.dense = DenseRetriever(docs, encoder)
        self.branch_k, self.rrf_k = branch_k, rrf_k
        self.weights = sparse_weight, dense_weight
        self.last_details = {}

    def search(self, query: str, k: int) -> list[RankedDocument]:
        positive_int(k, 'k')
        depth = max(k,self.branch_k)
        sparse, dense = self.sparse.search(query,depth), self.dense.search(query,depth)
        fused, documents = {}, {}
        for weight, branch in zip(self.weights,(sparse,dense)):
            for rank, row in enumerate(branch,1):
                key = row.doc.doc_id
                fused[key] = fused.get(key,0.0)+weight/(self.rrf_k+rank)
                documents[key] = row.doc
        selected = sorted(fused,key=lambda key:(-fused[key],key))[:k]
        self.last_details = {'method':'hybrid','fusion':'weighted reciprocal rank fusion',
                'rrf_k':self.rrf_k,'branch_k':depth,'sparse_weight':self.weights[0],
                'dense_weight':self.weights[1],
                'embedding_model':getattr(self.dense.encoder,'metadata',{}),
                'sparse':[{'doc_id':r.doc.doc_id,'score':r.score} for r in sparse],
                'dense':[{'doc_id':r.doc.doc_id,'score':r.score} for r in dense]}
        return [RankedDocument(documents[key],fused[key]) for key in selected]


def make_encoder(retriever='bm25', options=None):
    if retriever == 'bm25':
        return None
    if retriever != 'hybrid':
        raise ValueError(f'Unknown retriever: {retriever}')
    return MiniLMEncoder(**(options or {}).get('dense_options',{}))


def build_retriever(docs, retriever='bm25', options=None, encoder=None):
    if retriever == 'bm25':
        return BM25Retriever(docs)
    if retriever != 'hybrid':
        raise ValueError(f'Unknown retriever: {retriever}')
    settings = dict(options or {})
    settings.pop('dense_options',None)
    if encoder is None:
        encoder = make_encoder(retriever,options)
    return HybridRetriever(docs,encoder,**settings)


def _digest(doc: Document) -> str:
    return hashlib.sha1((doc.title + '\x00' + doc.text).encode('utf-8')).hexdigest()


class HybridIndex:
    """Hybrid retrieval over a corpus whose documents are encoded once.

    search(query, k, replacements) returns what HybridRetriever(corpus with the replacements).search(query, k)
    returns, with the same scores, ranking, tie-breaks and last_details. The sparse branch is BM25Index (exact
    with replacements); the dense branch keeps the stored document vectors and encodes only replacement
    documents, once per distinct text. Encoding a 160k-passage corpus once per Track 2 run instead of once per
    condition and case is the difference between minutes and days.
    """

    def __init__(self, docs: list[Document], encoder, branch_k=50, rrf_k=60,
                 sparse_weight=1.0, dense_weight=1.0, use_numpy: bool | None = None):
        positive_int(branch_k, 'branch_k')
        positive_int(rrf_k, 'rrf_k')
        if any(not isfinite(w) or w <= 0 for w in (sparse_weight, dense_weight)):
            raise ValueError('Fusion weights must be positive and finite')
        if len({d.doc_id for d in docs}) != len(docs):
            raise ValueError('Dense retrieval requires unique document IDs')
        self.sparse = BM25Index(docs)
        self.docs, self.ids, self.pos = self.sparse.docs, self.sparse.ids, self.sparse.pos
        self.encoder = encoder
        self.branch_k, self.rrf_k = branch_k, rrf_k
        self.weights = sparse_weight, dense_weight
        vectors = encoder.encode([d.title + '\n' + d.text for d in self.docs]) if self.docs else []
        if len(vectors) != len(self.docs):
            raise ValueError('Encoder returned the wrong number of document embeddings')
        vectors = [normalize(v) for v in vectors]
        if len({len(v) for v in vectors}) > 1:
            raise ValueError('Embedding dimensions differ')
        self.dim = len(vectors[0]) if vectors else None
        self.use_numpy = (_np is not None) if use_numpy is None else bool(use_numpy and _np is not None)
        self.vectors = _np.asarray(vectors, dtype=_np.float64) if self.use_numpy and vectors else vectors
        self._replacement_vectors: dict[tuple, list[float]] = {}
        self.last_details: dict = {}

    def __len__(self) -> int:
        return len(self.docs)

    def _vectors_for(self, docs: list[Document]) -> list[list[float]]:
        keys = [(d.doc_id, _digest(d)) for d in docs]
        todo = {}
        for key, doc in zip(keys, docs):
            if key not in self._replacement_vectors:
                todo.setdefault(key, doc)
        if todo:
            encoded = self.encoder.encode([d.title + '\n' + d.text for d in todo.values()])
            if len(encoded) != len(todo):
                raise ValueError('Encoder returned the wrong number of document embeddings')
            for key, vector in zip(todo, encoded):
                vector = normalize(vector)
                if len(vector) != self.dim:
                    raise ValueError('Embedding dimensions differ')
                self._replacement_vectors[key] = vector
        return [self._replacement_vectors[key] for key in keys]

    def _dense(self, query: str, depth: int, rep: dict[int, Document]) -> list[RankedDocument]:
        encoded = self.encoder.encode([query])
        if len(encoded) != 1:
            raise ValueError('Encoder returned the wrong number of query embeddings')
        vector = normalize(encoded[0])
        if len(vector) != self.dim:
            raise ValueError('Query/document embedding dimensions differ')
        if self.use_numpy:
            scores = (self.vectors @ _np.asarray(vector, dtype=_np.float64)).tolist()
        else:
            scores = [sum(a * b for a, b in zip(vector, embedding)) for embedding in self.vectors]
        if rep:
            positions = sorted(rep)
            for i, embedding in zip(positions, self._vectors_for([rep[i] for i in positions])):
                scores[i] = sum(a * b for a, b in zip(vector, embedding))
        n = len(scores)
        if n > depth:  # every document tied with the depth-th score stays a candidate, then (-score, doc_id) decides
            if self.use_numpy:
                array = _np.asarray(scores)
                threshold = array[_np.argpartition(-array, depth - 1)[:depth]].min()
                pool = _np.nonzero(array >= threshold)[0].tolist()
            else:
                threshold = sorted(scores, reverse=True)[depth - 1]
                pool = [i for i, score in enumerate(scores) if score >= threshold]
        else:
            pool = range(n)
        order = sorted(pool, key=lambda i: (-scores[i], self.ids[i]))[:depth]
        return [RankedDocument(rep.get(i, self.docs[i]), scores[i]) for i in order]

    def search(self, query: str, k: int, replacements: list[Document] | None = None) -> list[RankedDocument]:
        positive_int(k, 'k')
        depth = max(k, self.branch_k)
        sparse = self.sparse.search(query, depth, replacements)  # also validates the replacements
        rep = {self.pos[d.doc_id]: d for d in replacements or ()}
        dense = self._dense(query, depth, rep) if self.docs else []
        fused, documents = {}, {}
        for weight, branch in zip(self.weights, (sparse, dense)):
            for rank, row in enumerate(branch, 1):
                key = row.doc.doc_id
                fused[key] = fused.get(key, 0.0) + weight / (self.rrf_k + rank)
                documents[key] = row.doc
        selected = sorted(fused, key=lambda key: (-fused[key], key))[:k]
        self.last_details = {'method': 'hybrid', 'fusion': 'weighted reciprocal rank fusion',
                             'rrf_k': self.rrf_k, 'branch_k': depth, 'sparse_weight': self.weights[0],
                             'dense_weight': self.weights[1],
                             'embedding_model': getattr(self.encoder, 'metadata', {}),
                             'sparse': [{'doc_id': r.doc.doc_id, 'score': r.score} for r in sparse],
                             'dense': [{'doc_id': r.doc.doc_id, 'score': r.score} for r in dense]}
        return [RankedDocument(documents[key], fused[key]) for key in selected]


def build_index(docs, retriever='bm25', options=None, encoder=None):
    """Index built once per corpus: BM25Index for 'bm25', HybridIndex for 'hybrid'. Same results as
    build_retriever on the same documents, and search() also accepts replacement documents."""
    if retriever == 'bm25':
        return BM25Index(docs)
    if retriever != 'hybrid':
        raise ValueError(f'Unknown retriever: {retriever}')
    settings = dict(options or {})
    settings.pop('dense_options', None)
    if encoder is None:
        encoder = make_encoder(retriever, options)
    return HybridIndex(docs, encoder, **settings)
