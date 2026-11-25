"""Rank fusion over rerankers that all score the same candidate pool."""
from math import isfinite
from .types import Document
from .backends import score_documents


class EnsembleReranker:
    def __init__(self,members: dict,weights: dict | None = None,rrf_k=60):
        if len(members)<2:
            raise ValueError('An ensemble requires at least two rerankers')
        if type(rrf_k) is not int or rrf_k<1:
            raise ValueError('rrf_k must be a positive integer')
        self.members = dict(members)
        self.weights = dict(weights) if weights is not None else {name:1.0 for name in members}
        if set(self.weights)!=set(members) or any(not isfinite(w) or w<=0 for w in self.weights.values()):
            raise ValueError('Provide one positive finite weight for every ensemble member')
        self.rrf_k = rrf_k
        self.metadata = {'method':'reranker ensemble','fusion':'weighted reciprocal rank fusion','score_type':'rrf',
            'rrf_k':rrf_k,'weights':self.weights,
            'tie_policy':'equal raw scores share competition rank',
            'members':{name:getattr(model,'metadata',{}) for name,model in members.items()}}
        self.last_details = {}
        self.last_truncated: list[bool] = []

    def score(self,query: str,doc: Document) -> float:
        return self.score_many(query,[doc])[0]

    # A fused score is a rank within the scored pool, so it cannot be cached per document; caches keep each
    # member's own scores and call fuse() for every pool (see track2.ScoreCache).
    pool_dependent = True

    def score_many(self,query: str,docs: list[Document]) -> list[float]:
        self.last_details = {}
        if len({d.doc_id for d in docs})!=len(docs):
            raise ValueError('Ensemble candidates must have unique IDs')
        raw, truncated = {}, [False]*len(docs)
        for name,model in self.members.items():
            raw[name] = score_documents(model,query,list(docs)) if docs else []
            flags = list(getattr(model,'last_truncated',None) or [])
            if len(flags)==len(docs):
                truncated = [a or b for a,b in zip(truncated,flags)]
        # A candidate counts as truncated when any member cut its input.
        self.last_truncated = truncated
        return self.fuse(docs,raw)

    def fuse(self,docs: list[Document],raw: dict) -> list[float]:
        """Weighted reciprocal-rank fusion of per-member scores for this pool (raw: member -> scores in order)."""
        self.last_details = {}
        if len({d.doc_id for d in docs})!=len(docs):
            raise ValueError('Ensemble candidates must have unique IDs')
        if set(raw)!=set(self.members):
            raise ValueError('fuse() needs scores from every ensemble member')
        fused = [0.0]*len(docs)
        details = {}
        for name in self.members:
            raw_name = list(raw[name])
            if len(raw_name)!=len(docs):
                raise ValueError(f'{name} returned the wrong number of scores')
            if not all(isfinite(s) for s in raw_name):
                raise ValueError(f'{name} produced nonfinite scores')
            order = sorted(range(len(docs)),key=lambda i:(-raw_name[i],docs[i].doc_id))
            ranks = {}
            for position,index in enumerate(order,1):
                if position==1 or raw_name[index]!=previous:
                    rank = position
                previous = raw_name[index]
                ranks[index] = rank
                fused[index] += self.weights[name]/(self.rrf_k+rank)
            details[name] = [{'doc_id':doc.doc_id,'score':score,'rank':ranks[i]}
                             for i,(doc,score) in enumerate(zip(docs,raw_name))]
        self.last_details = {**self.metadata,'scores':details,
                'fused':[{'doc_id':doc.doc_id,'score':score} for doc,score in zip(docs,fused)]}
        return fused
