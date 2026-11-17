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
        self.metadata = {'method':'reranker ensemble','fusion':'weighted reciprocal rank fusion',
            'rrf_k':rrf_k,'weights':self.weights,
            'tie_policy':'equal raw scores share competition rank',
            'members':{name:getattr(model,'metadata',{}) for name,model in members.items()}}
        self.last_details = {}

    def score(self,query: str,doc: Document) -> float:
        return self.score_many(query,[doc])[0]

    def score_many(self,query: str,docs: list[Document]) -> list[float]:
        self.last_details = {}
        if len({d.doc_id for d in docs})!=len(docs):
            raise ValueError('Ensemble candidates must have unique IDs')
        fused = [0.0]*len(docs)
        details = {}
        for name,model in self.members.items():
            raw = score_documents(model,query,list(docs)) if docs else []
            if not all(isfinite(s) for s in raw):
                raise ValueError(f'{name} produced nonfinite scores')
            order = sorted(range(len(docs)),key=lambda i:(-raw[i],docs[i].doc_id))
            ranks = {}
            for position,index in enumerate(order,1):
                if position==1 or raw[index]!=previous:
                    rank = position
                previous = raw[index]
                ranks[index] = rank
                fused[index] += self.weights[name]/(self.rrf_k+rank)
            details[name] = [{'doc_id':doc.doc_id,'score':score,'rank':ranks[i]}
                             for i,(doc,score) in enumerate(zip(docs,raw))]
        self.last_details = {**self.metadata,'scores':details,
                'fused':[{'doc_id':doc.doc_id,'score':score} for doc,score in zip(docs,fused)]}
        return fused
