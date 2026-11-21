import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from geo_pipeline.types import Document
from geo_pipeline.hybrid_retrieval import DenseRetriever, HybridRetriever, build_retriever
from geo_pipeline.backends import MockRewriter, MockReranker, MockAnswerGenerator
from geo_pipeline.experiments import compare_conditions
from geo_pipeline.track2 import run_search


class Encoder:
    metadata = {'model_name':'test-vectors'}
    def __init__(self):self.calls=[]
    def encode(self,texts):
        self.calls.append(texts)
        return [[1,0] if 'semantic' in t or t=='needle' else [0,1] for t in texts]


class HashEncoder:
    """Deterministic small-integer vectors (exact arithmetic), so both implementations must agree bit for bit."""
    metadata = {'model_name':'hash-vectors'}
    def __init__(self):self.calls=[]
    def encode(self,texts):
        self.calls.append(list(texts))
        vectors=[]
        for t in texts:
            v=[0]*6
            for word in t.lower().split():
                v[sum(map(ord,word))%6]+=1
            vectors.append(v if any(v) else [1,0,0,0,0,0])
        return vectors


class TestHybridIndex(unittest.TestCase):
    def test_matches_reference_with_replacements(self):
        import random
        from geo_pipeline.hybrid_retrieval import HybridIndex
        from geo_pipeline.track2 import replace_documents
        words='iron anemia sleep fatigue diet heart dose vitamin zinc stress'.split()
        rng=random.Random(7)
        for trial in range(60):
            docs=[Document(f'd{i:02d}',rng.choice(words),' '.join(rng.choice(words) for _ in range(rng.randint(1,12))))
                  for i in range(rng.randint(1,25))]
            for use_numpy in (True,False):
                index=HybridIndex(docs,HashEncoder(),branch_k=rng.randint(1,8),rrf_k=rng.randint(1,70),
                                  dense_weight=rng.choice((0.5,1.0,2.0)),use_numpy=use_numpy)
                for _ in range(3):
                    picked=rng.sample(docs,rng.randint(0,min(3,len(docs))))
                    reps=[Document(d.doc_id,d.title,d.text+' '+rng.choice(words)) for d in picked]
                    query=' '.join(rng.sample(words,2))
                    k=rng.randint(1,10)
                    reference=HybridRetriever(replace_documents(docs,reps),HashEncoder(),branch_k=index.branch_k,
                                              rrf_k=index.rrf_k,dense_weight=index.weights[1])
                    want=reference.search(query,k)
                    got=index.search(query,k,reps)
                    self.assertEqual([r.doc.doc_id for r in got],[r.doc.doc_id for r in want])
                    for a,b in zip(got,want):
                        self.assertAlmostEqual(a.score,b.score,places=12)
                        self.assertEqual(a.doc.text,b.doc.text)
                    self.assertEqual([r['doc_id'] for r in index.last_details['dense']],
                                     [r['doc_id'] for r in reference.last_details['dense']])
                    self.assertEqual(index.last_details['sparse'],reference.last_details['sparse'])

    def test_corpus_encoded_once_and_replacements_once_per_text(self):
        from geo_pipeline.hybrid_retrieval import HybridIndex
        enc=HashEncoder()
        docs=[Document('a','','iron dose'),Document('b','','sleep stress'),Document('c','','heart diet')]
        index=HybridIndex(docs,enc,branch_k=2)
        rep=[Document('a','','iron dose zinc')]
        for _ in range(3):
            index.search('zinc iron',2,rep)
        texts=[t for call in enc.calls for t in call]
        self.assertEqual(len(enc.calls[0]),3)                 # whole corpus, once
        self.assertEqual(texts.count('\niron dose zinc'),1)  # the replacement, once
        with self.assertRaises(ValueError):
            index.search('q',1,[Document('zz','','unknown id')])


class TestHybrid(unittest.TestCase):
    def test_dense_cosine_and_empty_corpus(self):
        enc=Encoder()
        docs=[Document('a','','irrelevant'),Document('b','','semantic match')]
        rows=DenseRetriever(docs,enc).search('semantic question',2)
        self.assertEqual([r.doc.doc_id for r in rows],['b','a'])
        self.assertEqual([r.score for r in rows],[1,0])
        self.assertEqual(DenseRetriever([],enc).search('q',1),[])

    def test_dense_only_candidate_enters_fused_pool(self):
        docs=[Document('a','','needle'),Document('b','','needle'),Document('c','','semantic answer')]
        retriever=HybridRetriever(docs,Encoder(),branch_k=1)
        rows=retriever.search('needle',2)
        self.assertEqual([r.doc.doc_id for r in rows],['a','c'])
        self.assertAlmostEqual(rows[0].score,1/61+1/62)
        self.assertAlmostEqual(rows[1].score,1/61)
        self.assertEqual(len({r.doc.doc_id for r in rows}),2)
        self.assertEqual(retriever.last_details['fusion'],'weighted reciprocal rank fusion')

    def test_replacements_are_reembedded_in_every_condition(self):
        # The corpus is encoded once for all conditions (HybridIndex); each condition's rewritten target is
        # encoded on its own, so no condition is scored with a stale embedding.
        enc=Encoder()
        docs=[Document('a','','needle'),Document('b','','other')]
        results=compare_conditions(docs,['a'],'needle',MockRewriter(),MockReranker(),
                    MockAnswerGenerator(),'[MARKER]',2,1,'hybrid',{'branch_k':2},enc)
        corpus_calls=[call for call in enc.calls if len(call)==2]
        self.assertEqual(len(corpus_calls),1)
        self.assertNotIn('[MARKER]',corpus_calls[0][0])
        encoded=[text for call in enc.calls[1:] for text in call]
        geo=results['clean_geo']['inserted_sentences']['a']
        self.assertTrue(any(geo in t and '[MARKER]' not in t for t in encoded))  # clean GEO target
        self.assertTrue(any(geo in t and '[MARKER]' in t for t in encoded))      # synthetic target
        ran=[r for r in results.values() if 'skipped' not in r]
        self.assertEqual(len(ran),3)
        self.assertTrue(all(r['retrieval_details']['method']=='hybrid' for r in ran))

    def test_encoder_cardinality_and_dimension_errors(self):
        class Bad:
            def encode(self,texts):return []
        with self.assertRaises(ValueError):DenseRetriever([Document('a','','x')],Bad())
        with self.assertRaises(ValueError):DenseRetriever([Document('a','','x'),Document('a','','y')],Encoder())
        class Zero:
            def encode(self,texts):return [[0,0] for _ in texts]
        with self.assertRaises(ValueError):DenseRetriever([Document('a','','x')],Zero())

    def test_unknown_backend_and_invalid_parameters(self):
        with self.assertRaises(ValueError):build_retriever([],'unknown')
        for kwargs in ({'rrf_k':0},{'branch_k':0},{'dense_weight':float('nan')}):
            with self.assertRaises(ValueError):HybridRetriever([],Encoder(),**kwargs)

    def test_cli_retrieval_configuration_is_used(self):
        from geo_pipeline import cli
        enc=Encoder()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            config=json.loads(Path('configs/default.json').read_text())
            config.update(retriever='hybrid',retriever_options={'branch_k':2})
            (root/'config.json').write_text(json.dumps(config))
            (root/'docs.jsonl').write_text(json.dumps({'doc_id':'a','title':'','text':'semantic answer'})+'\n')
            argv=['geo-pipeline','track2','--config',str(root/'config.json'),'--data',str(root/'docs.jsonl'),'--out',str(root/'out')]
            with patch('sys.argv',argv),patch.object(cli,'make_encoder',return_value=enc) as factory:
                cli.main()
            factory.assert_called_once_with('hybrid',{'branch_k':2})
            result=json.loads((root/'out/track2_results.json').read_text())
            self.assertEqual(result['baseline']['retrieval_details']['method'],'hybrid')
            saved=json.loads((root/'out/run_config.json').read_text())
            self.assertEqual(saved['retrieval']['embedding_model'],enc.metadata)

    def test_query_dimension_mismatch(self):
        class Dimension:
            def encode(self,texts):
                return [[1,0,0] if t=='query' else [1,0] for t in texts]
        retriever=DenseRetriever([Document('a','','text')],Dimension())
        with self.assertRaises(ValueError):retriever.search('query',1)

    def test_encoder_masks_padding_before_mean_pooling(self):
        try:
            import torch
            import transformers
        except ImportError:
            self.skipTest('optional model dependencies')
        from types import SimpleNamespace
        from geo_pipeline.hybrid_retrieval import MiniLMEncoder
        class Inputs(dict):
            def to(self,device):return self
        class Tokenizer:
            def __call__(self,texts,**kwargs):
                return Inputs(input_ids=torch.ones(len(texts),3,dtype=torch.long),
                    attention_mask=torch.tensor([[1,1,0]]*len(texts)))
        class Model:
            device='cpu'
            config=SimpleNamespace(max_position_embeddings=512,_commit_hash='test')
            def to(self,device):return self
            def eval(self):return self
            def requires_grad_(self,value):self.frozen=not value
            def __call__(self,input_ids,attention_mask):
                assert not torch.is_grad_enabled()
                return SimpleNamespace(last_hidden_state=torch.tensor([[[1.,0.],[0.,1.],[100.,0.]]]).expand(len(input_ids),-1,-1))
        model=Model()
        with patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()),patch('transformers.AutoModel.from_pretrained',return_value=model):
            encoder=MiniLMEncoder(device='cpu',batch_size=2)
            vectors=encoder.encode(['one','two','three'])
            self.assertEqual(len(vectors),3)
            self.assertAlmostEqual(vectors[0][0],2**-0.5,places=5)
            self.assertAlmostEqual(vectors[0][1],2**-0.5,places=5)
            self.assertTrue(model.frozen)
            self.assertEqual(encoder.encode([]),[])
