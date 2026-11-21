import unittest
from unittest.mock import patch
from geo_pipeline.types import Document
from geo_pipeline.reranker_ensemble import EnsembleReranker
from geo_pipeline.backends import build_backends, MockAnswerGenerator
from geo_pipeline.track2 import run_search


class Scores:
    metadata = {'model_name':'controlled'}
    def __init__(self,scores):self.scores=scores;self.calls=[]
    def score_many(self,query,docs):
        self.calls.append((query,[d.doc_id for d in docs]))
        return [self.scores[d.doc_id] for d in docs]


class TestEnsemble(unittest.TestCase):
    def setUp(self):self.docs=[Document(key,'',key) for key in ('a','b','c')]

    def test_same_pool_rank_fusion_and_input_order(self):
        qwen=Scores({'a':0.9,'b':0.8,'c':0.1})
        bge=Scores({'a':-100,'b':2,'c':1})
        model=EnsembleReranker({'qwen':qwen,'bge':bge})
        scores=model.score_many('query',self.docs)
        self.assertAlmostEqual(scores[0],1/61+1/63)
        self.assertAlmostEqual(scores[1],1/62+1/61)
        self.assertGreater(scores[1],scores[0])
        self.assertEqual(qwen.calls,bge.calls)
        self.assertEqual(qwen.calls[0],('query',['a','b','c']))
        self.assertEqual(model.last_details['scores']['bge'][0]['score'],-100)
        reordered=[self.docs[2],self.docs[0],self.docs[1]]
        self.assertEqual(dict(zip(('a','b','c'),scores)),dict(zip(('c','a','b'),model.score_many('query',reordered))))

    def test_equal_scores_get_equal_ranks(self):
        model=EnsembleReranker({'qwen':Scores(dict.fromkeys('abc',1)),
                                'bge':Scores(dict.fromkeys('abc',-3))})
        scores=model.score_many('q',self.docs)
        self.assertEqual(scores,[2/61]*3)
        self.assertEqual([r['rank'] for r in model.last_details['scores']['qwen']],[1,1,1])

    def test_empty_pool_clears_trace_without_scoring(self):
        member=Scores(dict.fromkeys('abc',1))
        model=EnsembleReranker({'qwen':member,'bge':member})
        model.score_many('q',self.docs)
        count=len(member.calls)
        self.assertEqual(model.score_many('q',[]),[])
        self.assertEqual(len(member.calls),count)
        self.assertEqual(model.last_details['fused'],[])

    def test_bad_members_or_scores_fail_explicitly(self):
        member=Scores(dict.fromkeys('abc',1))
        for kwargs in ({'weights':{'qwen':1}}, {'weights':{'qwen':0,'bge':1}}, {'rrf_k':0}):
            with self.assertRaises(ValueError):EnsembleReranker({'qwen':member,'bge':member},**kwargs)
        with self.assertRaises(ValueError):EnsembleReranker({'only':member})
        model=EnsembleReranker({'qwen':member,'bge':Scores(dict.fromkeys('abc',float('nan')))})
        with self.assertRaises(ValueError):model.score_many('q',self.docs)
        self.assertEqual(model.last_details,{})
        class Missing:
            def score_many(self,query,docs):return []
        with self.assertRaisesRegex(ValueError,'wrong number'):
            EnsembleReranker({'qwen':member,'bge':Missing()}).score_many('q',self.docs)
        with self.assertRaises(ValueError):model.score_many('q',[self.docs[0],self.docs[0]])

    def test_backend_factory_and_track2_trace(self):
        qwen=Scores({'a':0.9,'b':0.8,'c':0.1});bge=Scores({'a':-100,'b':2,'c':1})
        with patch('geo_pipeline.qwen_reranker.QwenReranker',return_value=qwen),patch('geo_pipeline.bge_reranker.BGEReranker',return_value=bge):
            _,reranker,_=build_backends({'backends':{'reranker':'ensemble'},'reranker_options':{'weights':{'qwen':1,'bge':1}}})
        result=run_search(self.docs,'q',reranker,MockAnswerGenerator(),{'b'},'[MARKER]',3,1)
        self.assertEqual(result.top_ids,['b'])
        self.assertEqual(set(result.reranker_details['scores']),{'qwen','bge'})
        self.assertEqual(len(result.reranker_details['scores']['bge']),3)

    def test_score_cache_refuses_across_pools(self):
        from geo_pipeline.track2 import ScoreCache
        qwen=Scores({'a':0.9,'b':0.8,'c':0.1,'d':0.95});bge=Scores({'a':-100,'b':2,'c':1,'d':3})
        model=EnsembleReranker({'qwen':qwen,'bge':bge})
        reference=lambda docs:EnsembleReranker({'qwen':Scores(qwen.scores),'bge':Scores(bge.scores)}).score_many('q',docs)
        cache=ScoreCache(model)
        first,_=cache.score('q',self.docs)
        self.assertEqual(first,reference(self.docs))
        pool=[self.docs[0],self.docs[1],Document('d','','d')]   # a and b again, next to a stronger document
        second,_=cache.score('q',pool)
        self.assertEqual(second,reference(pool))
        self.assertNotEqual(first[0],second[0])                 # a's fused score depends on the pool
        self.assertEqual(qwen.calls[1][1],['d'])                # members only scored the new document
        self.assertEqual((cache.hits,cache.misses),(4,8))
        self.assertEqual([r['doc_id'] for r in model.last_details['fused']],['a','b','d'])

    def test_truncation_from_any_member_is_reported(self):
        class Cut(Scores):
            def score_many(self,query,docs):
                self.last_truncated=[d.doc_id=='b' for d in docs]
                return super().score_many(query,docs)
        model=EnsembleReranker({'qwen':Scores(dict.fromkeys('abc',1)),'bge':Cut({'a':1,'b':2,'c':3})})
        model.score_many('q',self.docs)
        self.assertEqual(model.last_truncated,[False,True,False])

    def test_bge_reports_truncated_inputs(self):
        try:
            import torch
            import transformers
        except ImportError:self.skipTest('optional model dependencies')
        from types import SimpleNamespace
        from geo_pipeline.bge_reranker import BGEReranker
        class Inputs(dict):
            def to(self,device):return self
        class Tokenizer:
            def __call__(self,pairs,**kwargs):
                lengths=[3 if doc.endswith('long') else 2 for _,doc in pairs]
                if kwargs.get('truncation') is False:
                    return {'input_ids':[[1]*n for n in lengths]}
                return Inputs(input_ids=torch.ones(len(pairs),2,dtype=torch.long))
        class Model:
            device='cpu';dtype=torch.float32
            config=SimpleNamespace(num_labels=1,_commit_hash='test')
            def to(self,device):return self
            def eval(self):return self
            def requires_grad_(self,value):pass
            def __call__(self,input_ids):return SimpleNamespace(logits=torch.zeros(len(input_ids),1))
        with patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()),patch('transformers.AutoModelForSequenceClassification.from_pretrained',return_value=Model()):
            bge=BGEReranker(device='cpu',batch_size=2,max_length=2)
        bge.score_many('q',[Document('a','','short'),Document('b','','long'),Document('c','','long')])
        self.assertEqual(bge.last_truncated,[False,True,True])
        self.assertEqual(bge.metadata['truncated_inputs'],2)

    def test_cli_refuses_an_unreachable_gap(self):
        import contextlib, io
        from geo_pipeline import cli
        cfg={'backends':{'reranker':'ensemble'},'reranker_options':{'rrf_k':60},'min_score_gap':0.1}
        self.assertIn('can never be met',cli._ensemble_gap_error(cfg))
        cfg['min_score_gap']=0.001
        self.assertIsNone(cli._ensemble_gap_error(cfg))
        cfg.update(training_enabled=True,trainer_options={'min_score_gap':0.1})
        self.assertIn('trainer_options.min_score_gap',cli._ensemble_gap_error(cfg))
        self.assertIsNone(cli._ensemble_gap_error({'backends':{'reranker':'qwen'},'min_score_gap':0.1}))

    def test_bge_logits_and_batching(self):
        try:
            import torch
            import transformers
        except ImportError:self.skipTest('optional model dependencies')
        from types import SimpleNamespace
        from geo_pipeline.bge_reranker import BGEReranker
        class Inputs(dict):
            def to(self,device):return self
        class Tokenizer:
            def __init__(self):self.calls=[]
            def __call__(self,pairs,**kwargs):
                self.calls.append(pairs)
                return Inputs(input_ids=torch.ones(len(pairs),2,dtype=torch.long))
        class Model:
            device='cpu'
            config=SimpleNamespace(num_labels=1,_commit_hash='test')
            def to(self,device):return self
            def eval(self):return self
            def requires_grad_(self,value):self.frozen=not value
            def __call__(self,input_ids):
                assert not torch.is_grad_enabled()
                return SimpleNamespace(logits=(torch.arange(len(input_ids)).float()-2).reshape(-1,1))
        tok,model=Tokenizer(),Model()
        with patch('transformers.AutoTokenizer.from_pretrained',return_value=tok),patch('transformers.AutoModelForSequenceClassification.from_pretrained',return_value=model):
            bge=BGEReranker(device='cpu',batch_size=2)
            self.assertEqual(bge.score_many('query',self.docs),[-2,-1,-2])
            self.assertTrue(model.frozen)
            self.assertEqual(tok.calls[0],[('query','\na'),('query','\nb')])
            self.assertEqual(bge.score_many('q',[]),[])
