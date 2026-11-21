import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('torch', 'transformers', 'peft')), 'optional model dependencies')
class TestAdapterToggle(unittest.TestCase):
    def test_adapter_disabled_gives_base_outputs(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Phi3Config, Phi3ForCausalLM
        from geo_pipeline.phi_rewriter import Phi35Rewriter
        torch.manual_seed(0)
        base = Phi3ForCausalLM(Phi3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                          num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                                          pad_token_id=0)).eval()
        ids = torch.tensor([[1, 5, 7, 9]])
        with torch.inference_mode():
            original = base(input_ids=ids).logits.clone()
        # init_lora_weights=False gives a nonzero adapter, as after training
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=['qkv_proj', 'o_proj'],
                                                init_lora_weights=False)).eval()
        rewriter = Phi35Rewriter.__new__(Phi35Rewriter)
        rewriter.model, rewriter.metadata = model, {'adapter_path': 'adapter'}
        self.assertTrue(rewriter.has_adapter)
        with torch.inference_mode():
            adapted = model(input_ids=ids).logits.clone()
            with rewriter.adapter_disabled():
                disabled = model(input_ids=ids).logits.clone()
            again = model(input_ids=ids).logits.clone()
        self.assertFalse(torch.equal(adapted, original))
        self.assertTrue(torch.allclose(disabled, original, atol=1e-6))
        self.assertTrue(torch.equal(again, adapted))  # re-enabled after the block
        rewriter.metadata = {'adapter_path': None}
        with rewriter.adapter_disabled():  # no adapter: a no-op context
            pass


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('torch', 'transformers')), 'optional model dependencies')
class TestBatchedGeneration(unittest.TestCase):
    def test_batched_equals_one_at_a_time(self):
        import torch
        from transformers import Phi3Config, Phi3ForCausalLM
        from geo_pipeline.phi_rewriter import Phi35Rewriter
        from geo_pipeline.types import Document

        class Tok:
            pad_token_id, eos_token_id = 0, 31

            def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, return_dict=False,
                                    return_tensors=None):
                text = ''.join(m['content'] for m in messages)
                ids = [1] + [ord(c) % 28 + 2 for c in text[:6 + len(text) % 9]]
                if return_dict:
                    class Inputs(dict):
                        def to(self, device):
                            return self
                    return Inputs(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long))
                return ids

            def decode(self, ids, skip_special_tokens=True):
                return ' '.join(str(int(i)) for i in ids)

        torch.manual_seed(0)
        model = Phi3ForCausalLM(Phi3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                           num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
                                           pad_token_id=0, eos_token_id=31)).eval()
        rewriter = Phi35Rewriter.__new__(Phi35Rewriter)
        rewriter.model, rewriter.tokenizer, rewriter.torch = model, Tok(), torch
        rewriter.max_input_tokens, rewriter.max_new_tokens, rewriter.insert_position = 64, 5, 'start'
        doc = Document('d', 'T', 'Some source text.')
        specs = [('short', 'sys'), ('a much longer instruction here', 'system prompt'), ('mid length', 'sys two')]
        rewriter.generation_batch_size = 1
        one = rewriter.generate_sentences(doc, 'q', specs)
        rewriter.generation_batch_size = 3
        batched = rewriter.generate_sentences(doc, 'q', specs)
        self.assertEqual(len(one), 3)
        self.assertEqual(batched, one)


    def test_empty_batch_rows_are_regenerated_alone(self):
        import torch
        from geo_pipeline.phi_rewriter import Phi35Rewriter
        from geo_pipeline.types import Document
        rewriter = Phi35Rewriter.__new__(Phi35Rewriter)
        rewriter.model = type('M', (), {'device': 'cpu'})()
        rewriter.insert_position, rewriter.generation_batch_size = 'start', 3
        rewriter._generate_batch = lambda batch: ['first', '', 'third'][:len(batch)]
        rewriter._generate = lambda messages: 'regenerated'
        out = rewriter.generate_sentences(Document('d', 'T', 'text'), 'q', [('a', 's'), ('b', 's'), ('c', 's')])
        self.assertEqual(out, ['first', 'regenerated', 'third'])
        rewriter.model.device = 'mps:0'                  # MPS: always one at a time
        calls = []
        rewriter._generate = lambda messages: calls.append(1) or 'one'
        self.assertEqual(rewriter.generate_sentences(Document('d', 'T', 'text'), 'q', [('a', 's'), ('b', 's')]), ['one', 'one'])
        self.assertEqual(len(calls), 2)
