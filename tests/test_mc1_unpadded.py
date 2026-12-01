import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'requires the pinned Torch/Transformers model environment')
class UnpaddedAttention(unittest.TestCase):
    def test_mixed_width_and_mixed_offsets_match_two_independent_models(self):
        import torch
        from transformers import MistralConfig,MistralForCausalLM
        from transformers.cache_utils import DynamicCache
        from harpq.mc1_unpadded import forward
        with torch.random.fork_rng(devices=[]),torch.inference_mode():
            torch.manual_seed(271)
            cfg=MistralConfig(hidden_size=64,intermediate_size=128,num_attention_heads=4,
                              num_key_value_heads=2,num_hidden_layers=2,vocab_size=100)
            cfg._attn_implementation='eager';model=MistralForCausalLM(cfg).eval()
            real=[DynamicCache(),DynamicCache()];ref=[DynamicCache(),DynamicCache()]
            prefix=torch.randn(1,17,64)
            for cache in (real[0],ref[0]):model(inputs_embeds=prefix,past_key_values=cache,use_cache=True)
            for widths,past in (([1,16],[17,0]),([1,1],[18,16])):
                x=[torch.randn(1,n,64) for n in widths];calls=[]
                def project(module,lanes):
                    calls.append((id(module),[v.shape[1] for v in lanes]))
                    return [module(v) for v in lanes]
                out,geometry=forward(model,project,x,real)
                self.assertEqual(len(set(k for k,_ in calls)),14)
                self.assertEqual([v for _,v in calls],[widths]*14)
                self.assertEqual(geometry,[[[n,p,n+p] for n,p in zip(widths,past)]]*2)
                for v,cache,want,got in zip(x,ref,real,out,strict=True):
                    z=model(inputs_embeds=v,past_key_values=cache,use_cache=True)
                    self.assertTrue(torch.equal(got,z.logits[0]))
                    for a,b in zip(cache.key_cache+cache.value_cache,want.key_cache+want.value_cache,strict=True):
                        self.assertTrue(torch.equal(a,b))
