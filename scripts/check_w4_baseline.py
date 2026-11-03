"""Dense baseline checkpoint coverage/integrity proof, not a compression benchmark."""
import tempfile
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from run_model_pilot import projection_layers
from prepare_w4_baseline import save_dense, install_dense


def main():
    torch.manual_seed(42)
    config = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
                        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    model = LlamaForCausalLM(config).half().eval()
    target = LlamaForCausalLM(config).half().eval()
    with tempfile.TemporaryDirectory(prefix='harpq-dense-proof-') as tmp:
        folder = Path(tmp)/'artifact'
        info = save_dense(model, folder, dict(condition='grid_rtn4', seed=None))
        assert len(info['matrices']) == 7
        assert info['physical_w4_bytes'] is None
        assert info['artifact_encoding'] == 'dense_fp16_replay_not_compressed'
        install_dense(target, folder)
        for name, layer in projection_layers(model).items():
            torch.testing.assert_close(layer.weight, projection_layers(target)[name].weight, atol=0, rtol=0)
        try:
            save_dense(model, folder, {})
            raise AssertionError('overwrite accepted')
        except FileExistsError:
            pass
        path = folder/info['matrices'][0]['file']
        original = path.read_bytes()
        path.write_bytes(original[:-1])
        try:
            install_dense(target, folder)
            raise AssertionError('corruption accepted')
        except ValueError as exc:
            assert 'hash' in str(exc)
        path.write_bytes(original)
        import json
        index = folder/'inventory.json'
        wrong = dict(info, matrices=info['matrices'][:-1])
        index.write_text(json.dumps(wrong))
        try:
            install_dense(target, folder)
            raise AssertionError('incomplete coverage accepted')
        except ValueError as exc:
            assert 'coverage' in str(exc)
    print('PASS: exact dense replay, all projections, no overwrite, corrupt/missing artifact rejection')


if __name__ == '__main__':
    main()
