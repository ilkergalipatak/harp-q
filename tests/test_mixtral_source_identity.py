import unittest

from harpq.checkpoint_block import TOKEN_IDS
from harpq.mixtral_plan import CONFIG_SHA, FIRST_SHA, REVISION, validate_block_source


class BlockSourceTests(unittest.TestCase):
    def setUp(self):
        self.receipt = dict(kind="pretrained", revision=REVISION, shard_sha256=FIRST_SHA,
                            config_sha256=CONFIG_SHA, tile_checks=28, input_ids=list(TOKEN_IDS))
        self.config = dict(model_type="mixtral", num_hidden_layers=32, hidden_size=4096,
                           intermediate_size=14336, num_attention_heads=32, num_key_value_heads=8,
                           num_local_experts=8, num_experts_per_tok=2)

    def test_pinned_source_and_geometry(self):
        validate_block_source("pretrained", self.receipt, self.config)
        for field in ("revision", "shard_sha256", "config_sha256", "kind", "input_ids", "tile_checks"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_block_source("pretrained", dict(self.receipt, **{field: None}), self.config)
        for field in self.config:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_block_source("pretrained", self.receipt, dict(self.config, **{field: 0}))

    def test_fixture_is_valid_but_cannot_move_between_labels(self):
        receipt = dict(self.receipt, kind="fixture", revision=None, shard_sha256="a"*64, config_sha256="b"*64)
        config = dict(self.config, num_hidden_layers=1, hidden_size=256, intermediate_size=512,
                      num_attention_heads=4, num_key_value_heads=2)
        validate_block_source("fixture", receipt, config)
        for kind, r, c in (("fixture", self.receipt, self.config), ("pretrained", receipt, config),
                           ("fixture", dict(receipt, shard_sha256=FIRST_SHA), config),
                           ("pretrained", self.receipt, config), ("unknown", receipt, config)):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_block_source(kind, r, c)
