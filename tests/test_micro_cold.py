import os
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from harpq.micro_cold import visible_files, verify_views


class MicroColdTests(unittest.TestCase):
    def test_script_supervisor_reaches_and_rejects_writable_worker_view(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        try:from micro_cold_scope import qualify
        finally:sys.path.pop(0)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);shared=d/'shared';shared.mkdir();(shared/'row').write_bytes(b'x')
            raw=json.dumps({'external/model.gguf':[1,'x'],'shared/row':[1,'y']}).encode()
            (d/'files.json').write_bytes(raw);(d/'seal.json').write_bytes(b'{}')
            argv=['python','-u','scripts/qcompact_device.py',d/'p',shared,d/'m',d/'f',
                  'crc','wiki','play','out',d/'g','--row-index',d/'r']
            with patch('harpq.micro_cold.PAYLOAD',sha256(raw).hexdigest()):
                with self.assertRaisesRegex(ValueError,'writable worker view'):
                    qualify(d,sha256(b'{}').hexdigest(),argv)

    def test_model_aliases_include_both_grouped_base_views_but_not_other_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); p,s,g,t=d/'p',d/'s',d/'g',d/'t'
            names=['grouped/m.up_proj.0','grouped/m.up_proj.pages','packs/n.1',
                   'routing/fit.json','routing/rows.sha','shared/embedding']
            v=visible_files(names,p,s,t/'maps',t/'fit',g,t/'index')
            self.assertEqual(v['grouped/m.up_proj.0'],[g/'m.up_proj.0',p/'m.up_proj.0'])
            self.assertEqual(v['grouped/m.up_proj.pages'],[g/'m.up_proj.pages'])
            self.assertEqual(v['packs/n.1'],[p/'n.1'])
            self.assertEqual(v['routing/fit.json'],[t/'fit'])
            self.assertEqual(v['routing/rows.sha'],[t/'index'])
            with self.assertRaises(ValueError):visible_files(['external/model.gguf'],p,s,t/'m',t/'f',g,t/'i')

    def test_same_bytes_in_different_inode_do_not_prove_cold_model_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); model=d/'model';model.mkdir()
            (model/'weight').write_bytes(b'abc');alias=d/'alias';alias.write_bytes(b'abc')
            with self.assertRaises(ValueError):verify_views(model,{'weight':[alias]})
            alias.unlink();os.link(model/'weight',alias)
            self.assertEqual(verify_views(model,{'weight':[alias,model/'weight']}),2)
