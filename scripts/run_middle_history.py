"""Only the fixed temporal partition changes in the already verified full causal graph."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import score_middle_language as previous
from middle_history import spans
from middle_language import table


def run(arm):
    frozen=spans(arm)
    assert previous.digest(Path(previous.__file__))==os.environ["LANG_SOURCE_PIN"]
    def selected(name,plan):
        assert name==arm
        return table("dual",plan)
    with previous.gpu_lock(previous.GPU),previous.t.inference_mode(),patch.object(previous,"spans",lambda:frozen),patch.object(previous,"table",selected):
        previous.run(arm)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    run(sys.argv[1])
