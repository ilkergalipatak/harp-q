# Dependency locks

- `runtime.lock` is the exact NumPy version used by the Mac reference suite.
- `build.lock` is the exact setuptools/wheel pair used to validate the source distribution.
- `pilot-linux.lock` is the complete `pip freeze` from the isolated Python 3.12 RTX 4090
  pretrained pilot. It includes PyTorch 2.7.1+cu126 and Transformers 4.51.3; it is optional,
  Linux-specific, and does not replace the NumPy reference or packaging locks. Install in a
  separate venv with `--extra-index-url https://download.pytorch.org/whl/cu126` after checking
  the driver. The wheel's CUDA 12.6 runtime is distinct from system nvcc 12.0.140.

The test suite itself uses `unittest` from the Python standard library. Linux/CUDA dependencies
are recorded only after the target driver/toolkit matrix is profiled; they must not be guessed
from the Mac environment. This pilot lock freezes a tested research environment, not a claim of
current security support or a production deployment recommendation.
