# Pinned private dependencies

Only the native container reader/test probe uses these header-only MIT libraries. The CPU
quantizer/codec and GPU kernels do not depend on them. No installation scripts, transitive
dependencies, configure-time downloads or system package changes are required.

- [nlohmann/json](https://github.com/nlohmann/json/tree/v3.12.0), v3.12.0, source commit
  `55f93686c01528224f448c19128836e7df245f72`; `single_include/nlohmann/json.hpp` copied unchanged.
  SHA-256 `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63`.
  License: `nlohmann/LICENSE.MIT`, SHA-256
  `46a65cffd1ea955132d95a8dd921640714a8d6b537d2e4e482d31145ae95b603`.
- [PicoSHA2](https://github.com/okdshin/PicoSHA2/tree/161cb3fc4170fa7a3eca9e582cebd27cc4d1fe29),
  commit `161cb3fc4170fa7a3eca9e582cebd27cc4d1fe29`, `picosha2.h` copied unchanged with embedded
  MIT license. SHA-256 `b13c180161ffac8d0adc81e033e493c409457c4d1258ab9781ac80579ba3bdd8`.

JSON has bounded input/depth, duplicate-key rejection and typed integer checks at the reader
boundary. SHA-256 uses a 64 KiB streaming buffer; it is not an authentication/signature system.
Updates require explicit source/hash/license review and rerunning native contract/sanitizer tests.
