# Bounded device-pool implementation

Implement the user-approved `docs/SPEC_DEVICE_POOL.md`. Work is sequential: pool ownership and
bridge admission → lifetime/failure proof → matched transfer measurement. Preserve the allocating
API as control; pooled consumers use an owned stream. No model/cache/overlap claims.

1. Establish isolated Linux CPU/profile gate, then add capacity/admission tests and the smallest
   pool-to-bridge implementation. Validate before expanding.
2. Add controlled pending-consumer, move/facade lifetime and fault-injection tests; prove that
   deleting the consumer wait breaks verification. Complete CPU/CUDA/UBSan gates.
3. Add a pooled mode to the existing transfer runner with deterministic validation tests; compare
   identical workloads with integrity enabled. Record evidence and update handoff, then checkpoint.

Tasks and acceptance checks are tracked in `tasks/todo.md`. Test in
`/home/ilkergalipatak/harpq-pool.s0G7oL/repo`; leave primary Linux checkout unchanged.
Risks: premature reuse (owned stream + blocking release), error-path lifetime (RAII + death tests),
timing attribution (same sweep/settings, no compute overlap), unavailable sanitizer (explicit report).
The user requested implementation of the approved spec; no further product choice is outstanding.
