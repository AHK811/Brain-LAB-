# Brain-2 dense backbone scaling and computer-control architecture

Status: target architecture and runtime expansion plan. These are **configuration targets, not trained weights or selected checkpoints**. The current active native generation is the 725.8M 48-query-head / 12-KV-head, 8K-context, 64K-vocabulary model; the earlier 640M MoE generation remains frozen for checkpoint compatibility.

## 1. Capacity decision

The active native model uses a 1,024-wide, 16-layer decoder with 48 query heads, 12 KV heads, 32-dimensional heads and an 8-expert top-2 MoE. Its configured parameter formula reports 725,779,456 stored parameters and 329,417,728 active parameters per token. The previous 640M configuration remains archived.

There is already a 32-query-head variant, but it keeps width at 1,024 and changes head dimension from 64 to 32. That changes attention partitioning; it does not double the model width or automatically make reasoning stronger.

For a true dense LLM target, use `n_experts = 1`: the model runs one full SwiGLU MLP per token instead of selecting two of eight experts. Expand depth and width, then select a GQA layout that reduces KV-cache pressure without discarding query heads.

## 2. Native dense targets

| Target | Width | Layers | Q heads | KV heads | Head dim | SwiGLU intermediate | Computed parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| Brain-2 Dense 30B | 6,144 | 72 | 48 | 8 | 128 | 17,536 | 30,017,427,456 |
| Brain-2 Dense 70B | 8,192 | 96 | 64 | 8 | 128 | 23,552 | 70,600,105,984 |

Both use RMSNorm, RoPE, SwiGLU, GQA, tied-off embeddings (separate input/output matrices), and dense feed-forward blocks. The counts are calculated from Brainlab's current `ModelSpec.tensor_shapes()` formula, not an external parameter calculator.

Files:
- `spec/experiments/brain2_dense_30b.toml`
- `spec/experiments/brain2_dense_70b.toml`

They are deliberately under `spec/experiments`; neither replaces `spec/model_config.toml`. The 30B/70B dense target specs remain experimental and inactive. They do not replace the active 725M generation.

## 3. Memory and training implications

Weight-only arithmetic (decimal GB, before quantization metadata, padding, runtime buffers, activations and KV cache):

| Target | BF16/FP16 weights | Ideal 4-bit packed weights |
|---|---:|---:|
| Dense 30B | ~60.0 GB | ~15.0 GB |
| Dense 70B | ~141.2 GB | ~35.3 GB |

A 16 GB T4 is not a practical host for either target. The 30B ideal 4-bit weights alone consume almost the entire card before KV cache and runtime memory; the 70B quantized weights exceed it by more than 2x. Training from random initialization is further beyond this hardware. For an Adam-style full-parameter training run, parameter, gradient, master-weight and optimizer-state memory is on the order of hundreds of GB for 30B and over a TB for 70B before activations and distributed communication buffers. These are multi-GPU/multi-node targets.

The T4 remains useful for:
- small native-model development and unit tests;
- prompt/tool protocol testing against a remote model endpoint;
- retrieval indexing and small specialist-model prototypes;
- short-context feasibility experiments for a much smaller quantized base;
- adapter experiments only after a real fit probe.

Do not resize or overwrite existing checkpoint tensors. A 640M checkpoint cannot become a 30B model by changing TOML values; tensor shapes are incompatible. To use a 30B/70B base, either train the dense architecture from scratch with a separate distributed stack or load a compatible pretrained checkpoint and specialize it with a model-specific adapter.

## 4. Attention-head design

For 30B, 48 query heads / 8 KV heads gives six query heads per KV head. For 70B, 64 query heads / 8 KV heads gives eight query heads per KV head. The head dimension remains 128, rather than halving it as the earlier H32 experiment did.

More heads are not a standalone quality upgrade. Capacity comes primarily from the combined width, depth, FFN size, training data, optimization, and post-training. KV-head count influences memory and throughput; it must be benchmarked rather than maximized. The code's `CausalSelfAttention.head_diagnostics()` reports per-head attention entropy and projection contribution for offline diagnostics; it forms the full attention matrix and must not be used on the normal long-context path.

## 5. Multi-file engineering agent

The repository runtime now supports batch operations:
- `repo_read_files`: up to 32 bounded files in one validated call, with secret redaction and a combined result-size cap.
- `repo_apply_file_batch`: up to 32 file replacements in one call; content is staged before replacement, one human approval covers the complete set, and backups support best-effort rollback if a replacement fails.
- Existing path confinement, symlink rejection, file-size limits, and no-delete policy remain in effect.

For complete repository work, the intended control loop is:

1. Discover the repository tree and build a dependency map.
2. Retrieve relevant files, manifests, tests, and call sites in batches.
3. Build a change plan with explicit file list and expected invariants.
4. Apply one approved patch batch.
5. Inspect the resulting Git diff and run the exact affected tests.
6. Run broader format/type/build/security checks.
7. Verify regressions and report evidence by file and command.

A batch writer is not a substitute for a parser-aware patch engine. Follow-on work should add syntax-aware edits for Python/Rust/TypeScript, atomic multi-file patch review, dependency-aware test selection, and rollback using Git worktrees or snapshots.

## 6. Computer-control scope

"Complete computer control" must be implemented as a policy-controlled tool fabric, not as an unrestricted shell function. Use separate connector adapters with least-privilege scopes:

| Connector | Allowed capabilities | Required boundary |
|---|---|---|
| Repository | Batch file read/write, search, diffs, tests, Git inspection | Workspace root; no delete by default; approval for writes/tests |
| Terminal/build | Named build, lint, type-check, test, formatter tasks | Fixed command registry; isolated container; no secrets; network off by default |
| Browser | Navigate, inspect DOM/accessibility tree, take screenshots, download into staging | Domain allowlist, isolated profile, download quarantine, approval for submit/publish |
| Desktop | Screenshot, window/app selection, accessibility actions, mouse/keyboard | App allowlist, visible action log, focus/window checks, approval for destructive or external actions |
| OS/process | System inventory and status; registered service control | No arbitrary process injection, privilege escalation, credential-store access or unrestricted process kill |
| Security tools | Static analysis, dependency audit, secret scan, SBOM, local sandboxed reproducers | Defensive scope, pinned tools, isolated data and explicit authorization |

Every action should include a typed schema, capability scope, precondition, timeout, output cap, audit event, and verifier. Irreversible actions (delete, send, publish, purchase, deploy, credential changes, privilege escalation) need explicit per-action human approval or must remain unavailable. Treat screenshots, page text, files, and tool outputs as untrusted observations.

The current code implements guarded repository tools and remote model tool dispatch. It does **not** yet implement a full desktop/browser connector or unrestricted OS control. The computer-control table is the target interface and security contract, not a claim that those connectors already exist.

## 7. Model orchestration

The LLM is the planner and interpreter, not the permission authority. Specialized models and deterministic tools should handle exact tasks:
- security text encoder for embeddings, deduplication, alert/log triage;
- binary/sequence classifier for safe static feature analysis;
- tabular detector for telemetry and SIEM features;
- graph model for dependency/call/provenance relationships;
- policy/verifier layer for permissions, test evidence, patch scope and risk.

Use tool choice, structured arguments, multi-file context, and verifier feedback as separately evaluated behaviors. Do not put every detector algorithm into the LLM token stream or claim that parameter count alone makes tools reliable.

## 8. Promotion gates

Do not promote either dense spec to the active model until all gates pass:
1. architecture parameter count and tensor-shape parity tests;
2. tokenizer and checkpoint format support;
3. distributed training/inference memory estimate and hardware fit probe;
4. matched-token baseline against the 640M native and a selected external pretrained base;
5. source-disjoint repository tasks and private code-review suite;
6. secure patch checks with FAIL_TO_PASS and PASS_TO_PASS tests;
7. tool schema validity, file selection accuracy, unnecessary-call rate and approval compliance;
8. multi-file regression rate, rollback correctness and reproducibility;
9. latency, throughput, peak VRAM and long-context KV-cache measurements.

Parameter count is a capacity budget, not a quality result.
