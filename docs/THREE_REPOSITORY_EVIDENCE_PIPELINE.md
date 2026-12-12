# Three-Repository Evidence Pipeline (v1)

## Purpose

This document defines the hand-off contract between the Text-to-Image research methodology, Aetherion Studio's inference implementation, and Brute Genius's parameter-space optimizer. The repositories remain independently versioned and independently reviewable.

## Roles

| Repository | Responsibility | Output |
|---|---|---|
| Text-to-Image | Research methodology, model/task definitions, benchmark protocol, provenance rules | Canonical evidence schema and benchmark methodology |
| Aetherion Studio | Model catalog, runtime adapters, artifact identity, actual inference, local measurement | Evidence records conforming to the canonical schema |
| Brute Genius | Enumerate discrete parameter tuples and optimize only evidence-qualified candidates | Ranked results that retain evidence record IDs and measured metric provenance |

Brute Genius is not a model-discovery crawler. Catalog discovery and source verification happen before optimization.

## Independent mathematical verification

Mathematical verification is a separate provenance track from empirical inference benchmarking. The optional `mathematical_verification` object records the verifier, its role, the scope checked, the basis of the check, and any available immutable run/input/result references.

The Text-to-Image project owner has stated that the project's mathematics were verified by Brute Genius (`ljrseals-dev/redesigned-fiesta`). Preserve that attribution. Until a specific verifier version/commit, run reference, and hashed inputs/results are attached, encode the attribution as `status: owner_attested`; do not invent missing identifiers. Upgrade it to `reproducible` only when those artifacts are available.

Brute Genius is an exhaustive combinatorial search and scoring MCP server over a predefined discrete search space. Its enumeration and scoring can verify evaluated combinations and calculations within that declared space; this record must not misrepresent it as a general-purpose theorem prover or claim formal proof unless a separate proof artifact supports that claim. **No changes to the original Brute Genius repository are permitted.** Any future integration must use the owner's isolated self-fork workflow.

A mathematical-verification record does not change `status`, does not create benchmark metrics, and cannot promote a model to `benchmarked`. Only real inference and measured benchmark artifacts can do that.

## Evidence states

- `catalog_verified`: model card, license, artifact source, task, quantization, and runtime compatibility have been checked. This state is not proof of performance.
- `benchmarked`: a real inference run completed and recorded measured metrics, a run ID, immutable source commit, hardware, runtime version, prompt-set hash, and artifact SHA-256 hashes.
- `estimated` and `simulated` measurements may be retained for diagnostics, but must never be promoted to `benchmarked`.

A benchmark record must use `provenance.measurement_kind = measured`. Estimates, heuristic VRAM floors, simulated provider outputs, and capability-registry declarations are not measured evidence.

## Canonical artifact

The machine-readable contract is `schemas/benchmark-evidence.schema.json`. Each record identifies one model + task + artifact quantization + runtime + hardware tuple. Artifact file hashes identify the exact weights and adapters. The workflow hash identifies the inference workflow/configuration where available.

A catalog record may omit metrics. A benchmarked record must include measured metrics and `benchmark_run_id`. Keep raw images and machine-readable metric output in a versioned artifact bundle; the record's `outputs` entries are relative paths or immutable artifact URLs, not machine-local absolute paths.

## Promotion and gating

1. Register model source and license in Aetherion.
2. Verify task/runtime/quantization compatibility. This is a candidate gate, not an inference-fit guarantee.
3. Pin model revision and hash every model component used.
4. Execute on the declared hardware and runtime. Record failures as well as successes.
5. Emit a `benchmarked` record only after real inference and metric collection.
6. Brute Genius may rank a tuple only when a matching `benchmarked` record exists for the exact tuple. It must preserve the evidence record ID in its result.
7. Missing evidence means `unverified`, not zero quality and not a guessed benchmark.

## Benchmark rules

- Pre-register prompt set and hash it.
- Keep prompts, negative prompts, dimensions, steps, scheduler, guidance, seed set, and edit masks fixed across comparable runs.
- Use at least three seeds per prompt for comparative claims; record the actual count.
- Separate model load, compile/warm-up, and steady-state inference latency.
- Report median and p95 latency, peak RAM/VRAM, task-specific quality metrics, and failures/OOMs.
- Do not compare metrics produced by incompatible prompt sets or scoring-tool versions as if they were directly equivalent.
- Publish limitations and raw output bundle references.

## Non-goals and safety

- No automatic model downloads from the optimizer.
- No automatic license acceptance.
- No optimizer launch as part of cataloging or benchmark export.
- No claim that Ming GGUF works in stock llama.cpp. The current declared candidate runtime is ComfyUI-GGUF.
- No estimate or heuristic is promoted to a measured result.
- No PR in one repository implicitly authorizes merging another.

## Versioning

Schema changes require a version bump and compatibility notes. Consumers must reject unsupported major schema versions and preserve unknown metric keys when possible.
