# Changelog

## v5.1 — polish pass on v5 (2026-12-13, non-breaking)

Checkpoint `format_version` stays **5**; v3/v4/v5 checkpoints still load unchanged.
The notebook artifact was renamed `gpt2_modern_trainable-v4.ipynb` →
`gpt2_modern_trainable-v5.1.ipynb` to match its content version.

### Fixed

- **Logged training loss inflated by `GRAD_ACCUM_STEPS` (real bug).** The training
  loop appended the *sum* of micro-step losses to `history["train_loss"]`, so the
  printed/plotted loss (and its EMA) was exactly `GRAD_ACCUM_STEPS`× the true mean CE
  (e.g. 37.20 logged vs 9.30 mean/val-scale on `tiny_debug`, where grad-accum = 4).
  Gradients were never affected (each micro-step backprops `loss/GRAD_ACCUM_STEPS`).
  Now logs the window mean. Histories saved by v5 runs keep the old inflated scale.
- **DDP validation all-reduce device.** `evaluate_loss` always built its reduction
  tensor on CPU, which crashes under an NCCL backend (NCCL supports CUDA tensors
  only). The tensor now goes on the rank's CUDA device in GPU runs, CPU otherwise.
- **Batched sampler never validated `top_p`** (single sampler did). Both samplers now
  share `_validate_sampling_args` / `_apply_sampling_filters`; outputs are
  bit-identical for all previously-valid inputs (verified against golden captures).
- **`_collect_stats` leak.** If a stats-collecting micro-step raised, the flag stayed
  on and every later forward paid stats collection + a sync. Now reset in `finally`.
- **Script portability.** Removed a redundant `global` statement in §9 that made the
  concatenated cells a `SyntaxError` as a plain `.py` (harmless under Jupyter,
  blocking for `nbconvert`/script use). The full notebook now compiles as one script.

### Improved

- **Validation memory:** `evaluate_loss` uses the logits-free chunked-CE forward
  (`ce_chunk_size`, default `CE_CHUNK_SIZE`) — eval no longer materializes the full
  `(B, T, vocab)` logits tensor. Loss values identical (covered by a new check:
  `evaluate_loss == direct eval CE`).
- **Training throughput:** micro-step losses accumulate as detached tensors and sync
  to CPU once per optimizer step, instead of a `loss.item()` GPU sync per micro-step.
- **DDP validation sharding:** with `torchrun` (world_size > 1) the validation loader
  uses `DistributedSampler`; each rank evaluates only its shard and the existing
  weighted all-reduce produces the global loss (previously every rank redundantly
  evaluated the full validation set). Single-process behavior unchanged.
- **Export memory:** `.pt` export no longer clones every tensor after
  `state_dict().cpu()` (peak export memory roughly halved; the `.safetensors` branch
  keeps its clone because that format forbids shared storage).
- **Repetition penalty:** dedup via `dict.fromkeys` (O(n)) instead of `sorted(set(...))`
  in both samplers.

### Robustness

- Config/data guards raise `ValueError` instead of `assert`, so validation survives
  `python -O` (ModelConfig fields, tokenizer-vocab match, uint16 range, corrupt/empty
  `.bin` reuse check, memmap width check, `WSD_DECAY_FRAC` range).
- Unknown `LR_SCHEDULE` now raises `ValueError` instead of silently falling back to cosine.
- `save_checkpoint` / `export_weights` create parent directories and remove their
  temp files if the write fails (no partial temps left behind).
- `load_checkpoint` accepts `weights_only=` (default `False`, unchanged for training
  checkpoints) and raises a clear error for files that are not checkpoints at all
  (a `.pt` export passed to it loads weights-only at step 0, as before).
- Dependency-setup cell pins version floors (`tiktoken>=0.7`, `matplotlib>=3.8`,
  `datasets>=2.14`), mirroring `requirements.txt`.

### Packaging / docs

- Added `README.md` (quickstart, layout, configuration, verification), `requirements.txt`
  (floored runtime deps + audit floor), `.gitignore` (data/checkpoints/exports were
  one `git add .` away from being committed), and this changelog.
- **Dependency audit (pip-audit, 2026-12):** 30 CVEs, all in transitive
  `filelock 4.2.4` (fixed in `filelock>=4.3.0`). Torch leaves `filelock` unbounded and
  `requirements.txt` now floors it, so fresh installs resolve clean. Direct deps
  (torch, numpy, tiktoken, matplotlib and their other transitives) had no findings.
- Fixed stale checkpoint filenames in §5/§10 docs (`latest.pt`/`best.pt` →
  `CHECKPOINT_PATH`/`BEST_CHECKPOINT_PATH` constants).
- Self-verification suite extended 34 → 40 checks on CPU (42 where native GQA
  SDPA is available — those two checks skip otherwise): LR boundaries, WSD plateau,
  chunked CE with z-loss, batched `top_p` validation, `ValueError` config guard,
  `evaluate_loss` vs direct CE, memmap edge lengths).

## v5 — TODO backlog (previous release)

See §10 of the notebook for the full v5-vs-v4 and v4-vs-v3 changelogs: exact-resume
`ResumableSampler`, streaming atomic memmap prep with dedicated validation split,
logits-free chunked-CE training, fused QKV/gate-up GEMMs with pre-v5 checkpoint
migration, native `F.rms_norm`, static-shape KV-cache, auto grad-accum, best-checkpoint
retention + pure-tensor `export_weights`, MFU/max-logit telemetry, opt-in DDP,
document-boundary masking, `min_p` sampling, `generate_stream`, shared-prefill
multi-sample generation, and sliding-window cache-full fallback.
