# Trainable GPT-2-Comparable LLM — Modernized 124M (v5.1)

A complete, trainable, checkpointable **~124M-parameter** autoregressive language model
in a single Jupyter notebook (`gpt2_modern_trainable-v5.1.ipynb`), matching GPT-2 Small
scale (12 layers · 768 dim · 1024 context · tied embeddings) with modern refinements:
Pre-Norm + RMSNorm · RoPE · QK-Norm · SwiGLU · GQA-capable SDPA · fused QKV/gate-up
GEMMs · static-shape KV-cache decode · logits-free chunked-CE training ·
document-boundary masking · exact-resume checkpointing · temperature / top-k / top-p /
min-p / repetition-penalty generation (streaming + multi-sample).

Checkpoint `format_version` is **5**; v3/v4/v5 checkpoints still load (the notebook
contains a fused-weight migration shim). Full changelog, known limitations, and scaling
guidance live in the notebook's final section (§10) and in `CHANGELOG.md`.

## Quickstart

1. Install dependencies (PyTorch first, for your platform/CUDA build):

   ```bash
   pip install -r requirements.txt
   # optional, for the real TinyStories corpus and safetensors export:
   pip install "datasets>=2.14" "safetensors>=0.4"
   ```

   The notebook's first cell also installs anything missing (tiktoken, matplotlib,
   optionally datasets) with the same version floors, and requires torch to be present.

2. **First run — verify everything in seconds:** open the notebook, set
   `PRESET = "tiny_debug"` in §1, and run all cells top-to-bottom. This trains a tiny
   4-layer model for a few smoke steps, generates text, and finishes with the
   self-verification suite (40 structural checks: causality, KV-cache equivalence,
   checkpoint round-trips, exact resume, padded-vocab isolation, chunked-CE and
   gradient-checkpointing equivalence, GQA, doc masking, LR schedule, …).

3. **Real training:** set `PRESET = "gpt2_124m"`, raise `MAX_STEPS` / `MAX_DOCS`
   (§4–§5) for a serious run, and run on a GPU (A100/L4/3090/4090-class). With no
   network/`datasets`, it falls back to a tiny built-in corpus for smoke tests only.

## Layout

| File | Purpose |
| --- | --- |
| `gpt2_modern_trainable-v5.1.ipynb` | The entire project: config → model → data pipeline → training → generation → self-verification (§1–§10) |
| `requirements.txt` | Pinned floors for runtime deps (incl. the `filelock>=4.3.0` audit floor) |
| `CHANGELOG.md` | Release notes; the v5.1 polish pass is recorded there |
| `data_cache/` (generated, git-ignored) | `train.bin` / `val.bin` uint16 memmaps + `*.boundaries.npy` + `meta.json` |
| `modern_gpt2_checkpoint.pt`, `best_model_checkpoint.pt` (generated, git-ignored) | Latest / best-val checkpoints (atomic writes) |

## Configuration highlights

- `PRESET`: `"gpt2_124m"` (default) or `"tiny_debug"`.
- `TOTAL_BATCH_TOKENS` derives `GRAD_ACCUM_STEPS`, keeping tokens/optimizer-step
  constant across batch/context changes; `LR_SCHEDULE` is `"cosine"` or `"wsd"`.
- `AUTO_RESUME=True` resumes weights + optimizer + RNG + exact data order.
- `USE_DOC_MASK=True` enables document-boundary attention (needs bins rebuilt once
  with `FORCE_REBUILD_BIN=True`); DDP is opt-in via
  `torchrun --nproc_per_node=N gpt2_modern_trainable-v5.1.ipynb`.
- Sharing/inference: `export_weights(model, "model.safetensors")` (or `.pt`) writes
  pure-tensor weights loadable with `weights_only=True`, plus a JSON config sidecar.
  Full training checkpoints are pickle-based (`weights_only=False`) — only load
  checkpoints you trust.

## Verification

Open the notebook, set `PRESET = "tiny_debug"` in §1, and run all cells
top-to-bottom: a short smoke train runs first (set `MAX_STEPS` in §5 for a longer
one), then §9 executes the self-verification suite — 40 checks on CPU, 42 where
native GQA SDPA is available (the two GQA checks skip otherwise).

Dependency audit (the `filelock>=4.3.0` floor in `requirements.txt` came from this):

```bash
pip install pip-audit && pip-audit -r requirements.txt
# No known vulnerabilities found (2026-12, fresh resolve).
```

## v5.1 polish pass — headline fixes

- **Logged training loss was inflated by `GRAD_ACCUM_STEPS`** (window sum instead of
  mean). Gradients were always correct; the printed/plotted loss and its EMA were not.
  Now the mean, with one GPU→CPU sync per optimizer step instead of per micro-step.
- **Validation** now uses the chunked-CE forward (no full `(B,T,vocab)` logits tensor).
- **DDP:** validation all-reduce placed on the correct device for NCCL, and the
  validation loader is sharded per rank instead of redundantly evaluated everywhere.
- Sampler validation/filter logic unified (batched sampler now validates `top_p`);
  config/data guards raise `ValueError` (survive `python -O`); checkpoint/export
  parent-dir creation, temp cleanup, and an opt-in `weights_only` load; leaner `.pt`
  export. Details in `CHANGELOG.md`.
