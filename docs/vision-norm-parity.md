# Vision-tower parity: status and evidence (diff 0.625)

Status as of 2026-12-18: **unresolved, gated, untracked**. This document replaces
`test_vision_norm_outputs/metadata.json`, which was removed from version control
(it is a generated artifact; `.gitignore` covers `/test_vision_norm_outputs/`).

## Recorded measurement

From the last run of `scripts/test_vision_norm.py` (reference
`maritaca-ai/S5-nano` @ `fe3a3581c33cb22917770ef1987b7c6e30929425`,
transformers 5.24.0.dev0, torch 2.9.0+cpu, bfloat16, CPU):

| comparison | max abs diff |
| --- | --- |
| HF vs `zero_centered_norm=False` | **0.625** |
| HF vs `zero_centered_norm=True` | 35.0625 |
| False vs True | 35.6875 |

- Winner: `zero_centered_norm=False` (the ported default).
- Gate: `winner_diff < 1e-3` → **pass: false** (0.625 ≥ 1e-3).
- All 297 vision tensors loaded with `missing=0, unexpected=0` for both variants.

## What the evidence rules out

The norm hypothesis is dead: if the residual diff came from the RMSNorm weight
convention (`RMSNormZeroCentered` scales by `1 + weight`, weight init 0; plain
`RMSNorm` by `weight`), the two variants would differ wildly from each other and
from HF in a weight-scale pattern — yet both load every tensor cleanly and the
`False` variant is within 0.625 while `True` is off by 35. The remaining 0.625
is therefore a numerical/architectural difference elsewhere in the vision tower.

## Candidate causes (unordered, unverified)

1. **Input reshaping in the test's HF reference path.** The script feeds the HF
   model `pixel_values.reshape(-1, 3, 2, 16, 16).transpose(1, 2).contiguous()`
   before flattening; if this does not reproduce HF's expected patch layout, the
   reference itself is mis-fed and the diff is an artifact of the test, not the
   port. This should be checked first.
2. **Position-embedding interpolation.** `VisionModel.forward` synthesizes
   positions via bilinear grid interpolation
   (`bilinear_grid_indices_and_weights`); HF Qwen3.5-VL indexes its learned
   position table differently for non-native grid sizes.
3. **bf16 accumulation order.** 24 transformer blocks in bf16 without an
   fp32 accumulation path can drift O(0.1–1) on outputs of magnitude ~10;
   0.625 is plausibly within this band, but it cannot be confirmed without a
   fp32-vs-fp32 comparison run.

## How to resolve

1. Install the pinned transformers build that supports `qwen3_5`
   (the measurement above used 5.24.0.dev0 from git; the installed 4.57.x does
   not ship this model type).
2. Re-run `scripts/test_vision_norm.py`. Its exit code is now honest:
   `0` = parity within 1e-3, `1` = parity fails, `2` = HF reference could not
   run (parity unverified). It previously returned 0 in all cases.
3. If the diff persists, run the comparison in fp32 on both sides to separate
   cause (3) from causes (1)/(2), and validate the HF input layout (cause 1)
   against HF's own preprocessing before trusting either number.

Until then, the vision tower should be treated as **not parity-verified**; the
exit-code fix makes this visible to any CI gate instead of silently green.