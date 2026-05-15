# LL-Gaussian Current Project Overview

This document summarizes the current training pipeline, decomposition strategy,
loss design, and pseudo-GT integration path in the repository.

## 1. High-Level Goal

The project targets low-light 3D scene reconstruction and enhancement with a
Gaussian Splatting representation. The current mainline tries to separate:

- scene reflectance `R`
- scene illumination `L`
- hard residual errors `E_res`

so that the rendered low-light image is mainly reconstructed as:

```text
I_low ~= R * L + E_res
```

and the enhanced image is produced as:

```text
I_enhanced = R * L_enhanced
```

where `L_enhanced` is an enhancement-oriented illumination branch.

## 2. Current Representation

### 2.1 Reflectance branch

The current reflectance path is no longer the original per-offset RGB MLP-only
design. It is now factorized into three levels:

1. Anchor-level base color:
   - parameter: `base_log_reflectance`
   - shape per anchor: `3`
   - interpretation: coarse log-reflectance base `B0`

2. Offset-level detail:
   - parameter: `reflectance_offset_delta`
   - shape per anchor: `n_offsets x 3`
   - interpretation: bounded local log-detail for each offset

3. Lightweight decoder refinement:
   - module: `mlp_reflectance_decoder`
   - input: anchor feature + local geometry
   - output: offset-level RGB refinement

The effective reflectance is built inside
`scene/gaussian_model.py::get_reflectance_with_detail` and the downstream
reflectance decoder path.

### 2.2 Illumination branch

The main illumination path is now SG-based rather than the old scalar-per-offset
illumination head.

- mode: `illumination_mode = sg`
- switch: `use_sg_illumination`
- representation: spherical Gaussian lobes with learned parameters

This branch is view-aware and is evaluated in `gaussian_renderer/__init__.py`.

The renderer currently exports:

- `render_illumination`
- `render_illumination_enhanced`
- `render_reflectance`
- optionally `render_residual`

### 2.3 Residual branch

Residual is retained as a late-stage local correction branch. Its job is not to
carry the entire image, but to absorb difficult errors after `R * L` has already
explained most structure.

Current control strategy:

- residual is inactive before `residual_start_iter`
- after activation it ramps in gradually with `residual_ramp_iters`
- it is restricted by a hard mask built from high-error and highlight regions

## 3. Current Decoupling Strategy

The current mainline aims for:

1. `R` learns stable scene color and structure.
2. `L` learns low-light shading and lighting variation.
3. `L_enhanced` learns enhancement gain and color recovery.
4. `Residual` only fixes difficult local leftovers.

This differs from the original simpler formulation:

- old `R`: per-offset RGB reflectance, directly predicted
- old `L`: per-offset scalar illumination, repeated to 3 channels later

The new version keeps the interpretability of `R * L`, but gives `R` more
explicit anchor/detail structure and gives `L` a richer SG illumination model.

## 4. Training Pipeline

### 4.1 Warmup stage

When `--warmup` is enabled:

- a short warmup run is executed first
- pseudo-GT preparation is now skipped during warmup
- enhancement losses are inactive in warmup

This avoids wasting time on StableSR or external pseudo-GT generation before the
enhancement branch is actually used.

### 4.2 Main stage

After warmup, or in direct training mode:

1. Cameras are loaded.
2. `enhance_ratio` is estimated from average scene brightness.
3. Pseudo-GT is prepared once:
   - StableSR backend, or
   - external backend
4. Each iteration renders:
   - reflectance
   - illumination
   - enhanced illumination
   - depth
   - residual if enabled
5. Low-light reconstruction and enhancement losses are optimized jointly.

## 5. Pseudo-GT Backends

### 5.1 StableSR backend

Default backend:

- parameter: `--pseudo_gt_backend stable_sr`
- cache directory: `diffusion_prior_<enhance_ratio>`

Process:

1. Export implicit input as `original_image * enhance_ratio`
2. Refine with StableSR
3. Save cache as `{uid}.png`
4. Load cached RGB pseudo-GT for enhancement guidance

### 5.2 External backend

Optional backend:

- parameter: `--pseudo_gt_backend external`
- cache directory: `diffusion_prior_<pseudo_gt_name>_<enhance_ratio>`

Required CLI:

```bash
bash scripts/your_wrapper.sh \
  --input_dir <exported_input_dir> \
  --output_dir <pseudo_gt_cache_dir> \
  --scene_name <scene_name> \
  --enhance_ratio <enhance_ratio> \
  --gpu <gpu_id>
```

Current training-side behavior:

- checks if all expected `{uid}.png` already exist
- if complete, skips generation
- if incomplete, exports inputs and runs the wrapper
- after generation, reloads and resizes outputs to camera resolution if needed

### 5.3 Environment isolation

The external backend is launched through a subprocess shell command from
`train.py`. If `--pseudo_gt_conda_env` is provided, the subprocess:

1. sources `conda.sh`
2. activates the requested environment
3. runs the wrapper script

This does not mutate the main LL-Gaussian Python process.

## 6. RetinexFormer External Backend

Current wrapper:

- `scripts/generate_retinexformer_pseudo_gt.sh`

Expected location:

- `submodules/Retinexformer`

Behavior:

1. Reads exported PNG inputs.
2. Creates a temporary `lq/` and dummy `gt/` folder.
3. Rewrites a temporary RetinexFormer YAML to point `dataroot_lq` and
   `dataroot_gt` to those folders.
4. Runs `Enhancement/test_from_dataset.py`.
5. Writes outputs directly into the pseudo-GT cache directory as `{uid}.png`.

Important compatibility note:

RetinexFormer's `LOL_v2_real` path does not actually consume `--input_dir`
directly during testing. It reads `dataroot_lq` and `dataroot_gt` from YAML and
iterates over paired files. That is why the wrapper generates a temporary YAML
instead of simply forwarding the input directory.

## 7. Current Enhancement Loss Design

Enhancement losses become active after `update_from`.

### 7.1 Degree and smoothness constraints

- `L_degree`
- `L_smooth_enhancement`

These regulate how far `L_enhanced` moves away from the low-light illumination
without becoming spatially unstable.

### 7.2 Weak color statistics supervision

The current branch keeps weak color correction instead of strong direct forcing:

- channel mean alignment
- channel std alignment
- green-bias penalty

These act on:

```text
image_enhanced_pred = reflectance * illumination_enhanced
```

and are meant to correct residual green bias without dominating texture learning.

### 7.3 `L_diff` guidance

`L_diff` is the pseudo-GT-driven enhancement guidance loss.

It is split into:

1. illumination-side guidance
   - `illumination_enhanced * reflectance.detach()`

2. smaller reflectance-side guidance
   - `illumination_enhanced.detach() * reflectance`

The first term is primary. The second term is weaker and only provides a modest
reflectance-side correction.

## 8. Current Reflectance Loss Design

Reflectance is stabilized and sharpened with several complementary losses:

- consistency loss
- edge alignment
- edge uplift
- local contrast uplift
- high-frequency uplift
- highlight suppression
- offset-detail magnitude regularization
- decoder magnitude regularization
- optional B0 spatial smoothness

Together they try to keep `R`:

- structurally sharp
- not over-smoothed
- not overly green or highlight-biased
- not replaced by residual

## 9. Residual Control Strategy

Residual is constrained through:

- delayed activation
- ramp-up mixing
- hard-mask gating
- absolute residual magnitude regularization
- residual chroma guidance

This is designed to prevent residual from absorbing broad low-frequency content
that should belong to `R` or `L`.

## 10. Checks Completed for External Backend

The following items were checked and aligned:

1. CLI arguments for external pseudo-GT backend were added and backfilled.
2. Cache completeness now checks expected `{uid}.png` files.
3. Warmup no longer triggers pseudo-GT generation.
4. StableSR outputs are normalized to the same cached tensor shape as external
   outputs.
5. External conda subprocess now uses stricter shell failure handling.
6. RetinexFormer wrapper adapts the YAML-based test loader instead of assuming
   direct `--input_dir` support.
7. A fallback from `RetinexFormer_LOL_v2_real_chocolate.yml` to
   `RetinexFormer_LOL_v2_real.yml` is provided if the chocolate config is absent.

## 11. Remaining Operational Assumptions

The external backend still assumes:

- Linux training environment has `bash`
- requested conda environment exists
- requested RetinexFormer checkpoint exists
- wrapper output names exactly match camera uid PNG names

If these assumptions hold, the external pseudo-GT path is ready to use.
