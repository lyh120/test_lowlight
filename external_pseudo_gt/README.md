# External Pseudo GT Generators

Put optional offline pseudo-GT enhancement models under this directory.

The training code does not call model code here directly. Instead, it calls a wrapper
script through:

```bash
--pseudo_gt_backend external
--pseudo_gt_name your_generator_name
--pseudo_gt_script scripts/generate_external_pseudo_gt_example.sh
--pseudo_gt_conda_env your_conda_env
```

## Required wrapper interface

The wrapper script receives:

```bash
bash scripts/your_wrapper.sh \
  --input_dir <exported_input_dir> \
  --output_dir <pseudo_gt_cache_dir> \
  --scene_name <scene_name> \
  --enhance_ratio <enhance_ratio> \
  --gpu <gpu_id>
```

The wrapper must:

1. Read input images from `--input_dir`.
2. Write enhanced RGB images into `--output_dir`.
3. Preserve file names, for example `0.png` should become `0.png`.

If all expected output files already exist, `train.py` skips running the wrapper.

## Suggested layout

```text
external_pseudo_gt/
  your_model/
    infer.py
    configs/
    checkpoints/
scripts/
  generate_your_model_pseudo_gt.sh
```

Use `scripts/generate_external_pseudo_gt_example.sh` as a starting point.

## RetinexFormer backend

If RetinexFormer is placed at `submodules/Retinexformer`, use:

```bash
--pseudo_gt_backend external
--pseudo_gt_name retinexformer_lol_v2_real
--pseudo_gt_script scripts/generate_retinexformer_pseudo_gt.sh
--pseudo_gt_conda_env retinexformer
```

The wrapper defaults to:

```bash
RETINEXFORMER_OPT=Options/RetinexFormer_LOL_v2_real_chocolate.yml
RETINEXFORMER_WEIGHTS=pretrained_weights/LOL_v2_real.pth
RETINEXFORMER_DATASET=LOL_v2_real
```

You can override them before launching `train.py` if a different config or
checkpoint is needed:

```bash
export RETINEXFORMER_OPT=Options/RetinexFormer_LOL_v2_real.yml
export RETINEXFORMER_WEIGHTS=pretrained_weights/LOL_v2_real.pth
```
