# CS570 Final Project

Project scaffold for learning-based speckle correction on paired X-ray ghost imaging data.

## Folder layout

- `model/`: neural-network baselines
- `data/`: dataset pairing, split generation, and `Dataset` code
- `train/`: training entrypoints
- `evaluation/`: test-set evaluation, image export, and result summaries
- `scripts/`: orchestration helpers
- `artifacts/`: generated split files, checkpoints, and evaluation outputs

## Quick start

1. Activate a Python environment and install dependencies.
2. Generate a split file.
3. Train a model on original-size images.
4. Evaluate on the test set or export corrected images.

```bash
conda activate cs
python3 -m pip install -r requirements.txt

python3 -m data.split_dataset
python3 train/supervised.py --model baseline_identity
python3 evaluation/test_model.py --model baseline_identity

python3 train/supervised.py --model baseline_gaussian
python3 evaluation/test_model.py --model baseline_gaussian

python3 train/supervised.py --model baseline_cnn --epochs 5 --patch-size 256 --num-workers 4
python3 evaluation/test_model.py --model baseline_cnn

python3 train/supervised.py --model baseline_resnet --epochs 5 --patch-size 256 --num-workers 4
python3 evaluation/test_model.py --model baseline_resnet

python3 train/supervised.py --model baseline_unet --epochs 5 --patch-size 256 --num-workers 4
python3 evaluation/test_model.py --model baseline_unet

python3 train/supervised.py --model ours --epochs 5 --patch-size 256 --num-workers 4
python3 evaluation/test_model.py --model ours
python3 evaluation/export_outputs.py --model ours --output-dir output

# self-supervised pretraining for encoder, then supervised finetuning
python3 train/pretrain_ours_masked.py --crop-size 256 --num-workers 4
python3 train/finetune_ours_from_ssl.py --patch-size 256 --num-workers 4
python3 evaluation/test_model.py --model ours --checkpoint artifacts/checkpoints/ours_ssl_finetune.pt --output artifacts/results/ours_ssl_test.json

# one-click runner
# pretraining still needs to be run separately before ours_ssl
python3 scripts/run_all_models.py
```

Run all current models in sequence:

```bash
python3 scripts/run_all_models.py \
  --python python3 \
  --default-epochs 50 \
  --model-epochs baseline_cnn=30 baseline_resnet=50 baseline_unet=50 ours=60
```

Assumption used in this scaffold: `raw_data/diffr` is the degraded input branch and `raw_data/direc` is the reference target branch.

Current pipeline behavior:

- Training and evaluation now preserve original image sizes.
- Learnable models use patch training by default for speed: random training crops and center-cropped validation patches.
- Evaluation and export still run on full-size images.
- Data loading supports multiple workers; increase or decrease `--num-workers` based on your MacBook's memory and CPU cores.
- If your environment reports a `torch_shm_manager` permission/shared-memory error, rerun with `--num-workers 0`.
- The dataloader pads samples only inside a batch, and losses/metrics ignore padded pixels.
- Exported images are cropped back to each sample's original dimensions before saving.
- Train-time augmentation is enabled by default for learnable models, but only uses size-preserving paired transforms: horizontal flip, vertical flip, and 180-degree rotation.
- Evaluation compares two explicit pairs on the same test set: `diffraction vs direct` and `generated vs direct`.
- Evaluation JSON reports `mse`, `pcc`, `psnr`, `ssim`, plus the improvement of generated outputs over diffraction inputs.

Tested locally with:

- Python `3.10.20`
- PyTorch `2.6.0`
- NumPy `2.2.6`
- Pillow `12.1.1`
