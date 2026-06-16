# Adversarial Robustness — Reproducing the Best Submission

Final leaderboard result: **clean 0.696, PGD-20 (L∞, ε=8/255) 0.473, local validation score 0.584 — public leaderboard score 0.592.**

The leaderboard score (0.592) is consistent with, and slightly higher than, the
local validation estimate (0.584), suggesting the model's robustness generalizes
beyond the held-out validation split rather than being overfit to it.

The submitted model is a stock **ResNet-50** trained in two stages: a from-scratch
PGD adversarial training run, then a warm-started fine-tune with multi-norm
(L∞ + L2) adversarial training and class-weighted loss. Both stages use
`adv_train_v2.py`. This file gives the exact commands to reproduce it.

## Repository contents

```
adv_train.py          base PGD adversarial training (Madry et al., 2018)
adv_train_v2.py        + warm-start, multi-norm (L-inf/L2), class weights  <- BEST MODEL
adv_train_v3.py        + attack diversity, SWA, stronger validation (ablation)
adv_train_trades.py    TRADES loss attempt (did not converge — see report)
Task_Template.py       provided template, unchanged
Submission_Script.py   provided submission script, unchanged
```

`adv_train_v2.py` is the only script needed to reproduce the best model.
`adv_train.py` is needed first, to produce the checkpoint that `adv_train_v2.py`
warm-starts from. The other two scripts are included for completeness (the
report's ablations) but are not part of the reproduction path.

## Requirements

```bash
pip install torch torchvision numpy
```
Tested with PyTorch 2.3.1, CUDA 12.1, on a single GPU (P100/T4-class).

## Step 1 — Stage 1: train ResNet-50 from scratch (PGD-AT)

```bash
python adv_train.py \
  --data   Train_Data.npz \
  --arch   resnet50 \
  --epochs 100 \
  --steps  10 \
  --batch-size 128 \
  --out    model_rn50.pt
```
Saves the checkpoint with the best PGD-validated robust accuracy to
`model_rn50.pt`. Takes ~5-6 hours on a single GPU (193s/epoch on a P100-class GPU).

Sanity-check it:
```bash
python adv_train.py --eval-only --data Train_Data.npz --arch resnet50 --model model_rn50.pt
```
Expected: clean ≈ 0.666, PGD-20 ≈ 0.459.

## Step 2 — Stage 2: warm-start fine-tune with multi-norm training (the best model)

```bash
python adv_train_v2.py \
  --data          Train_Data.npz \
  --arch          resnet50 \
  --resume        model_rn50.pt \
  --epochs        60 \
  --lr            0.01 \
  --eps           0.03137 \
  --steps         10 \
  --multi-norm \
  --class-weights \
  --val-steps     20 \
  --batch-size    128 \
  --out           model_rn50_v2.pt
```
Warm-starts from the Stage 1 checkpoint and fine-tunes for 60 more epochs at a
low peak learning rate, training each batch against the per-sample worst of an
L∞ PGD and an L2 PGD attack (Tramèr & Boneh, 2019), with inverse-frequency class
weights for the dataset imbalance. Takes ~4-5 hours.

## Step 3 — Evaluate

```bash
python adv_train_v2.py \
  --eval-only \
  --data  Train_Data.npz \
  --arch  resnet50 \
  --model model_rn50_v2.pt
```
Expected output (local validation estimate):
```
clean accuracy       : 0.6956
PGD-20  Linf         : 0.4728
PGD-20  L2           : 0.4983
estimated score      : 0.5842
```
This script only ever reports the **local validation estimate** (0.5842); the
actual public leaderboard score for this model was **0.5916**, returned by the
evaluation server after submission (Step 4).

## Step 4 — Submit

In `Submission_Script.py`, set:
```python
MODEL_PATH = "model_rn50_v2.pt"
MODEL_NAME = "resnet50"
SUBMIT     = True
```
Then:
```bash
python Submission_Script.py
```

## Key design choices (why this configuration)

- **Stock architecture only.** The server rebuilds the model from the
  `model-name` string and calls `load_state_dict`, so only the final `fc` layer
  is replaced (to 9 classes); no normalization layers, no conv1/maxpool changes.
  Inputs are fed in raw [0, 1] (no input normalization possible).
- **L-infinity PGD-AT** (Madry et al., 2018) is the core defense: random-start
  signed-gradient steps, projected onto the ε-ball and [0, 1], ε = 8/255.
- **Warm-start over training from scratch for longer**: fine-tuning a converged
  checkpoint at low LR was more effective than extending a single run further
  (diminishing returns set in past ~80-100 epochs from scratch).
- **Multi-norm training** (per-batch worst of L∞ and L2 PGD): the server's attack
  is undisclosed ("standard attack methods"), so training against more than one
  ℓp norm is intended to generalize better than specializing in L∞ alone — and
  measurably improved both clean accuracy and L∞ robustness over the single-norm
  Stage 1 checkpoint.
- **Class-weighted loss**: inverse class-frequency weights correct for the
  dataset's mild imbalance (~4.4k–7.1k samples/class).
- **Best-checkpoint-by-robust-validation**: every epoch, robust accuracy is
  measured by PGD-20 on a held-out stratified split; the checkpoint is only saved
  when robust accuracy improves and clean accuracy exceeds 0.55. This mitigates
  *robust overfitting* (Rice et al., 2020), where robust test accuracy peaks
  mid-training and declines while training accuracy keeps rising.

## Notes on what we tried that did *not* improve on this result

- **Attack diversity + SWA** (`adv_train_v3.py`): randomizing the attack family
  (L∞/L2/R+FGSM) per batch and averaging weights raised clean accuracy
  (0.78–0.81) and L2 robustness (0.55–0.57) substantially, but reduced L∞
  robustness (0.22–0.37) — since the leaderboard scores L∞ robustness, this
  scored lower (0.574 / 0.518) than the model above. Included as an ablation.
- **TRADES** (`adv_train_trades.py`): training was unstable on raw [0, 1] inputs
  into ResNet-50 at the learning rates we tried (0.02–0.03); the run stalled
  (most batches skipped by a non-finite-loss safety guard). Not used in the
  final submission.
