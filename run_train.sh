#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUN_NAME="${RUN_NAME:-eur}"
AGE="${AGE:-25}"
DATA_ROOT="${DATA_ROOT:-/path/to/datasets_${AGE}/${RUN_NAME}/normalized_dataset}"
RUN_ROOT_BASE="${RUN_ROOT_BASE:-${SCRIPT_DIR}/runs/age_${AGE}_${RUN_NAME}_no_eeg_pgsformer}"

DMODEL=64
LAYERS=1
HEADS=4
DROPOUT=0.25
LR=1e-4
WD=1e-5
BATCH=512
EPOCHS=200
VAL_FREQ=1
PATIENCE=50

# Run the final selected configuration across all five folds.
for fold in 0 1 2 3 4; do
  RUN_ROOT="${RUN_ROOT_BASE}/d${DMODEL}_l${LAYERS}"
  echo "=== Fold ${fold} | d_model=${DMODEL} | n_layers=${LAYERS} | aux+resid ==="
  python "${SCRIPT_DIR}/train_pgsformer_no_eeg.py" \
    --data_dir "${DATA_ROOT}" \
    --cv_fold "${fold}" \
    --use_pgs \
    --d_model "${DMODEL}" \
    --n_layers "${LAYERS}" \
    --n_heads "${HEADS}" \
    --dropout "${DROPOUT}" \
    --lr "${LR}" \
    --weight_decay "${WD}" \
    --batch_size "${BATCH}" \
    --n_epochs "${EPOCHS}" \
    --val_freq "${VAL_FREQ}" \
    --run_dir "${RUN_ROOT}" \
    --run "${RUN_NAME}" \
    --patience "${PATIENCE}" \
    --use_aux_loss \
    --use_resid_loss
done
