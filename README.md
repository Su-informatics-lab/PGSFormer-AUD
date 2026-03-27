# COGA GitHub Export

This folder contains a minimal standalone subset of the COGA aPGS codebase for the final no-EEG `PGSFormer` configuration.

Included components:

- `run_train.sh`: 5-fold training launcher for the final configuration
- `train_pgsformer_no_eeg.py`: main training script
- `model/pgsformer.py`: model definition
- `data/coga.py`: dataset loader
- `utils/config.py`: run directory and fold path expansion
- `utils/misc.py`: reproducibility helper

Final experiment configuration:

- model: `PGSFormer`
- no EEG
- PGS enabled
- `d_model=64`
- `n_layers=1`
- `n_heads=4`
- `dropout=0.25`
- `lr=1e-4`
- `weight_decay=1e-5`
- `batch_size=512`
- `epochs=200`
- `patience=50`
- aux loss: enabled
- residual loss: enabled
- reconstruction decoder: disabled

Expected data layout:

- `DATA_ROOT/fold_0/learning_set.csv`
- `DATA_ROOT/fold_0/validation_set.csv`
- ...
- `DATA_ROOT/fold_4/learning_set.csv`
- `DATA_ROOT/fold_4/validation_set.csv`

Run:

```bash
bash run_train.sh
```
