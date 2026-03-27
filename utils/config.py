import os
import os.path as osp
from types import SimpleNamespace


def finalize_config(args, save=True):
    if "device" in args and args["device"] != "cpu":
        import torch

        args["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    # Expand run_dir to include the run name and resolve the fold-specific data path.
    base_run_dir = args.get("run_dir")
    run_name = args.get("run")
    full_run_dir = osp.join(base_run_dir, run_name) if base_run_dir and run_name else None
    if full_run_dir:
        os.makedirs(full_run_dir, exist_ok=True)

    cv_fold = args.get("cv_fold", 0)
    args["data_dir"] = osp.join(args["data_dir"], f"fold_{cv_fold}")

    weights_dir = osp.join(full_run_dir, f"fold_{cv_fold}/weights") if full_run_dir else None
    if save and weights_dir:
        os.makedirs(weights_dir, exist_ok=True)

    args["run_dir"] = full_run_dir
    args["weights_dir"] = weights_dir

    return SimpleNamespace(**args)
