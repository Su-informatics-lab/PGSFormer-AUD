import argparse
import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, auc as sk_auc
from torch.utils.data import DataLoader

from data import COGA
from model.pgsformer import PGSFormer
from utils.config import finalize_config
from utils.misc import seed_everything


class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


def train_epoch(model, loader, optimizer, scheduler, device, pgs_indices, use_aux=False, use_resid=False):
    model.train()
    total_loss = 0.0
    y_true, y_scores = [], []
    focal_criterion = FocalLoss(alpha=0.75, gamma=2)
    bce_criterion = nn.BCEWithLogitsLoss()

    for batch in loader:
        pgs, other, y = [x.numpy() for x in batch[:3]]
        pgs = torch.tensor(pgs[:, pgs_indices], dtype=torch.float32).to(device)
        other = torch.tensor(other, dtype=torch.float32).to(device)
        y = torch.tensor(y, dtype=torch.float32).to(device)

        optimizer.zero_grad()
        logits, resid_logits, aux_logits = model(pgs, other)

        # Main objective: focal loss on the final classifier output.
        loss = focal_criterion(logits, y)
        if use_aux:
            loss = loss + bce_criterion(aux_logits, y)
        if use_resid:
            loss = loss + 0.5 * bce_criterion(resid_logits, y)

        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * len(y)
        y_true.extend(y.cpu().numpy())
        y_scores.extend(torch.sigmoid(logits).detach().cpu().numpy())

    y_pred = (np.array(y_scores) > 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_scores)
    return total_loss / len(loader.dataset), acc, auc


def evaluate(model, loader, device, pgs_indices):
    model.eval()
    total_loss = 0.0
    y_true, y_scores = [], []
    focal_criterion = FocalLoss(alpha=0.75, gamma=2)

    with torch.no_grad():
        for batch in loader:
            pgs, other, y = [x.numpy() for x in batch[:3]]
            pgs = torch.tensor(pgs[:, pgs_indices], dtype=torch.float32).to(device)
            other = torch.tensor(other, dtype=torch.float32).to(device)
            y = torch.tensor(y, dtype=torch.float32).to(device)

            logits, _, _ = model(pgs, other)
            loss = focal_criterion(logits, y)

            total_loss += loss.item() * len(y)
            y_true.extend(y.cpu().numpy())
            y_scores.extend(torch.sigmoid(logits).cpu().numpy())

    y_pred = (np.array(y_scores) > 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_scores)
    return total_loss / len(loader.dataset), acc, auc


def extract_and_save_deep_pgs(model, loader, device, pgs_indices, save_dir):
    model.eval()
    pgs_scores, labels, ids = [], [], []

    with torch.no_grad():
        for batch in loader:
            pgs, other, y, _, iid = batch[:5]
            pgs = torch.tensor(pgs[:, pgs_indices], dtype=torch.float32).to(device)
            other = torch.tensor(other, dtype=torch.float32).to(device)
            y = torch.tensor(y, dtype=torch.float32).to(device)

            _, _, aux_logits = model(pgs, other)
            pgs_scores.extend(aux_logits.detach().cpu().numpy().flatten().tolist())
            labels.extend(y.detach().cpu().numpy())
            ids.extend(iid.numpy())

    os.makedirs(save_dir, exist_ok=True)
    np.save(osp.join(save_dir, "pgs_score.npy"), np.array(pgs_scores))
    np.save(osp.join(save_dir, "y.npy"), np.array(labels))
    pd.DataFrame({"IID": ids, "PGS_score": pgs_scores, "label": labels}).to_csv(
        osp.join(save_dir, "pgs_score_with_ids.csv"), index=False
    )


def save_logits_and_labels(model, loader, device, pgs_indices, save_dir):
    model.eval()
    y_scores, y_logits, y_true, ids_list = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            pgs, other, y, _, iid = batch[:5]
            pgs = torch.tensor(pgs[:, pgs_indices], dtype=torch.float32).to(device)
            other = torch.tensor(other, dtype=torch.float32).to(device)
            y = torch.tensor(y, dtype=torch.float32).to(device)

            logits, _, _ = model(pgs, other)
            probs = torch.sigmoid(logits)

            y_scores.extend(probs.cpu().numpy())
            y_logits.extend(logits.cpu().numpy())
            y_true.extend(y.cpu().numpy())
            ids_list.extend(iid.numpy())

    os.makedirs(save_dir, exist_ok=True)
    np.save(osp.join(save_dir, "y_pred_probs.npy"), np.array(y_scores))
    np.save(osp.join(save_dir, "y_pred_logits.npy"), np.array(y_logits))
    np.save(osp.join(save_dir, "ys.npy"), np.array(y_true))
    np.save(osp.join(save_dir, "ids.npy"), np.array(ids_list))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--run", type=str, default="eur")
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=1)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_pgs", action="store_true")
    parser.add_argument("--cv_fold", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--val_freq", type=int, default=1)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--use_aux_loss", action="store_true")
    parser.add_argument("--use_resid_loss", action="store_true")
    return parser.parse_args()


def main():
    args = finalize_config(vars(parse_args()))

    os.makedirs(args.run_dir, exist_ok=True)
    with open(osp.join(args.run_dir, f"config_fold{args.cv_fold}.yaml"), "w") as f:
        yaml.dump(vars(args), f, default_flow_style=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(137)

    # Train/val come from the learning split, while test comes from validation_set.csv.
    train_set = COGA(osp.join(args.data_dir, "learning_set.csv"), subset="train", use_pgs=args.use_pgs)
    val_set = COGA(osp.join(args.data_dir, "learning_set.csv"), subset="val", use_pgs=args.use_pgs)
    test_set = COGA(osp.join(args.data_dir, "validation_set.csv"), subset="test", use_pgs=args.use_pgs)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    test_loader = DataLoader(test_set, batch_size=args.batch_size)

    pgs_names = train_set.get_pgs_names()
    sample = tuple(x.unsqueeze(0) for x in train_set[0])
    pgs, other, _ = sample[:3]
    pgs_indices = list(range(len(pgs_names)))
    pgs_dim = pgs[:, pgs_indices].shape[1]
    other_dim = other.shape[1]

    model = PGSFormer(
        pgs_dim=pgs_dim,
        other_dim=other_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        use_aux=args.use_aux_loss,
        use_resid=args.use_resid_loss,
    ).to(device)

    # Keep the covariate branch fixed and train the PGS pathway.
    for param in model.other_proj.parameters():
        param.requires_grad = False

    if args.use_resid_loss:
        # The residual scale parameter uses a separate learning rate.
        optimizer = optim.AdamW(
            [
                {"params": [param for name, param in model.named_parameters() if name != "_raw_pgs_unconstrained"]},
                {"params": [model._raw_pgs_unconstrained], "lr": 1e-2},
            ],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[args.lr, 1e-2],
            total_steps=len(train_loader) * args.n_epochs,
            pct_start=0.1,
            div_factor=25,
            final_div_factor=1e4,
            anneal_strategy="cos",
        )
    else:
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=len(train_loader) * args.n_epochs,
            pct_start=0.1,
            div_factor=25,
            final_div_factor=1e4,
            anneal_strategy="cos",
        )

    results = []
    best_val_auc = 0.0
    counter = 0

    for epoch in range(1, args.n_epochs + 1):
        train_loss, train_acc, train_auc = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            pgs_indices,
            use_aux=args.use_aux_loss,
            use_resid=args.use_resid_loss,
        )
        val_loss, val_acc, val_auc = evaluate(model, val_loader, device, pgs_indices)
        test_loss, test_acc, test_auc = evaluate(model, test_loader, device, pgs_indices)

        print(
            f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
            f"Val AUC: {val_auc:.4f} | Test AUC: {test_auc:.4f}"
        )

        results.append(
            {
                "fold": args.cv_fold,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "test_loss": test_loss,
                "train_auc": train_auc,
                "val_auc": val_auc,
                "test_auc": test_auc,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "test_acc": test_acc,
            }
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            os.makedirs(args.weights_dir, exist_ok=True)
            torch.save(model.state_dict(), osp.join(args.weights_dir, "best_model.pth"))
            counter = 0
        else:
            counter += 1
            if counter >= args.patience:
                print("Early stopping triggered.")
                break

    model.load_state_dict(torch.load(osp.join(args.weights_dir, "best_model.pth"), map_location=device))

    if args.use_aux_loss:
        extract_and_save_deep_pgs(model, train_loader, device, pgs_indices, osp.join(args.run_dir, f"fold_{args.cv_fold}", "pgs_train"))
        extract_and_save_deep_pgs(model, test_loader, device, pgs_indices, osp.join(args.run_dir, f"fold_{args.cv_fold}", "pgs_test"))

    test_loss, test_acc, test_auc = evaluate(model, test_loader, device, pgs_indices)
    val_loss, val_acc, val_auc = evaluate(model, val_loader, device, pgs_indices)

    with open(osp.join(args.run_dir, f"final_test_metrics_fold{args.cv_fold}.txt"), "w") as f:
        f.write(f"Best Model Test Accuracy: {test_acc:.4f}\n")
        f.write(f"Best Model Test AUC: {test_auc:.4f}\n")
        f.write(f"Best Model Val Accuracy: {val_acc:.4f}\n")
        f.write(f"Best Model Val AUC: {val_auc:.4f}\n")

    results_df = pd.DataFrame(results)
    output_csv = osp.join(args.run_dir, f"epoch_log_{args.cv_fold}_folds.csv")
    if not osp.exists(output_csv):
        results_df.to_csv(output_csv, index=False)
    else:
        results_df.to_csv(output_csv, mode="a", index=False, header=False)

    model.eval()
    y_true, y_scores = [], []
    with torch.no_grad():
        for batch in test_loader:
            pgs, other, y = [x.numpy() for x in batch[:3]]
            pgs = torch.tensor(pgs[:, pgs_indices], dtype=torch.float32).to(device)
            other = torch.tensor(other, dtype=torch.float32).to(device)
            y = torch.tensor(y, dtype=torch.float32).to(device)

            logits, _, _ = model(pgs, other)
            y_scores.extend(torch.sigmoid(logits).cpu().numpy())
            y_true.extend(y.cpu().numpy())

    y_scores = np.array(y_scores)
    y_true = np.array(y_true)
    y_pred = (y_scores > 0.5).astype(int)

    y_true_val, y_scores_val = [], []
    with torch.no_grad():
        for batch in val_loader:
            pgs, other, y = [x.numpy() for x in batch[:3]]
            pgs = torch.tensor(pgs[:, pgs_indices], dtype=torch.float32).to(device)
            other = torch.tensor(other, dtype=torch.float32).to(device)
            y = torch.tensor(y, dtype=torch.float32).to(device)

            logits, _, _ = model(pgs, other)
            y_scores_val.extend(torch.sigmoid(logits).cpu().numpy())
            y_true_val.extend(y.cpu().numpy())

    y_scores_val = np.array(y_scores_val)
    y_true_val = np.array(y_true_val)
    y_pred_val = (y_scores_val > 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_scores)),
        "val_accuracy": float(accuracy_score(y_true_val, y_pred_val)),
        "val_auc": float(roc_auc_score(y_true_val, y_scores_val)),
    }

    results_dir = osp.join(args.run_dir, f"fold_{args.cv_fold}", "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(osp.join(results_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    np.save(osp.join(results_dir, "y_pred_probs.npy"), y_scores)
    np.save(osp.join(results_dir, "ys.npy"), y_true)

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = sk_auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Test ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(osp.join(results_dir, "roc_curve.png"))
    plt.close()

    save_logits_and_labels(model, train_loader, device, pgs_indices, osp.join(args.run_dir, f"fold_{args.cv_fold}", "posthoc_train"))
    save_logits_and_labels(model, val_loader, device, pgs_indices, osp.join(args.run_dir, f"fold_{args.cv_fold}", "posthoc_val"))
    save_logits_and_labels(model, test_loader, device, pgs_indices, osp.join(args.run_dir, f"fold_{args.cv_fold}", "posthoc_test"))


if __name__ == "__main__":
    main()
