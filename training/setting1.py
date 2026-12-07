# SPDX-License-Identifier: MIT
"""Train the full Setting-1 predictor on individual contact-aligned frames.

Run with python -m training.setting1. Each split is a separate training run.
The Grounder and DINOv2 fields are frozen; AdamW updates only ContAff-Bind.
The loss and validation protocol follow Supplement D.2 and E.2.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import ContAffBind
from .frames import FIELDS, Frames
from .losses import setting1_loss
from .metrics import setting1_metrics


def group_sample(groups, seed):
    by_group = defaultdict(list)
    for i, key in enumerate(groups):
        by_group[key].append(i)
    members = [by_group[k] for k in sorted(by_group)]
    gen = torch.Generator().manual_seed(seed)
    choices = torch.randint(len(members), (len(groups),), generator=gen)
    return [members[j][torch.randint(len(members[j]), (), generator=gen).item()] for j in choices]


def predict(model, row):
    return model(xyz=row["xyz"], **{k: row[k] for k in FIELDS})


@torch.no_grad()
def validate(model, loader, device, seed):
    model.eval()
    pred, targets = [], []
    key = "CONTAFF_DETERMINISTIC_FPS"
    prev = os.environ.get(key)
    try:
        os.environ[key] = "1"
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            for batch in loader:
                row = {k: x.to(device) for k, x in batch.items()}
                pred.append(predict(model, row)["scores"].float().cpu())
                targets.append(batch["target"])
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev
    return setting1_metrics(torch.cat(pred), torch.cat(targets))


def select_epoch(history):
    keys = ("aIoU", "AP", "AUC", "SIM")
    envelope = {k: max(row["validation"][k] for row in history) for k in keys}
    def geom(values):
        return math.exp(sum(math.log(max(v, 1e-8)) for v in values) / len(values))
    def rank(row):
        raw = [row["validation"][k] for k in keys]
        norm = [v / max(envelope[k], 1e-8) for k, v in zip(keys, raw)]
        return min(norm), geom(norm), geom(raw), -row["epoch"]
    return max(history, key=rank)["epoch"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--split", choices=("seen", "unseen"), required=True)
    p.add_argument("--output", type=Path, required=True, help="A new directory")
    p.add_argument("--epochs", type=int, default=40, help="Training epochs per split")
    p.add_argument("--lr", type=float, default=2e-4, help="Constant AdamW learning rate")
    p.add_argument("--batch-size", type=int, default=8, help="Frames per optimizer update")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-seed", type=int, default=20260608)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if min(args.batch_size, args.epochs) < 1 or args.lr <= 0 or args.clip <= 0 or args.workers < 0 or args.weight_decay < 0:
        p.error("invalid training budget or optimizer settings")
    return args


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train = Frames(args.train, augment=args.split == "unseen")
    val = Frames(args.val)
    if train.ids & val.ids:
        raise ValueError("train and validation share frame IDs")
    if args.split == "unseen" and set(train.groups) & set(val.groups):
        raise ValueError("unseen train and validation share object groups")
    opts = dict(batch_size=args.batch_size, num_workers=args.workers)
    validation = DataLoader(val, shuffle=False, **opts)
    model = ContAffBind().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {k: v for k, v in vars(args).items() if k not in ("train", "val", "output")}
    settings.update({k + "_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                     for k, path in (("train", args.train), ("val", args.val))})
    history = []
    with TemporaryDirectory(dir=args.output) as scratch:
        for epoch in range(1, args.epochs + 1):
            model.train()
            samples = group_sample(train.groups, args.seed + epoch)
            loader = DataLoader(train, sampler=samples, **opts)
            total = 0.0
            for batch in loader:
                row = {k: x.to(device) for k, x in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = setting1_loss(predict(model, row), row)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * row["xyz"].shape[0]
            scores = validate(model, validation, device, args.val_seed)
            row = {"epoch": epoch, "loss": total / len(samples), "validation": scores}
            history.append(row)
            print(json.dumps(row), flush=True)
            torch.save(model.state_dict(), Path(scratch) / f"{epoch}.pt")
        epoch = select_epoch(history)
        # Export the validation-selected model, not necessarily the last epoch.
        (args.output / "selection.json").write_text(json.dumps(
            {"recipe": settings, "selector": "validation_maximin", "selected_epoch": epoch, "history": history},
            indent=2) + "\n")
        os.replace(Path(scratch) / f"{epoch}.pt", args.output / "final.pt")


if __name__ == "__main__":
    main()
