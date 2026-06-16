
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18, resnet34, resnet50

NUM_CLASSES = 9
_BUILDERS = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}


def build_model(name):
    if name not in _BUILDERS:
        raise ValueError(f"arch must be one of {list(_BUILDERS)}, got {name!r}")
    model = _BUILDERS[name](weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def _project_linf(x_adv, x_nat, eps):
    return torch.clamp(torch.max(torch.min(x_adv, x_nat + eps), x_nat - eps), 0.0, 1.0)


def trades_attack(model, x, eps, alpha, steps):
    """Find x_adv that maximizes KL(softmax(f(x)) || softmax(f(x_adv)))."""
    was = model.training
    model.eval()
    x_nat = x.detach()
    with torch.no_grad():
        p_clean = F.softmax(model(x_nat), dim=1)
    # small random start
    x_adv = (x_nat + 0.001 * torch.randn_like(x_nat)).clamp(0.0, 1.0).detach()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        log_p_adv = F.log_softmax(model(x_adv), dim=1)
        kl = F.kl_div(log_p_adv, p_clean, reduction="batchmean")
        grad = torch.autograd.grad(kl, x_adv)[0]
        x_adv = _project_linf(x_adv.detach() + alpha * grad.sign(), x_nat, eps)
    if was:
        model.train()
    return x_adv.detach()


def pgd_linf(model, x, y, eps, alpha, steps, random_start=True, restarts=1):
    """Standard PGD on cross-entropy -- used only for EVALUATION."""
    was = model.training
    model.eval()
    x_nat = x.detach()
    best_adv = x_nat.clone()
    best_loss = torch.full((x_nat.size(0),), -float("inf"), device=x_nat.device)
    for _ in range(max(1, restarts)):
        if random_start:
            x_adv = torch.clamp(x_nat + torch.empty_like(x_nat).uniform_(-eps, eps), 0.0, 1.0).detach()
        else:
            x_adv = x_nat.clone().detach()
        for _ in range(steps):
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(model(x_adv), y)
            grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = _project_linf(x_adv.detach() + alpha * grad.sign(), x_nat, eps)
        with torch.no_grad():
            per = F.cross_entropy(model(x_adv), y, reduction="none")
            improved = per > best_loss
            best_loss = torch.where(improved, per, best_loss)
            best_adv = torch.where(improved.view(-1, 1, 1, 1), x_adv, best_adv)
    if was:
        model.train()
    return best_adv.detach()


def load_npz(path):
    data = np.load(path)
    images = torch.from_numpy(data["images"]).float() / 255.0
    labels = torch.from_numpy(data["labels"]).long()
    return images, labels


def stratified_split(labels, val_per_class, seed=0):
    g = torch.Generator().manual_seed(seed)
    val, train = [], []
    for c in labels.unique().tolist():
        idx = (labels == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        val.append(idx[:val_per_class])
        train.append(idx[val_per_class:])
    val = torch.cat(val)[torch.randperm(sum(v.numel() for v in val), generator=g)]
    train = torch.cat(train)
    train = train[torch.randperm(train.numel(), generator=g)]
    return train, val


def augment_batch(x, pad=4):
    b, c, h, w = x.shape
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    out = torch.empty_like(x)
    offs_h = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    offs_w = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    for j in range(b):
        oh, ow = int(offs_h[j]), int(offs_w[j])
        out[j] = xp[j, :, oh:oh + h, ow:ow + w]
    return out


def eval_clean_robust(model, loader, device, eps, alpha, val_steps, restarts):
    model.eval()
    n = clean = rob = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            clean += (model(x).argmax(1) == y).sum().item()
        x_adv = pgd_linf(model, x, y, eps, alpha, val_steps, random_start=True, restarts=restarts)
        with torch.no_grad():
            rob += (model(x_adv).argmax(1) == y).sum().item()
        n += y.numel()
    return clean / n, rob / n


def full_eval(model, loader, device, eps, alpha, tag=""):
    model.eval()
    n = clean = pg = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        n += y.numel()
        with torch.no_grad():
            clean += (model(x).argmax(1) == y).sum().item()
        xp = pgd_linf(model, x, y, eps, alpha, 20, random_start=True, restarts=2)
        with torch.no_grad():
            pg += (model(xp).argmax(1) == y).sum().item()
    clean, pg = clean / n, pg / n
    pre = f"[{tag}] " if tag else ""
    print(f"{pre}clean {clean:.4f}  PGD20-Linf {pg:.4f}  score {0.5 * clean + 0.5 * pg:.4f}")
    return clean, pg


@torch.no_grad()
def update_bn(model, loader, device):
    was = model.training
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
    for x, _ in loader:
        model(x.to(device))
    if not was:
        model.eval()


def parse_args():
    p = argparse.ArgumentParser(description="TRADES adversarial training")
    p.add_argument("--data", default="Train_Data.npz")
    p.add_argument("--arch", default="resnet18", choices=list(_BUILDERS))
    p.add_argument("--out", default="model.pt")
    p.add_argument("--model", default="model.pt", help="checkpoint for --eval-only")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume", default=None)
    # optimisation
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=int, default=5,
                   help="linear LR warmup epochs (TRADES is unstable at high LR early)")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    # TRADES / threat model
    p.add_argument("--beta", type=float, default=6.0, help="robustness weight (CE + beta*KL)")
    p.add_argument("--eps", type=float, default=8 / 255)
    p.add_argument("--alpha", type=float, default=2 / 255)
    p.add_argument("--steps", type=int, default=10)
    # loss
    p.add_argument("--class-weights", action="store_true")
    # validation / selection
    p.add_argument("--val-per-class", type=int, default=300)
    p.add_argument("--val-steps", type=int, default=20)
    p.add_argument("--val-restarts", type=int, default=2)
    # SWA
    p.add_argument("--swa-start", type=int, default=75, help="epoch to start weight averaging; 0 disables")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    images, labels = load_npz(args.data)
    train_idx, val_idx = stratified_split(labels, args.val_per_class, seed=args.seed)
    pin = device == "cuda"
    val_loader = DataLoader(TensorDataset(images[val_idx], labels[val_idx]),
                            batch_size=256, shuffle=False, num_workers=args.workers, pin_memory=pin)

    model = build_model(args.arch).to(device)

    if args.eval_only:
        model.load_state_dict(torch.load(args.model, map_location=device))
        full_eval(model, val_loader, device, args.eps, args.alpha, tag="eval")
        return

    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"warm-started from {args.resume}")

    weight = None
    if args.class_weights:
        counts = torch.bincount(labels[train_idx], minlength=NUM_CLASSES).float()
        weight = (counts.sum() / (NUM_CLASSES * counts)).to(device)
        print("class weights:", [f"{w:.3f}" for w in weight.tolist()])

    print(f"device={device} arch={args.arch} TRADES beta={args.beta} eps={args.eps:.4f} "
          f"steps={args.steps} val(steps={args.val_steps},restarts={args.val_restarts},"
          f"per_class={args.val_per_class}) swa_start={args.swa_start} lr={args.lr} "
          f"epochs={args.epochs} train={train_idx.numel()} val={val_idx.numel()}")

    train_loader = DataLoader(TensorDataset(images[train_idx], labels[train_idx]),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin, drop_last=True)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr,
                          momentum=args.momentum, weight_decay=args.weight_decay)
    ce = nn.CrossEntropyLoss(weight=weight)

    import math

    def lr_at(epoch):
        # linear warmup for the first warmup_epochs, then cosine decay to 0
        if args.warmup_epochs > 0 and epoch < args.warmup_epochs:
            return args.lr * float(epoch + 1) / args.warmup_epochs
        prog = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * args.lr * (1.0 + math.cos(math.pi * prog))

    swa_model = None
    swa_n = 0
    best_robust = -1.0
    best_path = args.out
    swa_path = args.out.replace(".pt", "_swa.pt")

    for epoch in range(args.epochs):
        cur_lr = lr_at(epoch)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        model.train()
        t0 = time.time()
        running = correct = seen = skipped = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x = augment_batch(x)

            # 1) find x_adv by maximizing KL(clean || adv)
            x_adv = trades_attack(model, x, args.eps, args.alpha, args.steps)

            # 2) TRADES loss = CE(clean, y) + beta * KL(clean || adv)
            model.train()
            logits_clean = model(x)
            logits_adv = model(x_adv)
            loss_natural = ce(logits_clean, y)
            loss_robust = F.kl_div(
                F.log_softmax(logits_adv, dim=1),
                F.softmax(logits_clean, dim=1),
                reduction="batchmean",
            )
            loss = loss_natural + args.beta * loss_robust

            # safety: skip a batch whose loss is non-finite so it cannot poison
            # the weights (early high-LR adversarial training can spike).
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            if not torch.isfinite(gnorm):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            running += loss.item() * y.numel()
            correct += (logits_clean.argmax(1) == y).sum().item()
            seen += y.numel()

        if args.swa_start and (epoch + 1) >= args.swa_start:
            if swa_model is None:
                swa_model = copy.deepcopy(model)
                swa_n = 1
            else:
                sd, ssd = model.state_dict(), swa_model.state_dict()
                for k in ssd:
                    if ssd[k].dtype.is_floating_point:
                        ssd[k].mul_(swa_n / (swa_n + 1)).add_(sd[k] / (swa_n + 1))
                    else:
                        ssd[k].copy_(sd[k])
                swa_n += 1

        clean_acc, robust_acc = eval_clean_robust(
            model, val_loader, device, args.eps, args.alpha, args.val_steps, args.val_restarts)
        sk = f" skipped {skipped}" if skipped else ""
        print(f"epoch {epoch + 1:3d}/{args.epochs}  loss {running / max(1, seen):.3f}{sk}  "
              f"clean-train-acc {correct / max(1, seen):.3f}  | val clean {clean_acc:.3f}  "
              f"val robust {robust_acc:.3f}  lr {cur_lr:.5f}  "
              f"({time.time() - t0:.0f}s)")

        if robust_acc > best_robust and clean_acc > 0.55:
            best_robust = robust_acc
            torch.save(model.state_dict(), best_path)
            print(f"  -> saved best (robust {robust_acc:.3f}, clean {clean_acc:.3f}) to {best_path}")

    if swa_model is not None:
        update_bn(swa_model, train_loader, device)
        torch.save(swa_model.state_dict(), swa_path)
        print(f"saved SWA model (avg of last {swa_n} epochs) to {swa_path}")
        if best_robust < 0:
            print(f"no best checkpoint saved; SUBMIT the SWA model: {swa_path}")
        else:
            print("comparing on the validation split:")
            bm = build_model(args.arch).to(device)
            bm.load_state_dict(torch.load(best_path, map_location=device))
            _, best_pg = full_eval(bm, val_loader, device, args.eps, args.alpha, tag="best-ckpt")
            _, swa_pg = full_eval(swa_model, val_loader, device, args.eps, args.alpha, tag="swa")
            winner = swa_path if swa_pg >= best_pg else best_path
            print(f"==> SUBMIT THIS ONE: {winner}  (higher PGD20-Linf on validation)")
    else:
        print(f"done. best val robust acc = {best_robust:.3f}. model at {best_path}")

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 32, 32, device=device))
    print("Output shape:", tuple(out.shape))


if __name__ == "__main__":
    main()
