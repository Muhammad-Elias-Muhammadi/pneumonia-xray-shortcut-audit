import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .images import INPUT_SIZE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TTA_VIEWS = ("center", "full", "zoom")


def seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # grid_sample backward has no deterministic cuda kernel, so same seed != bit identical.
    # close enough though. benchmark off at least pins the conv algos
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def center_crop(x, size=INPUT_SIZE):
    o = (x.shape[-1] - size) // 2
    return x[..., o:o+size, o:o+size]


def view(x, name, size=INPUT_SIZE):
    # fixed eval views of a 256px batch. "center" is the normal one, other 2 are only for TTA
    if name == "center":
        return center_crop(x, size)
    if name == "full":
        return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    if name == "zoom":
        c = round(size * 0.9)
        return F.interpolate(center_crop(x, c), size=(size, size), mode="bilinear", align_corners=False)
    raise ValueError(name)


def augment(x, gen, strength=1.0, rot_deg=10, min_area=0.7, ratio=(0.85, 1.18), brightness=0.1, contrast=0.15):
    """Random resized crop + small rotation + brightness/contrast, whole batch on GPU.

    no flips! heart is on the left and the L/R markers have a fixed orientation
    strength scales all ranges, 0 = plain centre crop
    """
    x = x.float()
    if strength <= 0:
        return center_crop(x)
    B, dev = x.shape[0], x.device

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(B, device=dev, generator=gen)

    area = u(1 - (1 - min_area) * min(strength, 1.0), 1.0)
    r = torch.exp(u(math.log(ratio[0]) * strength, math.log(ratio[1]) * strength))
    w = torch.sqrt(area * r).clamp(max=1.0)
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = u(-1, 1) * (1 - w)
    cy = u(-1, 1) * (1 - h)
    a = u(-1, 1) * math.radians(rot_deg * strength)
    theta = torch.stack([
        torch.stack([torch.cos(a) * w, -torch.sin(a) * h, cx], 1),
        torch.stack([torch.sin(a) * w, torch.cos(a) * h, cy], 1),
    ], 1)
    grid = F.affine_grid(theta, [B, 1, INPUT_SIZE, INPUT_SIZE], align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    x = x + (u(-brightness, brightness) * strength * 255).view(B, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (1 + u(-contrast, contrast) * strength).view(B, 1, 1, 1) + mean
    return x.clamp_(0, 255)


@torch.inference_mode()
def predict(model, X, idx, views=("center",), batch_size=256):
    # P(pneumonia) for rows idx of X (uint8, N x 1 x 256 x 256, already on DEVICE)
    model.eval()
    out = []
    for s in range(0, len(idx), batch_size):
        xb = X[idx[s:s + batch_size]].float()
        p = 0
        for v in views:
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                logits = model(view(xb, v).contiguous(memory_format=torch.channels_last))
            p = p + torch.softmax(logits.float(), 1)[:, 1]
        out.append((p / len(views)).cpu().numpy())
    return np.concatenate(out)


def class_weights(y):
    counts = np.bincount(y, minlength=2)
    return torch.tensor(len(y) / (2 * counts), dtype=torch.float32, device=DEVICE)


def param_groups(model, lr, backbone_lr, weight_decay):
    # head gets lr, backbone gets backbone_lr. no wd on biases / norm weights
    head = {id(p) for p in model.head_parameters()} if hasattr(model, "head_parameters") else set()
    groups = []
    for in_head in (False, True):
        for decay in (True, False):
            ps = [p for p in model.parameters()
                  if p.requires_grad and (id(p) in head) == in_head and (p.ndim > 1) == decay]
            if ps:
                group_lr = lr if in_head or backbone_lr is None else backbone_lr
                groups.append({"params": ps, "lr": group_lr, "weight_decay": weight_decay if decay else 0.0})
    return groups


def freeze_backbone(model, frozen):
    head = {id(p) for p in model.head_parameters()}
    for p in model.parameters():
        p.requires_grad = (not frozen) or id(p) in head


def train(model, X, y, train_idx, val_idx, *, epochs, lr, backbone_lr=None, weight_decay=0.05,
          label_smoothing=0.1, batch_size=128, aug_strength=1.0, use_class_weights=True,
          warmup_epochs=1.0, patience=6, seed=0, log=print):
    """AdamW, linear warmup then cosine (per step), bf16 autocast, grad clip 1.0

    keeps the weights from the best val-AUC epoch, early stop after `patience` epochs.
    returns list of per-epoch dicts
    NOTE val AUC saturates ~0.99+ for most nets so early stopping is fairly noisy here
    """
    model.to(DEVICE, memory_format=torch.channels_last)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    opt = torch.optim.AdamW(param_groups(model, lr, backbone_lr, weight_decay), lr=lr)
    steps = max(1, len(train_idx) // batch_size)
    total, warm = epochs * steps, round(warmup_epochs * steps)

    def lr_factor(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    weight = class_weights(y[train_idx]) if use_class_weights else None
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    y_gpu = torch.as_tensor(y, device=DEVICE)
    frozen_bn = [m for m in model.modules()
                 if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters())]

    history, best_auc, best_state, wait = [], -1.0, None, 0
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        for m in frozen_bn:  # frozen backbone keeps its imagenet BN stats
            m.eval()
        order = rng.permutation(train_idx)[:steps * batch_size]
        loss_sum = torch.zeros((), device=DEVICE)
        for s in range(0, len(order), batch_size):
            rows = order[s:s + batch_size]
            xb = augment(X[rows], gen, aug_strength).contiguous(memory_format=torch.channels_last)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                logits = model(xb)
            loss = loss_fn(logits.float(), y_gpu[rows])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.detach() * len(rows)

        p_val = predict(model, X, val_idx)
        val_auc = roc_auc_score(y[val_idx], p_val)
        history.append({"epoch": epoch + 1, "train_loss": float(loss_sum) / len(order),
                        "val_auc": val_auc, "seconds": time.time() - t0})
        log(f"  epoch {epoch + 1:2d}  loss {history[-1]['train_loss']:.4f}  val AUC {val_auc:.4f}")

        if val_auc > best_auc + 1e-6:
            best_auc, wait = val_auc, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                log(f"  stopping: no gain for {patience} epochs, best {best_auc:.4f}")
                break

    model.load_state_dict(best_state)
    return history
