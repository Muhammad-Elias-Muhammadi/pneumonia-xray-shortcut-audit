import numpy as np
import torch
import torch.nn.functional as F

from .training import DEVICE, center_crop


def ensemble_prob(models, x):
    # mean P(pneumonia) over models, x is float (B,1,224,224)
    with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        return torch.stack([torch.softmax(m(x).float(), 1)[:, 1] for m in models]).mean(0)


def occlusion(models, img, grid=8):
    """Drop in prob of the predicted class when each grid x grid patch is set to the img mean.
    img = 256px uint8, returned map is 224px"""
    x = center_crop(torch.as_tensor(img, device=DEVICE).float()[None, None])
    base = ensemble_prob(models, x).item()
    sign = 1 if base >= 0.5 else -1
    step = x.shape[-1] // grid
    batch = x.repeat(grid * grid, 1, 1, 1)
    for k in range(grid * grid):
        r, c = divmod(k, grid)
        batch[k, :, r*step:(r+1)*step, c*step:(c+1)*step] = x.mean()
    drops = sign * (base - ensemble_prob(models, batch).cpu().numpy())
    heat = drops.reshape(grid, grid)
    return base, np.kron(heat, np.ones((step, step)))


def grad_cam(model, img):
    # grad-cam on the pneumonia logit, upsampled to 224
    store = {}
    layer = model.cam_layer()
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        x = center_crop(torch.as_tensor(img, device=DEVICE).float()[None, None]).requires_grad_(True)
        model.zero_grad()
        model(x)[0, 1].backward()
    finally:
        h1.remove()
        h2.remove()
    w = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def deletion_insertion(models, img, heat, steps=16):
    """Deletion/insertion faithfulness score (Petsiuk et al 2018).

    deletion: grey out pixels most->least important, prob should drop fast.
    insertion: paste them onto a blurred img, prob should rise fast.
    returns ins AUC - del AUC (higher = map is more faithful)
    """
    x = center_crop(torch.as_tensor(img, device=DEVICE).float()[None, None])
    blurred = F.avg_pool2d(x, 31, stride=1, padding=15)
    order = np.argsort(-heat.ravel())
    n = order.size
    base = ensemble_prob(models, x).item()
    cls = 1 if base >= 0.5 else 0
    dele, ins = [], []
    for k in range(steps + 1):
        mask = torch.zeros(n, device=DEVICE)
        mask[torch.as_tensor(order[: n * k // steps], device=DEVICE)] = 1
        mask = mask.view_as(x)
        pd_ = ensemble_prob(models, x * (1 - mask) + x.mean() * mask).item()
        pi_ = ensemble_prob(models, blurred * (1 - mask) + x * mask).item()
        dele.append(pd_ if cls else 1 - pd_)
        ins.append(pi_ if cls else 1 - pi_)
    return np.trapezoid(ins, dx=1 / steps) - np.trapezoid(dele, dx=1 / steps)
