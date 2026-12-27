"""Bring rebuilt values (1/cm) to the 8-bit grey scale of the published volume, which the public ink readers were taught on."""
import cv2
import numpy as np


def like_published(rebuilt, published, mask):
    """One slope for the whole sheet and one smooth offset, fitted on a blurred copy so that no fine detail is carried over.

    Returns the uint8 layers and a dict with the slope, the correlation with the published layers and the clipped share."""
    m = mask & (published[len(published) // 2] > 0)
    weight = m.astype("f4")
    blur = lambda a, s: np.stack([cv2.GaussianBlur(layer, (0, 0), s) for layer in a])
    w2, w40 = cv2.GaussianBlur(weight, (0, 0), 2) + 1e-6, cv2.GaussianBlur(weight, (0, 0), 40) + 1e-6
    p, r = published.astype("f4") * weight, rebuilt * weight
    a = blur(r, 2) / w2
    a -= blur(r, 40) / w40
    b = blur(p, 2) / w2
    b -= blur(p, 40) / w40
    k = m & (w2 > 0.95)
    slope = float((a[:, k] * b[:, k]).sum() / (a[:, k] ** 2).sum())
    offset = cv2.GaussianBlur((p - slope * r).mean(0), (0, 0), 40) / w40
    out = np.clip(np.round(slope * rebuilt + offset), 1, 255).astype(np.uint8) * mask
    seen = out[:, m]
    same = float(np.corrcoef(seen.ravel()[::7], published[:, m].ravel()[::7])[0, 1])
    return out, {"slope": slope, "correlation_with_published": same, "clipped_share": float(((seen >= 255) | (seen <= 1)).mean())}
