"""The one invented stroke that matters most: a level link between two legs that the sharper scan shows open.   python false_link.py"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
m, box = np.load(f"{HERE}/maps/r.npz"), np.s_[0:300, 180:560]
known = (m["known"] > 127).astype("u1")
outline, _ = cv2.findContours(known, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
zoom, panels = 2, []
for name, title in (("published_reader-v4", "Published volume"), ("rebuilt_reader-v4", "Rebuilt from the raw frames"), ("sharper_reader-v4", "2.4 um scan at 9.4 um"), ("known", "Known ink (organisers' map)")):
    p = cv2.cvtColor(m[name], cv2.COLOR_GRAY2BGR)
    if name != "known":
        cv2.drawContours(p, outline, -1, (60, 180, 255), 1, cv2.LINE_AA)
    p = cv2.resize(p[box], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    if name == "rebuilt_reader-v4":
        cv2.ellipse(p, ((365 - 180) * zoom, 201 * zoom), (110, 44), 0, 0, 360, (70, 70, 255), 3, cv2.LINE_AA)
    p = cv2.copyMakeBorder(p, 56, 0, 24, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))
    cv2.putText(p, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (240, 240, 240), 2, cv2.LINE_AA)
    panels.append(p)
page = cv2.copyMakeBorder(np.hstack(panels), 10, 130, 0, 24, cv2.BORDER_CONSTANT, value=(22, 22, 22))
y, cm = page.shape[0] - 112, round(10000 / 9.366 * zoom)
cv2.rectangle(page, (24, y), (24 + cm, y + 10), (245, 245, 245), -1)
write = lambda s, x, y: cv2.putText(page, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (225, 225, 225), 2, cv2.LINE_AA)
write("1 cm", 38 + cm, y + 16)
write("PHerc0841, piece r, ink read by reader-v4 (white). Orange outline: known ink. Red: the invented link, column 365, row 201. Published volume: 20250821151531.", 24, y + 54)
write("Sharper scan: 20260319124803. Scans: Vesuvius Challenge, CC BY-NC 4.0.", 24, y + 90)
cv2.imwrite(f"{HERE}/false_link.jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 92])
for name in ("published", "rebuilt", "sharper"):
    q = m[f"{name}_reader-v4"][190:215, 335:395] / 255
    print(f"{name:10s} reader-v4 at the link: mean {q.mean():.2f}, highest {q.max():.2f}")
