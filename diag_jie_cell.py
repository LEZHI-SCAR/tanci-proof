# -*- coding: utf-8 -*-
"""刻本字格实测：确定每栏字数 N 与字距 pitch。"""
import os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import jie_grid as JG

P = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_jie\img\s100\p00005.png"
g = np.array(Image.open(P).convert("L"))
H, W = g.shape
print("整页 %dx%d" % (W, H))

ink = g < JG.INK
rows = ink.sum(axis=1)
nz = np.where(rows > 0)[0]
print("墨迹行范围: %d..%d" % (nz[0], nz[-1]))
cols = ink.sum(axis=0)
nzc = np.where(cols > 0)[0]
print("墨迹列范围: %d..%d" % (nzc[0], nzc[-1]))

# 纵向长线（框线）：某一列上墨迹连续很长
colcnt = ink.sum(axis=0)
longcols = [(x, int(colcnt[x])) for x in nzc if colcnt[x] > 500]
print("长竖线列:", longcols[:10])

# 取最右两栏之间的区域做剖面
top, bot = nz[0], nz[-1]
print("\n墨迹高度 = %d px" % (bot - top))

# 纵向投影，找字间低谷
prof = (g[top:bot + 1] < JG.INK).sum(axis=1).astype(float)
thr = prof.mean() * 0.30
low = prof <= thr
runs = []
s = None
for i, v in enumerate(low):
    if v and s is None:
        s = i
    elif not v and s is not None:
        runs.append((s, i - s)); s = None
if s is not None:
    runs.append((s, len(low) - s))
print("低谷段数:", len(runs))
print("低谷宽度分布:", sorted(set(r[1] for r in runs)))

# FFT 估 pitch
x = prof - prof.mean()
n = len(x)
f = np.fft.rfft(x, 2 * n)
freqs = np.fft.rfftfreq(2 * n)
mag = np.abs(f)
lo_f = 1.0 / 400.0
hi_f = 1.0 / 60.0
band = (freqs >= lo_f) & (freqs <= hi_f)
idx = np.argsort(mag * band)[-6:]
print("\nFFT 候选 pitch:")
for i in idx:
    if band[i] and mag[i] > 0:
        print("   pitch=%.1f  mag=%.0f" % (1.0 / freqs[i], mag[i]))

# 枚举 N 看 grid_score
print("\n各 N 的最优得分:")
for N in range(6, 30):
    b = JG.find_best_grid(g[top:bot + 1], n_range=range(N, N + 1))
    if b:
        print("   N=%2d pitch=%6.1f score=%8.2f" % (b[0], b[1], b[3]))
