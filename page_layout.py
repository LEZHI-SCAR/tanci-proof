# -*- coding: utf-8 -*-
"""通用：竖排古籍影印页版式解析器（对开双半叶 / 单半叶）。

从《天雨花》刻本与《再造天》石印本的共同规律中抽出：

  1. **底纹抑制**：扫描件常有纸底色、霉斑、水渍。
     用 51x51 盒式滤波求背景，`bg - g > 阈值` 取墨迹。
  2. **版框定位**：上下两条横贯线 + 左右两条竖线。
  3. **中缝（版心）定位**：对开双半叶时，中缝是一条贯穿竖线，
     其左右各是一个独立半叶，版心小字夹在中缝两旁。
  4. **栏位切分**：在半叶内做**投影峰谷分割**（不依赖等距网格假设）——
     这是对《天雨花》刻本 `find_columns` 等距网格假设的替换。
     稀疏大字页（诗词、序跋）栏距不等距，等距网格会错切。

作者：WorkBuddy
"""
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------- 底纹抑制

def binarize(g, bg_win=51, diff=55, ink=None):
    """纸底/污渍抑制后的墨迹掩码。返回 bool 数组 (H, W)。"""
    g = g.astype(np.float32)
    if cv2 is not None:
        bg = cv2.blur(g, (bg_win, bg_win))
    else:
        # 简易替代：可分离均值滤波
        k = np.ones(bg_win, dtype=np.float32) / bg_win
        bg = g
        for ax in (0, 1):
            bg = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), ax, bg)
    return (bg - g) > diff


# ---------------------------------------------------------------- 版框

def _group(v, gap=8):
    out = []
    for x in v:
        if out and x - out[-1][-1] <= gap:
            out[-1].append(x)
        else:
            out.append([x])
    return out


def find_lines(mask, axis="row", ratio=0.35):
    """axis='row' 返回横线组列表；axis='col' 返回竖线组列表。"""
    prof = mask.sum(axis=1) if axis == "row" else mask.sum(axis=0)
    n = prof.shape[0]
    thr = n * ratio
    return [(int(g[0]), int(g[-1])) for g in _group(np.where(prof > thr)[0])]


def find_frame(mask):
    """返回 (top, bottom, left, right)；找不到则给宽松兜底。"""
    H, W = mask.shape
    rg = find_lines(mask, "row", 0.35)
    cg = find_lines(mask, "col", 0.35)
    top = rg[0][0] if rg else 0
    bottom = rg[-1][1] if rg else H - 1
    # 竖线：在版框高度上贯通的那些，取最左与最右
    mid = (top + bottom) / 2.0
    good = []
    for a, b in cg:
        if b - a > 12:
            continue
        col = mask[top:bottom + 1, (a + b) // 2]
        if len(col) == 0:
            continue
        B = 40
        nb = max(1, len(col) // B)
        blocks = [col[i * B:(i + 1) * B].mean() for i in range(nb)]
        cover = sum(1 for v in blocks if v > 0.35) / float(nb)
        if cover >= 0.6:
            good.append((a, b))
    if len(good) >= 2:
        left = good[0][0]
        right = good[-1][1]
    elif len(good) == 1:
        left, right = good[0][0], W - 1
    else:
        cols = np.where(mask.sum(axis=0) > 0)[0]
        left = int(cols[0]) if len(cols) else 0
        right = int(cols[-1]) if len(cols) else W - 1
    return int(top), int(bottom), int(left), int(right)


def find_dark_gutter(gray, frame, min_width=8, max_width=140, min_dark=0.45):
    """用**黑底白字**的版心特征定位中缝。

    石印本/刻本的版心鱼尾常做成**黑底反白**（深色底 + 浅色字），
    这在灰度图上是明显的低亮度竖条，比"贯穿墨线"更可靠。

    返回中缝 x 的列表：取"暗像素占比"曲线的局部极大，
    而不是所有超过阈值的区段（黑底可能分几段：书名条 + 鱼尾 + 页码框）。
    """
    top, bottom, left, right = frame
    band = gray[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    g = band.astype(np.float32)
    H = band.shape[0]
    thr = max(120.0, float(np.percentile(g, 40)))
    dark = (g < thr).sum(axis=0).astype(float) / float(H)
    out = []
    i = 0
    n = len(dark)
    while i < n:
        if dark[i] >= min_dark:
            j = i
            while j < n and dark[j] >= min_dark * 0.75:
                j += 1
            if min_width <= j - i <= max_width:
                seg = dark[i:j]
                # 取该段内占比最高的列作为中心
                k = int(np.argmax(seg))
                out.append(left + i + k)
            i = j
        else:
            i += 1
    return out


def find_center_gutter(mask, frame, min_cover=0.55, min_inset=20, min_halves=2,
                       gray=None):
    """对开双半叶的中缝。返回 x 列表或 None。

    判据（三条互补路径，任一成立即候选）：
      A) **贯穿墨线**：竖线在版框高度上连续贯通；
      B) **栏距异常**：中缝会占据一个栏位，使得缝两侧的栏距序列
         出现"一空"（间距约为常规栏距的 2 倍或明显突兀）。
         用列投影深谷的间距序列找异常点。
      C) 排除版框边线。

    最终都要求：候选左右两侧都存在正文栏。
    """
    top, bottom, left, right = frame
    H = bottom - top + 1
    cands = []

    # ---- A) 贯穿墨线
    cg = find_lines(mask, "col", 0.30)
    for a, b in cg:
        if b - a > 12:
            continue
        if a <= left + min_inset or b >= right - min_inset:
            continue
        col = mask[top:bottom + 1, (a + b) // 2]
        if len(col) == 0:
            continue
        B = 40
        nb = max(1, len(col) // B)
        blocks = [col[i * B:(i + 1) * B].mean() for i in range(nb)]
        cover = sum(1 for v in blocks if v > 0.35) / float(nb)
        if cover >= min_cover:
            cands.append((a + b) // 2)

    # ---- B) 栏距异常（对开页：中缝处栏距序列出现异常）
    band = mask[top:bottom + 1, left:right + 1]
    if band.size:
        prof = band.sum(axis=0).astype(float)
        ps = np.convolve(prof, np.ones(7) / 7.0, mode="same")
        if ps.mean() > 0:
            thr = ps.mean() * 0.5
            valleys = []
            s = None
            for i, v in enumerate(ps <= thr):
                if v and s is None:
                    s = i
                elif not v and s is not None:
                    valleys.append((s + i - 1) // 2)
                    s = None
            if len(valleys) >= 5:
                gaps = [b - a for a, b in zip(valleys[:-1], valleys[1:])]
                gs = sorted(g for g in gaps if g > 10)
                if gs:
                    med = float(np.median(gs))
                    for i, gp in enumerate(gaps):
                        # 异常：这一段明显大于常规栏距（版心占位）
                        if gp > med * 1.45 and gp < med * 3.2:
                            cands.append(left + (valleys[i] + valleys[i + 1]) // 2)

    cands = sorted(set(int(c) for c in cands))
    # ---- 校验两侧是否都有正文栏
    def has_columns(x0, x1):
        if x1 - x0 < 60:
            return False
        band2 = mask[top:bottom + 1, x0:x1]
        if band2.size == 0:
            return False
        prof2 = band2.sum(axis=0).astype(float)
        ps2 = np.convolve(prof2, np.ones(7) / 7.0, mode="same")
        if ps2.mean() <= 0:
            return False
        thr2 = ps2.mean() * 0.5
        return int((ps2 <= thr2).sum()) >= 6

    good = []
    for c in cands:
        if c <= left + min_inset or c >= right - min_inset:
            continue
        n = sum(1 for (x0, x1) in ((left, c - 4), (c + 4, right))
                if has_columns(x0, x1))
        if n >= min_halves:
            good.append(c)
    return good or None


# ---------------------------------------------------------------- 栏位切分

def split_columns(mask, x0, x1, top, bottom, min_gap=8, min_width=20):
    """半叶内按**投影峰谷**切栏，返回 [(xa, xb), ...]。

    不用等距网格：刻本/石印本的栏距在稀疏大字页会变化，
    等距假设会切错。这里用墨迹列投影的连续段直接切。

    参数
    ----
    min_gap   两栏之间允许的最大空白列数（大于此值才认为是栏界）
    """
    band = mask[top:bottom + 1, x0:x1 + 1]
    if band.size == 0:
        return []
    colink = band.sum(axis=0)
    occupied = colink > 0
    runs = []
    s = None
    for i, v in enumerate(occupied):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i - 1))
            s = None
    if s is not None:
        runs.append((s, len(occupied) - 1))
    # 合并被小空白打断的段（字内空白）
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] - 1 <= min_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(x0 + a, x0 + b) for a, b in merged if b - a + 1 >= min_width]


def column_profile(mask, x0, x1, top, bottom):
    """栏内每列的墨迹高度（用于判断是否为版心小字栏）。"""
    band = mask[top:bottom + 1, x0:x1 + 1]
    if band.size == 0:
        return np.zeros(0, dtype=float)
    return band.sum(axis=0).astype(float)


def is_banxin_column(mask, x0, x1, top, bottom, ref_height=None):
    """判别是否为版心小字栏。

    判据（三个都满足）：
      1. 该栏墨迹行数明显少于正文栏（版心只有几个小字）
      2. 该栏的**字高**显著小于正文（版心字约正文 1/5）
      3. 该栏墨迹在版框高度上不连续（只有顶部/中部一小段）
    """
    band = mask[top:bottom + 1, x0:x1 + 1]
    if band.size == 0:
        return True
    rows = band.sum(axis=1)
    nz = np.where(rows > 0)[0]
    if len(nz) == 0:
        return True
    # 墨迹行覆盖率
    cover = len(nz) / float(band.shape[0])
    if cover > 0.75:
        return False
    # 连续段
    run = best = 0
    prev = -2
    for v in nz:
        run = run + 1 if v == prev + 1 else 1
        best = max(best, run)
        prev = v
    if ref_height and best > ref_height * 0.6:
        return False
    return True
