# -*- coding: utf-8 -*-
"""《再造天》NLC 锦章书局石印绘图本 —— 栏级 OCR 适配器（E-68）。

## 为什么要单独写一个适配器（三个根因，逐个实测得出）

E-68 诊断：《再造天》绘图本 224 页（8 个 PDF），旧的行级 RapidOCR 只跑到
"8/224 页可用"。接手后实测，**不是书坏了，是三个口径问题**：

1. **源类型错**：`ocr_tyh_jie_mp.py` 硬编码 `REG.DjvuSource(spec)`，
   而绘图本是 **PDF** ⇒ 报「不是 IFF/DjVu 文件」。
   已在 `ocr_tyh_jie_mp.py` 加 `make_source()`（按 source_ext 选源）修掉。

2. **渲染降采样（主因）**：PDF 内嵌图是 **1920×1592**（约 300 DPI），
   而 `bookkit.PdfSource.render()` 用 `zoom = 2.0 * scale`，
   默认 scale=1.0 ⇒ 渲出 **921px 宽** ⇒ **像素量只有原图的一半**
   ⇒ 小字（每字 ~13px）糊成一片 ⇒ RapidOCR 全部误识。
   实测：scale=1.0（921px）几乎无有效识别；
   scale=2.1（1936px≈原生）开始出字；scale=3.0（2765px）明显最好。
   ⇒ 本适配器**默认 scale=3.0**。

3. **对开双页**：绘图本是**一版两半页**（左右各一版框，字向右起竖排），
   旧管线假设「一页一框」⇒ 栏切分把左右两半页混在一起。
   ⇒ 本适配器**先分半页**，再对每个半页独立跑版框 + 栏切分 + 识别。

## 用法

    # 副环境（OCR 推理）
    "C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe" \
        ocr_zaizaotian_sh.py --workers 8

    # 只跑前 N 页做体检
    ... ocr_zaizaotian_sh.py --end 20

产物：`books/zaizaotian_sh/ocr2/pNNNN.json`（半页级 items，含 half 标记）
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import book_registry as REG            # noqa: E402
import bookkit                          # noqa: E402
import ocr_tyh_jie_mp as M              # noqa: E402


# ★ E-68：绘图本专属栏距窗口（真值由 probe_e68c_sh_pitch.py 实测：
#   FFT 主频 79/72px、投影低谷间距中位 65px ⇒ 栏宽约 65~80px）
#   原刻本窗口是 120~500px（榴花梦/天雨花刻本，栏宽 223~269px）。
SH_PITCH_LO = 40
SH_PITCH_HI = 160
SH_MIN_W = 30
# ★ E-68b：小字书参数 —— 正文小字字距真值 ~48px（FFT 主周期 49.7），
#   低于 jie_grid 的默认下限（ACF lo=60 / 字格高下限 60px）⇒ 必须传小值。
SH_ACF_LO = 30
SH_CELL_MIN = 28


def split_halves(gray):
    """把一页切成左右两个半页的 x 区间。

    绘图本是**对开双页**：一个 PDF 页 = 左右两个半页，各有独立版框。
    判定：投影谷 + **对称性兜底**（中缝必在中点附近，偏移不超过 12%）。

    返回 [(x0, x1), (x0, x1)]；若判定不可靠，退回整页单块。
    """
    H, W = gray.shape
    ink = gray < M.INK
    colsum = ink.sum(axis=0).astype(float)
    sm = np.convolve(colsum, np.ones(31) / 31.0, mode="same")

    a, b = int(W * 0.35), int(W * 0.65)
    if b - a < 20:
        return [(0, W)]
    mid = a + int(np.argmin(sm[a:b]))

    # ★ 对称性兜底：真正的对开中缝必在几何中点 ±12% 内；
    #   投影谷若偏出该范围，多半是纸边/污渍造成的伪谷。
    c = W // 2
    if not (int(W * 0.38) <= mid <= int(W * 0.62)):
        mid = c

    # 中缝两侧必须是**内容密集**区（各有半页文字），否则不是对开
    def density(x0, x1):
        if x1 - x0 < 30:
            return 0.0
        return float(ink[:, x0:x1].sum()) / max(1, (x1 - x0) * H)

    dl, dr = density(0, mid), density(mid, W)
    # ★ E-73：0.10 → 0.03。手抄大字墨密度实测仅 ~0.07-0.08（子虛記 p756），
    #   原 0.10 阈值把正常密排手写页判成"非对开"⇒ 整页单块 ⇒ 428 页漏检。
    #   真空白页 dl,dr ~0 仍会被拦住；比例检查（>6 倍失衡）保留。
    if min(dl, dr) < 0.03 or max(dl, dr) / max(1e-9, min(dl, dr)) > 6.0:
        return [(0, W)]
    return [(0, mid), (mid, W)]


def ocr_half(gray, x0, x1, half_idx):
    """对单个半页做版框 + 栏切分 + 逐栏识别。返回 items 列表。

    ★ E-68：`gray` 应传入**已二值化**的整页图（白底黑字）。
    石印本的字图若直接喂灰度原图，识别模型（在刻本白纸扫描上训练/调参）
    会被深褐纸底干扰 ⇒ 输出乱码。二值化后与刻本字形同分布 ⇒ 识别正常
    （实测页 3：二值化前全乱码，二值化后逐字吻合原图）。
    """
    sub = gray[:, x0:x1]
    H, W = sub.shape
    if W < 60:
        return []
    try:
        items, W2, H2, ncol, frame = _ocr_page_sub(
            sub, pitch_lo=SH_PITCH_LO, pitch_hi=SH_PITCH_HI, min_w=SH_MIN_W,
            acf_lo=SH_ACF_LO)
    except Exception as e:
        print("!! half %d err %r" % (half_idx, e), flush=True)
        return []
    out = []
    for it in items:
        d = dict(it)
        d["half"] = half_idx
        d["ox"] = float(d.get("ox", 0)) + x0
        d["_x0"] = d.get("_x0", 0) + x0
        d["_x1"] = d.get("_x1", 0) + x0
        out.append(d)
    return out


def _ocr_page_sub(sub, pitch_lo=None, pitch_hi=None, min_w=None,
                  acf_lo=None):
    """M.ocr_page 的内存版（避免写临时 PNG）。

    复制 M.ocr_page 的主流程，但直接吃 numpy 灰度图；
    ★ E-68：栏距窗口可传（绘图本用 40~160px，见 probe_e68c 实测真值 ~65~72px）；
    ★ E-68b：`acf_lo` 透传给 est_pitch_acf —— 绘图本正文小字字距真值 ~48px
    （FFT 主周期 49.7 实测），低于默认搜索下限 60 ⇒ 必须传 ~30。
    """
    H, W = sub.shape
    frame = M.find_frame(sub)
    top, bottom, left, right = frame
    cols = M.find_columns(sub, frame, pitch_lo=pitch_lo,
                           pitch_hi=pitch_hi, min_w=min_w)
    if not cols:
        cols = [(left, right, 230)]

    # 页内多栏联合投票定字距（E-61）
    _pitch_cand = []
    for cx0, cx1, _y in cols:
        strip = sub[top:bottom + 1, cx0:cx1]
        if strip.size == 0 or (strip < M.INK).sum() < 200:
            continue
        s0 = strip[29:-24, :] if strip.shape[0] > 80 else strip
        if s0.size == 0:
            continue
        W0 = s0.shape[1]
        w = int(W0 * 0.8)
        x_ = (W0 - w) // 2
        p_ = M.JG.est_pitch_acf(M.JG._profile(s0[:, x_:x_ + w]),
                                lo=acf_lo if acf_lo else 60)
        if p_ and 0.30 * W0 <= p_ <= 1.20 * W0:
            _pitch_cand.append(p_)
    pitch_ref = float(np.median(_pitch_cand)) if len(_pitch_cand) >= 3 else None

    raw = []
    for cx0, cx1, _ in cols:
        strip = sub[top:bottom + 1, cx0:cx1]
        if strip.size == 0 or (strip < M.INK).sum() < 200:
            continue
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip
        if s.size == 0:
            continue
        txt, nch, sc, cells = M.recognize_column(
            s, want_cells=True, pitch_ref=pitch_ref,
            cell_min=SH_CELL_MIN, acf_lo=acf_lo)
        if not txt:
            continue
        raw.append(dict(text=txt, score=sc, chars=nch,
                        ox=float((cx0 + cx1) / 2), oy=float((top + bottom) / 2),
                        rx0=0, ry0=0, rx1=cx1 - cx0, ry1=bottom - top,
                        _cells=cells, _x0=cx0, _x1=cx1))
    return raw, W, H, len(cols), frame


def do_page(job):
    g1, fidx, pidx, scale, spec, out_dir, img_root = job
    out = os.path.join(out_dir, "p%04d.json" % g1)
    if os.path.exists(out):
        return (g1, -1, 0.0)
    img_dir = os.path.join(img_root, "s%03d" % int(round(scale * 100)))
    os.makedirs(img_dir, exist_ok=True)
    png = os.path.join(img_dir, "p%05d.png" % g1)
    try:
        src = M.make_source(spec)
        files = src.list_files()
        if not os.path.exists(png):
            src.render(files[fidx], pidx, png, scale=scale)
        gray = np.array(Image.open(png).convert("L"))
        # ★ E-68：**先按页校准墨阈值**（石印本纸面发暗，固定 INK=150
        #   会把 96% 的纸判成墨 ⇒ 版框/栏切分/白缝全链路失效）。
        #   每个 worker 进程独立，按页调用即按页生效。
        ink_used = M.calibrate_ink(gray)
        # ★ E-68：**整页二值化后再走管线**——识别模型在刻本白纸扫描上
        #   训练/调参，直接吃石印本灰度图会被深褐纸底干扰 ⇒ 乱码；
        #   二值化后与刻本字形同分布 ⇒ 识别正常（页 3 实测逐字吻合）。
        bw = np.where(gray < ink_used, 0, 255).astype(np.uint8)
        halves = split_halves(bw)
        items = []
        for hi, (x0, x1) in enumerate(halves):
            items.extend(ocr_half(bw, x0, x1, hi))
        # ---- 剔杂栏 + 阅读序 -------------------------------------
        # 判据：正文栏汉字占比高（石印本偶有句读点/污点，占比仍 >0.55）；
        # 版心（书名卷次）、框线残片、鱼尾的识别结果是低汉字占比的乱码。
        han = M.HAN
        clean = []
        for it in items:
            t = it.get("text", "") or ""
            nch = it.get("chars", 0) or 0
            nh = len(han.findall(t))
            if nch < 8:
                continue
            if nch and nh / max(1, nch) < 0.55:
                continue
            clean.append(it)
        # ★ 阅读序：对开双页**右半页先读**，半页内**栏从右往左**。
        #   依据（页 3 内容验证）：右半页最右栏 = 「序幼慶閱…」（序首），
        #   左半页最左栏 = 「道光六年歲次丙戌春二月 吳門女弟子宋淑吉謹序」（序末+落款）。
        clean.sort(key=lambda d: (-d.get("half", 0), -d.get("_x0", 0)))
        for i, d in enumerate(clean):
            d["ord"] = i
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"page": g1, "halves": len(halves),
                       "ink": ink_used, "items": clean},
                      f, ensure_ascii=False)
        return (g1, len(clean), 0.0)
    except Exception as e:
        return (g1, -2, repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=0, help="0=全部")
    ap.add_argument("--scale", type=float, default=3.0,
                    help="渲染倍率；3.0 ≈ 原生 2765px（实测最佳）")
    ap.add_argument("--files", default="")
    ap.add_argument("--spec", default="zaizaotian_sh")
    a = ap.parse_args()

    spec = [s for s, _ in REG.build_registry() if s.name == a.spec][0]
    work_root = os.path.join(BASE, "books", spec.name)
    img_root = os.path.join(work_root, "img")
    out_dir = os.path.join(work_root, "ocr2")
    os.makedirs(img_root, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    print("书：%s → %s (scale=%.1f)" % (spec.name, out_dir, a.scale), flush=True)

    src = M.make_source(spec)
    files = src.list_files()
    only = set(int(x) for x in a.files.split(",") if x.strip())
    jobs = []
    g = 0
    for fi, f in enumerate(files):
        n = src.count_pages(f)
        for pi in range(n):
            g += 1
            if only and fi not in only:
                continue
            if a.start <= g <= (a.end or 10 ** 9):
                jobs.append((g, fi, pi))
    todo = [j for j in jobs
            if not os.path.exists(os.path.join(out_dir, "p%04d.json" % j[0]))]
    print("待处理 %d 页 / 共 %d 页  workers=%d" % (len(todo), len(jobs), a.workers),
          flush=True)
    if not todo:
        print("ALL DONE")
        return

    t0 = time.time()
    done = 0
    logf = open(os.path.join(work_root, "ocr2_log.jsonl"), "a", encoding="utf-8")
    with Pool(a.workers) as pool:
        for (g1, n, err) in pool.imap_unordered(
                do_page, [(j[0], j[1], j[2], a.scale, spec, out_dir, img_root)
                          for j in todo], chunksize=1):
            done += 1
            logf.write(json.dumps({"p": g1, "items": n, "err": err}) + "\n")
            if n == -2:
                print("!! p%d %s" % (g1, err), flush=True)
            if done % 10 == 0 or done == 1:
                el = time.time() - t0
                logf.flush()
                print("  %d/%d  %.0fs  %.2f页/s  剩余 %.1f min"
                      % (done, len(todo), el, done / max(1e-9, el),
                         (len(todo) - done) / max(1e-9, done / el) / 60), flush=True)
    logf.close()
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
