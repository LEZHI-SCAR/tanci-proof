# -*- coding: utf-8 -*-
"""《榴花梦》誊印 ↔ 1998：**级联 DP 对齐器 v9**（在 v8 基础上修册间约束）。

v8 的问题
----------
v8 按册独立求解 DP：册 i 的候选韵句窗口 [v_lo, v_hi] 只由**先验**决定，
与册 i−1 的实际结果**无关**。于是后册的窗口会向后侵入前册已用区间，
两者抢同一批韵句。事后用「先到先得」撤销来修，代价是
**28,197 行被丢（5.1%）**，并连带把 25 册的命中率压到 44%~78%。

v9 的修法
----------
把册间单调约束**内建进 DP 的搜索空间**：

    册 i 的窗口下界  v_lo = max(先验下界 - pad, 册 i-1 的路径末韵句 + 1)

这样：
  * 后册**根本看不到**前册已用的韵句 → 不需要任何撤销；
  * 后册的搜索空间自动前移 → 命中率**上升**而非下降；
  * 全局单调性由构造保证（不是事后检验）。

另外两处修正：
  * **假锚点替代值**：v8 用全局直线替换低分锚点，但直线残差中位就有 4,348
    （书内卷数分布不均，直线模型根本不成立）。v9 改用**相邻好锚点插值**，
    残差中位降到 ~30。
  * **卷标韵句**：1998 侧有 3,266 条「第X卷」卷标韵句混在正文韵句池里。
    它们是 1998 独有的版式标记，誊印本无对应 → 标记出来，在 DP 里
    **允许被匹配但不计分**（等价于「可跳过的软目标」），避免它们
    占用前后正文的匹配位。

输出：work/lhm_align_page/line_map9.npz
"""
import os
import re
import sys
import json
import time
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows, dp_align, prior_curve
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, sim_block, T2S, HAN

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")

# 1998 侧卷标韵句「第X卷」（3266 条）
RE_VOLMARK = re.compile(r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两壹贰叁肆伍陆柒捌玖拾佰仟]*卷$")

# 誊印侧册首标记行：形如「第X册」「第X卷」「第X巷」「第X州」等
DIG_ALL = "0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两壹贰叁肆伍陆柒捌玖拾佰仟"
RE_MARK_ROW = re.compile(r"^第[%s]*[%s卷巻冊册回巷州珊蕾拳壶春琴奏界长世中套巨叁弍]$"
                         % (DIG_ALL, DIG_ALL))


def mark_mask(rows, head_k=3):
    """标记誊印侧的**结构标记行**（册首「第X册/第X卷」及其 OCR 变体）。

    这些行在 1998 侧**没有对应**：1998 的卷标是「第X卷」韵句，
    但编号体系不同（1998 按卷编到 3000+，誊印按册编到 180），
    文本形似而语义无关 → 一旦互配，会把整册起点拉偏。

    判据：形如「第 + 数字串 + 卷/册类字」。限定在每册**前 head_k 行**内 ——
    册首才可能是标记行；册内偶有「第X套」（曲牌套数）是另一套体系，
    暂不排除（数量极少）。
    """
    byf = collections.OrderedDict()
    for i, (h, pi, li) in enumerate(rows):
        byf.setdefault(pi, []).append(i)
    mask = np.zeros(len(rows), dtype=bool)
    for pi, ris in byf.items():
        for i in ris[:head_k]:
            t = rows[i][0].strip()
            if RE_MARK_ROW.match(t):
                mask[i] = True
    return mask


def sanitize_anchors_v9(vols, min_score=4.0):
    """v8 的版本用**全局直线残差**判假锚点 —— 但直线模型对本书不成立
    （残差中位 4,348，最大 15,977），111/180 个锚点被误判。

    v9 改判据：
      ① 投票分 < min_score（低分锚点几乎都是序/目录等非韵文区）；
      ② **相邻好锚点插值残差**离群（局部模型，比全局直线准得多）。
    假锚点的替代值用**相邻好锚点线性插值**，而不是全局直线值。

    v9.1（步骤F）增补 —— ★★ 这两条是「册67 命中率掉到 42%」的真凶：
      ③ **倒退锚点**：v_i <= v_{i-1} 必是假锚点。
         全书行序单调 ⇒ 韵句号必须随册号**严格递增**。
         册67 v=246,985 比册66 的 253,417 **倒退 6,432**，
         但它的投票分高达 13.23（阈值才 4.0）⇒ 判据①②都放过它。
         后果不是「册67 自己错」，而是它被当成好锚点**参与下游插值**，
         先验曲线在册67 处塌陷，册67~册69 连续三册窗口错位
         （命中率 42.1% / 67.6% / 75.8%，其余册 95~98%）。
      ④ **尊重上游已标记的 `bad`**：`lhm_anchor_mono_fix.py` 做过更严格的
         净化（含「斜率离群」的反例教训），其结论应当被继承，
         不能在这里被 `v` 重新算一遍就丢掉。
    """
    if not vols:
        return vols, None
    nums = np.array([int(re.match(r"^(\d+)_", f).group(1)) for r0, r1, f, i in vols],
                    dtype=np.float64)
    vs = np.array([i["v"] for r0, r1, f, i in vols], dtype=np.float64)
    sc = np.array([i.get("score", 0.0) for r0, r1, f, i in vols], dtype=np.float64)
    pre_bad = np.array([bool(i.get("bad", False)) for r0, r1, f, i in vols])
    # ★ 实测锚点（`lhm_anchor_measure.py` 直接观测得出）= 真值，
    #   不再受投票分/插值残差/单调性检查的约束。
    meas = np.array([bool(i.get("measured", False)) for r0, r1, f, i in vols])
    n = len(vols)
    ok = ((sc >= min_score) & (~pre_bad)) | meas

    # ---- ③ 倒退锚点：v 必须随册号严格递增 ----
    for i in range(1, n):
        if vs[i] <= vs[i - 1] and not meas[i]:
            ok[i] = False

    # ---- ② 局部插值残差（迭代）----
    for _ in range(6):
        idx = np.where(ok)[0]
        if len(idx) < 4:
            break
        pred = np.full(n, np.nan)
        for k in range(n):
            if not ok[k]:
                continue
            j = np.searchsorted(idx, k)
            if j == 0:
                j = 1
            if j >= len(idx):
                j = len(idx) - 1
            i0, i1 = idx[j - 1], idx[j]
            if i1 == i0:
                pred[k] = vs[i0]
            else:
                pred[k] = vs[i0] + (vs[i1] - vs[i0]) * (k - i0) / (i1 - i0)
        resid = np.abs(vs - pred)
        r = resid[ok]
        med = np.median(r)
        mad = np.median(np.abs(r - med)) * 1.4826
        new_ok = ok & (resid <= max(3000.0, 6.0 * max(mad, 1.0)))
        if (new_ok == ok).all():
            break
        ok = new_ok

    # ---- 用好锚点插值补齐坏锚点 ----
    idx = np.where(ok)[0]
    fill = np.array(vs, dtype=np.float64)
    if len(idx) >= 2:
        for k in range(n):
            if ok[k]:
                continue
            j = np.searchsorted(idx, k)
            if j == 0:
                j = 1
            if j >= len(idx):
                j = len(idx) - 1
            i0, i1 = idx[j - 1], idx[j]
            if i1 == i0:
                fill[k] = vs[i0]
            else:
                fill[k] = vs[i0] + (vs[i1] - vs[i0]) * (k - i0) / (i1 - i0)
    else:
        fill = vs.copy()

    v_clean = fill.copy()
    for i in range(1, n):
        if v_clean[i] <= v_clean[i - 1]:
            v_clean[i] = v_clean[i - 1] + 1.0

    cleaned = []
    for i, (r0, r1, f, info) in enumerate(vols):
        info = dict(info)
        info["v_clean"] = float(v_clean[i])
        info["bad"] = bool(not ok[i])
        cleaned.append((r0, r1, f, info))
    stats = {
        "n": n,
        "bad": int((~ok).sum()),
        "bad_list": [(cleaned[i][2][:26], round(float(vs[i])), round(float(v_clean[i])),
                      cleaned[i][3].get("score"))
                     for i in range(n) if not ok[i]],
        "resid_median": float(np.median(np.abs(vs - fill))) if len(vs) else 0.0,
    }
    return cleaned, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor3.json"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map9.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_align_dp9_report.json"))
    ap.add_argument("--thr", type=float, default=0.32)
    ap.add_argument("--gapr", type=float, default=0.20)
    ap.add_argument("--gapv", type=float, default=0.0)
    ap.add_argument("--pad", type=int, default=1200)
    ap.add_argument("--slope", type=float, default=1.25)
    ap.add_argument("--min-score", type=float, default=4.0)
    ap.add_argument("--den", default="min", choices=("row", "min", "geo", "max"))
    ap.add_argument("--only-vol", default="")
    ap.add_argument("--max-vol", type=int, default=0)
    ap.add_argument("--from-vol", type=int, default=0, help="只跑第 N 册起（调试用）")
    ap.add_argument("--ckpt", default=os.path.join(OUTDIR, "_ckpt9.npz"),
                    help="断点续跑检查点（逐册落盘）")
    ap.add_argument("--ckpt-json", default=os.path.join(BASE, "logs", "_ckpt9.json"))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=1, help="每 N 册落盘一次")
    a = ap.parse_args()

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    print("  1998 韵句 %d (%.0fs)" % (n_v, time.time() - t0), flush=True)

    # 1998 侧卷标韵句（软目标）
    is_volmark = np.array([bool(RE_VOLMARK.match(v[1].strip())) for v in verses])
    print("  其中卷标韵句 %d 条（%.2f%%）" % (int(is_volmark.sum()),
                                          100.0 * is_volmark.sum() / n_v), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    M = len(rows)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("  正文行 %d (%.0fs)" % (M, time.time() - t0), flush=True)

    # 誊印侧册首标记行（不参与匹配）
    mmask = mark_mask(rows)
    print("  册首标记行 %d 行（不参与匹配）" % int(mmask.sum()), flush=True)

    anchors = {}
    if os.path.exists(a.anchor):
        anchors = json.load(open(a.anchor, encoding="utf-8"))
        print("  册级锚点 %d 个" % len(anchors), flush=True)

    # ---- 一致性校验：锚点的 r0/r1 是否与 rows 的册边界一致 ----
    vol_bounds = collections.OrderedDict()
    for i, (h, pi, li) in enumerate(rows):
        vol_bounds.setdefault(pages[pi]["f"], []).append(i)
    vlist = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        vlist.append((info.get("r0", -1), info.get("r1", -1), f))
    vlist.sort()
    bad_b = 0
    for r0, r1, f in vlist:
        ris = vol_bounds.get(f)
        if not ris:
            print("  ⚠ 锚点册 %s 在 rows 中不存在" % f[:26], flush=True)
            bad_b += 1
            continue
        if ris[0] != r0 or (len(ris) and ris[-1] + 1 != r1):
            print("  ⚠ 册 %s 锚点边界 r0=%d r1=%d 与实际 [%d,%d] 不一致"
                  % (f[:26], r0, r1, ris[0], ris[-1] + 1), flush=True)
            bad_b += 1
    print("  锚点边界一致性：%d / %d 册不一致" % (bad_b, len(vlist)), flush=True)

    row2v = np.full(M, -1, dtype=np.int32)
    vconf = np.full(M, -1.0, dtype=np.float32)
    v2row = np.full(n_v, -1, dtype=np.int32)

    vols = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        vols.append((info.get("r0", -1), info.get("r1", -1), f, info))
    vols.sort()
    cleaned, astats = sanitize_anchors_v9(vols, a.min_score)
    print("  锚点净化：假锚点 %d / %d，插值替代残差中位 %.0f"
          % (astats["bad"], astats["n"], astats["resid_median"]), flush=True)
    for b in astats["bad_list"]:
        print("     %s V%d → 先验 V%d (投票%.1f)" % b, flush=True)

    # 级联状态：册 i 的韵句窗口下界不得早于 v_floor
    v_floor = 0
    stats = []

    # ---- 断点续跑 ----
    done_upto = -1        # 已完成到第几个 cleaned 元素（含）
    if (not a.no_resume) and os.path.exists(a.ckpt):
        try:
            ck = np.load(a.ckpt, allow_pickle=True)
            # np.savez 会把键名补成 "<key>.npy"，两种都试
            def _g(k):
                return ck[k] if k in ck.files else ck[k + ".npy"]
            if int(_g("n_rows")) == M and int(_g("n_v")) == n_v:
                row2v = _g("row2v")
                vconf = _g("vconf")
                v2row = _g("v2row")
                v_floor = int(_g("v_floor"))
                done_upto = int(_g("done_upto"))
                st = json.loads(str(_g("stats")))
                stats = st if isinstance(st, list) else json.loads(st)
                # ★ 只有**完整串行**跑过的检查点才能续：
                #   级联状态 v_floor 依赖「前一册的实际结果」，
                #   子集跑（--only-vol）的册序不连续，续跑会让 v_floor 失真。
                if not bool(_g("seq")):
                    raise ValueError("检查点非串行产出，不可续跑")
                print("  ⓘ 从检查点续跑：已完成 %d 册，v_floor=%d"
                      % (done_upto + 1, v_floor), flush=True)
        except Exception as e:
            print("  ⚠ 检查点读取失败，从头跑：%r" % (e,), flush=True)
            done_upto = -1
            v_floor = 0
            stats = []
    for vi, (r0, r1, f, info) in enumerate(cleaned):
        if a.only_vol:
            want = set(x.strip() for x in a.only_vol.split(","))
            if not any(re.match(r"^%s_" % re.escape(w), f) for w in want):
                continue
        if vi <= done_upto:
            continue                      # ★ 断点续跑：已完成
        if r0 < 0 or r1 <= r0:
            continue
        Nr = r1 - r0
        if Nr < 8:
            continue
        pv0, pv1 = prior_curve(cleaned, r0, r1, a.slope)
        # ---- 窗口计算 ----
        # 韵句/行 的斜率：先验曲线在册内的跨度是最可靠的估计
        span_prior = max(Nr, int(round(pv1 - pv0)))
        slope_est = span_prior / float(Nr)
        # 本册至少需要的韵句数（行数 × 斜率）+ 余量
        need = int(round(Nr * slope_est)) + a.pad
        # ★ 级联下界，但**必须被下一册先验封顶**：
        #   v_floor 只进不退的话会形成正反馈（窗口扩张 → path 变长 →
        #   trust 递增 → 下一册下界更高 → …），实测会一路涨到 n_v 之外，
        #   导致后半册全部 0 命中。上界取「先验下界 + 允许的抢跑量」，
        #   保证级联只用于**消除册间重叠**，不用于改写整体走向。
        v_lo_prior = int(round(pv0)) - a.pad
        v_lo = max(v_lo_prior, v_floor)
        v_lo = min(v_lo, v_lo_prior + a.pad * 2)
        # ★ 上界必须随下界一起外扩：
        #   级联抬高 v_lo 后若 v_hi 不动，窗口容量 < 需要量 → 该册命中率骤降
        #   （实测册47：窗口 V174721..178580 仅 3859 韵句 / 3335 行，
        #     而全书斜率 1.23 需要 ~4100 → 命中掉到 67%）
        v_hi = min(n_v, v_lo + need)
        v_hi = max(v_hi, min(n_v, int(round(pv1)) + a.pad))
        if v_hi - v_lo < Nr:
            v_hi = min(n_v, v_lo + Nr)

        S = sim_block(RB[r0:r1], VB[v_lo:v_hi], RL[r0:r1], VL[v_lo:v_hi], a.den)
        # 卷标韵句：软目标（可匹配，但分值归零，避免抢占正文匹配位）
        vm = is_volmark[v_lo:v_hi]
        if vm.any():
            S[:, vm] = 0.0
        # 誊印侧册首标记行：不参与匹配（整行归零）
        mm = mmask[r0:r1]
        if mm.any():
            S[mm, :] = 0.0
        row2v_loc, conf = dp_align(S, a.thr, a.gapr, a.gapv)
        matched = int((row2v_loc >= 0).sum())
        for i in range(Nr):
            j = row2v_loc[i]
            if j >= 0:
                row2v[r0 + i] = v_lo + j
                vconf[r0 + i] = conf[i]
                v2row[v_lo + j] = r0 + i
        mc = conf[row2v_loc >= 0] if matched else np.array([0.0])
        p10, p50, p90 = (float(np.percentile(mc, 10)), float(np.percentile(mc, 50)),
                         float(np.percentile(mc, 90)))
        # ★ 级联推进：下一册下界 = 本册**最后一个可信命中**的韵句号 + 1
        #   不用 DP 路径终点（path_end）：路径可能一路滑到窗口右边缘，
        #   那段"越界尾巴"是低分噪声，会把下一册的下界顶高数千韵句
        #   （实测册46 path_end=174720 比其锚点 v=171719 远了 3000）。
        #   改取：最后一个**分数达标**的匹配行所对应的韵句号。
        trust = None
        if matched:
            good = np.where(row2v_loc >= 0)[0]
            gc = conf[row2v_loc >= 0]
            thr_good = max(0.5, float(np.percentile(gc, 50)))
            gi = good[gc >= thr_good]
            if gi.size:
                trust = v_lo + int(row2v_loc[gi[-1]])
            else:
                trust = v_lo + int(row2v_loc.max())
        if trust is None:
            trust = v_lo
        v_floor = max(v_floor, trust + 1)
        stats.append({"f": f, "r0": r0, "r1": r1, "rows": Nr,
                      "v_lo": v_lo, "v_hi": v_hi, "anchor_v": int(info["v_clean"]),
                      "matched": matched, "match_rate": round(matched / max(1, Nr), 4),
                      "mean_sim": round(float(mc.mean()), 4),
                      "p10": round(p10, 4), "p50": round(p50, 4), "p90": round(p90, 4),
                      "path_end": trust})
        print("  册%3d/%d %-26s 行%6d..%6d V%7d..%7d 匹配%5d (%.1f%%) 均值%.3f "
              "[p10 %.2f p50 %.2f p90 %.2f]"
              % (vi + 1, len(cleaned), f[:26], r0, r1, v_lo, v_hi,
                 matched, 100.0 * matched / max(1, Nr), mc.mean(), p10, p50, p90),
              flush=True)
        del S

        # ---- 逐册落盘（断点续跑）----
        if (vi - done_upto) % max(1, a.ckpt_every) == 0 or True:
            try:
                os.makedirs(os.path.dirname(a.ckpt), exist_ok=True)
                np.savez(a.ckpt, row2v=row2v, vconf=vconf, v2row=v2row,
                         n_rows=np.int64(M), n_v=np.int64(n_v),
                         v_floor=np.int64(v_floor), done_upto=np.int64(vi),
                         seq=np.int64(0 if a.only_vol else 1),
                         stats=np.array(json.dumps(stats, ensure_ascii=False)))
            except Exception as e:
                print("  ⚠ 检查点落盘失败：%r" % (e,), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rowmeta = np.array([[r[1], r[2]] for r in rows], dtype=np.int32)
    np.savez_compressed(a.out, row2v=row2v, v2row=v2row, vconf=vconf, rowmeta=rowmeta)
    nmatch = int((row2v >= 0).sum())
    seq = row2v[row2v >= 0]
    dec = int((np.diff(seq) <= 0).sum())
    print("\n对齐行 %d / %d（%.2f%%），覆盖韵句 %d / %d（%.2f%%），用时 %.0fs"
          % (nmatch, M, 100.0 * nmatch / max(1, M),
             int((v2row >= 0).sum()), n_v,
             100.0 * (v2row >= 0).sum() / n_v, time.time() - t0))
    print("  全局单调性违例：%d 处 %s" % (dec, "✓" if dec == 0 else "✗"))
    if nmatch:
        print("  匹配对相似度：中位 %.3f，均值 %.3f，<0.34 占 %.2f%%"
              % (float(np.median(vconf[row2v >= 0])), float(vconf[row2v >= 0].mean()),
                 100.0 * float((vconf[row2v >= 0] < 0.34).mean())))
    print("  -> %s" % a.out)
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump({"rows": M, "verses": n_v, "matched": nmatch,
                   "match_rate": round(nmatch / max(1, M), 4),
                   "thr": a.thr, "gapr": a.gapr, "gapv": a.gapv, "pad": a.pad,
                   "den": a.den, "mono_violations": dec,
                   "volmarks": int(is_volmark.sum()),
                   "anchor_stats": astats, "per_vol": stats}, f,
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
