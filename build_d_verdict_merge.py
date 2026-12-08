# -*- coding: utf-8 -*-
"""E-89：把 D-② 模型裁决**并入《玉钏缘》正式校记**（任务②）。

问题：既有校记（`玉钏缘-校記（雙源對校）.txt`）的刻本侧位置 `kb_pos`
      属**旧产物域**（books/yuchuanyuan/ocr）；而 D-② 裁决的 `rec_pos`
      属**新产物域**（books/yuchuanyuan_ft/ocr）⇒ 两域不可直接换算
      （E-70 实锤：三域坐标互不相通，偏移随位置增长）。

解法：**先在刻本侧把两域对齐**（同源 OCR 产物 ⇒ 4-gram 唯一锚 + LIS 可通），
      得到 rec_pos → kb_pos 映射，再把裁决结论挂到既有校记条目上。

产出：
  1) `work/d_verdict_2kbpos.tsv`  裁决条目的旧域位置 + 裁决结论
  2) `D:\\文稿夹\\新书\\玉钏缘-校記（雙源對校）·附模型裁决.txt`
     正式校记的**增补卷**：在原校记卷节后追加「模型裁决」维度
  3) `work/d_verdict_in_kaoji.tsv`  已并入校记的条目（可直接回查）

用法（主环境）：
  python build_d_verdict_merge.py
"""
import config_paths as _cfg
import bisect
import collections
import csv
import glob
import json
import os
import re
import sys
import time

BASE = _cfg.BASE
sys.path.insert(0, BASE)

HAN = re.compile(r"[\u4e00-\u9fff]")
OLD_OCR = os.path.join(BASE, "books", "yuchuanyuan", "ocr")
NEW_OCR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
DUAL = os.path.join(BASE, "work", "ycy1987_dual_yiwen_detail.tsv")
VERD = os.path.join(BASE, "work", "d_model_verdict_final.tsv")
KAOJI = os.path.join(_cfg.NEWBOOK, r"玉钏缘-校記（雙源對校）.txt")
OUT_TSV = os.path.join(BASE, "work", "d_verdict_2kbpos.tsv")
OUT_MERGED = os.path.join(BASE, "work", "d_verdict_in_kaoji.tsv")
OUT_TXT = os.path.join(_cfg.NEWBOOK, r"玉钏缘-校記（雙源對校）·附模型裁决.txt")


def stream(files):
    """按阅读序拼出文本流（旧/新产物同一口径：栏右→左、栏内上→下）。"""
    ch = []
    for fn in files:
        d = json.load(open(fn, encoding="utf-8"))
        its = sorted(d.get("items", []), key=lambda x: -x.get("ox", 0))
        for it in its:
            ch.append("".join(HAN.findall(it.get("text", "") or "")))
    return "".join(ch)


def uniq4(s):
    d = collections.defaultdict(list)
    for i in range(len(s) - 3):
        d[s[i:i + 4]].append(i)
    return {k: v[0] for k, v in d.items() if len(v) == 1}


def lis_chain(pairs):
    """保序最长上升子链（返回 (old_pos, new_pos) 列表）。"""
    tails = []          # tails[i] = 长度 i+1 的最小结尾
    idxs = []
    for i, (a, b) in enumerate(pairs):
        k = bisect.bisect_left(tails, b)
        if k == len(tails):
            tails.append(b)
            idxs.append(i)
        else:
            tails[k] = b
            idxs[k] = i
    # 回溯
    res = []
    k = len(tails) - 1
    # 重新走一遍保存前驱
    prev = [-1] * len(pairs)
    tails2 = []
    tail_idx = []
    for i, (a, b) in enumerate(pairs):
        k = bisect.bisect_left(tails2, b)
        if k > 0:
            prev[i] = tail_idx[k - 1]
        if k == len(tails2):
            tails2.append(b)
            tail_idx.append(i)
        else:
            tails2[k] = b
            tail_idx[k] = i
    i = tail_idx[-1] if tail_idx else -1
    while i >= 0:
        res.append(pairs[i])
        i = prev[i]
    return res[::-1]


KAOJI_KB = os.path.join(_cfg.NEWBOOK, r"玉釧緣-機械校對版.txt")


def build_np_map():
    """裁决 rec_pos（新域）→ 整理本 np_pos（锚链内插）。"""
    import opencc
    import build_ft_dataset as BFD
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    np_flat = open(BFD.NP_TEXT, encoding="utf-8").read()
    np_han = "".join(BFD.HAN.findall(np_flat))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_han)
    u_kb = BFD.uniq4_index(rec)
    u_np = BFD.uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    chain = BFD.lis_chain([(u_kb[g], u_np[g]) for g in both])
    A = [a for a, _ in chain]
    B = [b for _, b in chain]
    print("新域→整理本 锚链 %d" % len(chain), flush=True)

    def f(pos):
        k = bisect.bisect_right(B, pos) - 1
        if k < 0:
            return -1
        if k >= len(B) - 1:
            return B[k] + (pos - B[k])
        if B[k + 1] == B[k]:
            return B[k]
        return B[k] + int(round((pos - B[k]) * (B[k + 1] - B[k])
                                / float(B[k + 1] - B[k])))
    return f, np_t


def build_map():
    # ★ 旧域必须与校记**完全同源** ⇒ 用交付成品的**纯汉字流**
    #   （既有校记的 kb_pos 就是 "".join(HAN.findall(open(KB_DELIV).read())) 的位置）
    #   ⚠️ 早先误用 books/yuchuanyuan/ocr 重建的流（835,920 字）⇒ 与交付成品
    #      （830,544 字）**栏序处理不同** ⇒ 位置偏移中位 19,920 字，已废。
    old = "".join(HAN.findall(open(KAOJI_KB, encoding="utf-8").read()))
    new = stream(sorted(glob.glob(os.path.join(NEW_OCR, "p*.json"))))
    print("旧域 %d 字｜新域 %d 字" % (len(old), len(new)), flush=True)
    uo, un = uniq4(old), uniq4(new)
    both = set(uo) & set(un)
    print("共同唯一 4-gram %d" % len(both), flush=True)
    pairs = sorted((uo[g], un[g]) for g in both)
    chain = lis_chain(pairs)
    print("锚链 %d（覆盖新域 %.2f%%）" % (len(chain),
                                          100.0 * len(chain) / len(new)), flush=True)
    A = [a for a, _ in chain]
    B = [b for _, b in chain]

    def new2old(pos):
        """新域位置 → 旧域位置（锚链内线性内插）。"""
        k = bisect.bisect_right(B, pos) - 1
        if k < 0:
            return None
        if k >= len(B) - 1:
            return A[k] + (pos - B[k])
        if B[k + 1] == B[k]:
            return A[k]
        return A[k] + int(round((pos - B[k]) * (A[k + 1] - A[k])
                                 / float(B[k + 1] - B[k])))
    return new2old, len(old), len(new), len(chain)


def main():
    t0 = time.time()
    new2old, n_old, n_new, n_chain = build_map()
    print("映射就绪（%.0fs）" % (time.time() - t0), flush=True)

    # 裁决 → 旧域位置
    vr = []
    with open(VERD, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        h = next(r)
        for x in r:
            vr.append(x)
    J = lambda k: h.index(k)
    print("裁决 %d 条" % len(vr), flush=True)

    # ★ **两域统一到「整理本位置」**再匹配（位置直接换算会错位，见 E-89）
    rec2np, np_t = build_np_map()
    mapped = []
    for x in vr:
        rp = int(x[J("rec_pos")])
        np_pos = rec2np(rp)
        mapped.append((np_pos, x[J("dc")], x[J("nc")], x[J("argmax")],
                       x[J("final_verdict")], x[J("final_conf")]))
    n_mapped = sum(1 for m in mapped if m[0] >= 0)
    print("映射成功 %d/%d" % (n_mapped, len(mapped)), flush=True)

    # 既有校记条目（旧域）
    rows = []
    with open(DUAL, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        h2 = next(r)
        for x in r:
            if len(x) > 6:
                rows.append(x)
    I = lambda k: h2.index(k)
    subs = [x for x in rows if x[I("kind")] == "sub"]
    print("既有异文条目 %d" % len(subs), flush=True)

    # ★ 校记条目 → 整理本 np_pos：用 np_ctx 的**前 4 字**在整理本流中定位
    np_idx = collections.defaultdict(list)
    for i in range(len(np_t) - 4):
        np_idx[np_t[i:i + 4]].append(i)

    def np_of(x):
        k = x[I("np_ctx")][:4]
        lst = np_idx.get(k)
        if not lst:
            return -1
        return lst[0]

    by_pos = collections.defaultdict(list)
    for x in subs:
        p = np_of(x)
        if p >= 0:
            by_pos[p].append(x)
    print("校记条目定位到 np_pos：%d / %d" % (sum(len(v) for v in by_pos.values()),
                                              len(subs)), flush=True)

    # 就近匹配：裁决的旧域位置 → 校记条目（同位置或最近邻）
    kb_sorted = sorted(by_pos)
    kb_sorted = sorted(by_pos)

    hit = 0
    hit_exact = 0
    out_rows = []
    for ko, dc, nc, am, fv, fc in mapped:
        if ko is None:
            continue
        # 邻近窗口（位置有 ±若干字偏差）
        lst = []
        for dd in range(0, 21):
            for cand_p in ((ko + dd,) if dd else ()) + ((ko - dd,) if dd else ()):
                if cand_p in by_pos:
                    lst.extend(by_pos[cand_p])
        if not lst:
            continue
        # 同一 np_pos 可能有多个条目 ⇒ 优先取 (dc,nc) 一致者
        pick0 = None
        for x in lst:
            if x[I("kb_char")] == dc and x[I("np_char")] == nc:
                pick0 = x
                break
        if pick0 is not None:
            out_rows.append([int(pick0[I("kb_pos")]), pick0[I("juan")], dc, nc,
                             am, fv, fc, 0])
            hit += 1
            hit_exact += 1
            continue
        ps = [int(x[I("kb_pos")]) for x in lst]
        k = bisect.bisect_left(ps, ko)
        best = None
        for d in (0, -1, 1, -2, 2, -3, 3, -5, 5, -8, 8, -12, 12, -20, 20,
                  -30, 30, -50, 50, -100, 100, -200, 200, -500, 500):
            j = k + d
            if 0 <= j < len(ps):
                if best is None or abs(ps[j] - ko) < abs(ps[best] - ko):
                    best = j
        if best is None:
            continue
        pick = lst[best]
        dist = abs(ps[best] - ko)
        hit += 1
        if dist <= 2:
            hit_exact += 1
        out_rows.append([int(pick[I("kb_pos")]), pick[I("juan")], dc, nc, am,
                         fv, fc, dist])
    print("并入校记 %d 条（匹配率 %.4f；位置距 ≤2 者 %d = %.3f）"
          % (hit, hit / max(1, len(mapped)), hit_exact,
             hit_exact / max(1, hit)),
          flush=True)

    with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["kb_pos", "juan", "dc", "nc", "argmax", "verdict",
                    "conf", "pos_dist"])
        w.writerows(out_rows)
    with open(OUT_MERGED, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["kb_pos", "juan", "dc", "nc", "argmax", "verdict", "conf"])
        for r0 in out_rows:
            w.writerow(r0[:7])

    # 增补卷（人读格式）
    per_juan = collections.defaultdict(lambda: collections.Counter())
    detail = collections.defaultdict(list)
    for kb, juan, dc, nc, am, fv, fc, dist in out_rows:
        per_juan[int(juan)][fv] += 1
        if fv != "待人工":
            detail[int(juan)].append((kb, dc, nc, am, fv, fc))
    L = []
    L.append("《玉钏缘》校記 · 模型裁決增補（附於《玉钏缘-校記（雙源對校）》）")
    L.append("=" * 62)
    L.append("")
    L.append("【說明】")
    L.append("　· 本卷是《玉钏缘-校記（雙源對校）》的**模型裁決增補**：")
    L.append("　　對該校記中的**異文**條目，逐字比對兩側字形，")
    L.append("　　判定該處「刻本為正」還是「整理本為正」，作為**字形層面的旁證**；")
    L.append("　· 方法：把刻本**單字格**裁出（與 OCR 訓練集同口徑），")
    L.append("　　送通用 OCR 基線辨識，以 CTC 強制對齊單字打分比較")
    L.append("　　「字形更像刻本原字還是整理本正字」；")
    L.append("　· **僅 argmax 命中 dc 或 nc 者為裁決**（人工目視複核 12/12 通過）；")
    L.append("　　其餘標為「傾向參考」或「待人工」，**不作為裁決依據**。")
    L.append("")
    L.append("【裁決含義】")
    L.append("　· **刻訛整正**：字形更像整理本正字 ⇒ 整理本此處為正、刻本為訛；")
    L.append("　· **整訛刻正**：字形更像刻本原字 ⇒ 刻本此處為正、整理本為訛；")
    L.append("　· **待人工**：字形不可判。")
    L.append("")
    c_all = collections.Counter()
    for j in per_juan:
        c_all.update(per_juan[j])
    L.append("【總計】並入 %d 條：刻訛整正 %d／整訛刻正 %d／待人工 %d"
             % (len(out_rows), c_all["刻讹整正"], c_all["整讹刻正"],
                c_all["待人工"]))
    L.append("")
    L.append("【按卷統計】")
    L.append("　卷｜並入｜刻訛整正｜整訛刻正｜待人工")
    for j in sorted(per_juan):
        c = per_juan[j]
        L.append("　第%d卷｜%d｜%d｜%d｜%d"
                 % (j, sum(c.values()), c["刻讹整正"], c["整讹刻正"],
                    c["待人工"]))
    L.append("")
    L.append("【各卷裁決條目抽樣（每卷至多 8 條）】")
    for j in sorted(per_juan):
        items = detail.get(j, [])
        if not items:
            continue
        L.append("")
        L.append("── 第%d卷 ──" % j)
        for kb, dc, nc, am, fv, fc in items[:8]:
            L.append("　· 刻第%d字　「%s」↔整理本「%s」　⇒ **%s**"
                     % (kb, dc, nc, fv))
    L.append("")
    L.append("【注意】本卷僅提供**字形層面旁證**，不直接改動正文；")
    L.append("　「待人工」類須由人工或 LLM 依上下文裁決後方可定稿。")
    L.append("　逐條明細（含舊域位置、卷號、裁决、置信）見 work/d_verdict_in_kaoji.tsv。")
    with open(OUT_TXT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("-> %s" % OUT_TXT)
    print("-> %s" % OUT_TSV)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
