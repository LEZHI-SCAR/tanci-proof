# -*- coding: utf-8 -*-
"""《繡像筆生花-機械校對版》全书生成器 v4（两段式）。

两段式设计的原因
----------------
标点模型需要迭代训练（BiLSTM / RoBERTa），若把标点与排版耦合在一起，
每次换模型都要重跑 1319 页的 OCR 读取 + 几何断句 + 异体字规范化，
浪费大量时间。故拆成：

  阶段 1「制底」  work/book_base.json
      逐页：读 OCR -> 页面分流 -> 几何断句 -> 异体字规范化
      产出：每页的单元文本序列（不含标点）
  阶段 2「加标点」  输出 txt
      读底稿 -> 标点模型 -> 排版输出
      换标点模型只需重跑阶段 2（分钟级）

用法：
    python build_book4.py base          # 阶段 1
    python build_book4.py punct [模型]   # 阶段 2
    python build_book4.py all            # 全流程
"""
import os, sys, json, time, re, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import make_final as M
import pagekind
import longsplit
import huifix
import huiseq
import hui_authority
import hui_patch_apply
import split_v4
import verse_layer
from variantfix import VariantFixer

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = r"D:\文稿夹\新书"
# 成品路径走路径层：用户已把《繡像筆生花》目录移入「新书/繡像筆生花-邱心如/」，
# 写死旧路径会输出到「新书」根目录，与既有成品分叉。
try:
    import paths
    OUTFILE = paths.out("繡像筆生花-機械校對版.txt", "筆生花")
except Exception:
    OUTFILE = os.path.join(OUTDIR, "繡像筆生花-機械校對版.txt")
BASE_JSON = os.path.join(BASE, "work", "book_base.json")
REPORT = os.path.join(BASE, "logs", "build_report.json")
# 回号行：整行只有「第X回」（含卷次/书名款的混排不算，那是版心）
RE_HUI_ROW = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回$")
GEO_THRESH = 20          # 字内 2-8px / 句间 41-60px，取中间值
# v2 切分：相对间隙 + 七言韵文感知 + 碎片合并
# 实测（cmp_split3.py，700 栏）：7字句 32.6%->48.6%，<=3字碎片 35.1%->16.3%，
# 句均长 6.58->6.31（《再生缘》基准 6.28）
USE_V4_SPLIT = True
# 体裁规则层：韵文（7字联句）切分与配对标点
USE_VERSE_LAYER = True
# 几何否决阈值（模型 p(NONE) 高于此值则合并相邻单元）
# 可由环境变量 NONE_VETO 覆盖：阈值对成品句长影响极大。
#
# 2026-10-29 在榴花梦三层评测集上重新标定（p8 模型）：
#   veto=0.00 -> F1 0.838 / 0.801 / 0.743（召回过高，标点标多了）
#   veto=0.20 -> F1 0.853 / 0.816 / 0.773（最优，均句长 6.80 vs 金标 7.21）
#   veto>=0.45 -> 与 0.00 完全相同（p8 的 p(NONE) 极低，否决几乎不触发）
# 标定脚本：calib_thresholds.py
NONE_VETO = float(os.environ.get("NONE_VETO", "0.20"))


def split_units_thr(strip, text, thr=GEO_THRESH):
    """固定阈值几何断句 + DP 字符-墨迹段对齐。"""
    if strip.shape[1] >= strip.shape[0]:
        prof = (strip < 150).sum(axis=0)
    else:
        prof = (strip < 150).sum(axis=1)
    runs = M.ink_runs(prof)
    if len(runs) < 2:
        return [(text, len(text))]
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    bounds = []
    st = 0
    for i, g in enumerate(gaps):
        if g >= thr:
            bounds.append((st, i + 1))
            st = i + 1
    bounds.append((st, len(runs)))
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return []
    total_w = runs[-1][1] - runs[0][0]
    pitch = total_w / n
    n_run = len(runs)
    INF = float("inf")
    f = np.full((n + 1, n_run + 1), INF)
    bk = np.zeros((n + 1, n_run + 1), dtype=np.int32)
    f[0, 0] = 0.0
    for i in range(n):
        for j in range(n_run):
            if f[i, j] == INF:
                continue
            for k in range(1, 4):
                jj = j + k
                if jj > n_run:
                    break
                w = runs[jj - 1][1] - runs[j][0]
                c = f[i, j] + (w / pitch - 1.0) ** 2
                if c < f[i + 1, jj]:
                    f[i + 1, jj] = c
                    bk[i + 1, jj] = j
    best_j, best_v = n_run, INF
    for j in range(n_run + 1):
        if f[n, j] < best_v:
            best_v, best_j = f[n, j], j
    if best_v == INF:
        sizes = [b - a for a, b in bounds]
        tot = sum(sizes) or 1
        out, pos = [], 0
        for i, s in enumerate(sizes):
            if i == len(bounds) - 1:
                out.append("".join(chars[pos:])); pos = n
            else:
                cnt = max(1, int(round(n * s / tot)))
                out.append("".join(chars[pos:pos + cnt])); pos += cnt
        return [(u, len(u)) for u in out if u]
    seg = [None] * n
    j = best_j
    for i in range(n, 0, -1):
        pj = int(bk[i, j])
        seg[i - 1] = (pj, j)
        j = pj
    out = []
    for (a, b) in bounds:
        buf = [chars[i] for i in range(n)
               if seg[i][0] is not None and seg[i][0] < b and seg[i][1] > a]
        t = "".join(buf)
        if t:
            out.append((t, len(t)))
    return out


def stage_base(a=1, b=1319):
    """阶段 1：制底（OCR + 断句 + 异体字）。"""
    fixer = VariantFixer()
    pages = []
    nchar = 0
    t0 = time.time()
    for p in range(a, b + 1):
        cf = os.path.join(M.OCR_DIR, "p%04d.json" % p)
        if not os.path.exists(cf):
            continue
        d = json.load(open(cf, encoding="utf-8"))
        items = d.get("items", [])
        if not items:
            continue
        rot = M.PageRenderer.get(p)
        H, W = rot.shape
        k = M.WORK_SCALE / M.CONF_SCALE
        ordered = M.order_columns(items, d.get("W", 0), d.get("H", 0))
        kind = pagekind.classify_page(items)

        if kind == "title":
            units = [(M.clean_text(it.get("text", "")), 0)
                     for it in ordered if M.clean_text(it.get("text", ""))]
        elif kind == "toc":
            toc = pagekind.build_toc(ordered)
            units = []
            for hui, segs in toc:
                if hui:
                    units.append((hui, 0))
                for s in segs:
                    units.append((s, 0))
        elif kind == "portrait":
            units = pagekind.merge_portrait(items)
        else:
            raw = []
            for it in ordered:
                text = M.clean_text(it.get("text", ""))
                if not text:
                    continue
                x0 = max(0, int(it["rx0"] * k)); x1 = min(W, int(it["rx1"] * k))
                y0 = max(0, int(it["ry0"] * k)); y1 = min(H, int(it["ry1"] * k))
                if x1 - x0 < 20 or y1 - y0 < 5:
                    raw.append((text, len(text)))
                    continue
                if USE_V4_SPLIT:
                    # v2：相对间隙 + 韵文细分 + 碎片合并
                    for t in split_v4.split_column(rot[y0:y1, x0:x1], text):
                        raw.append((t, len(t)))
                else:
                    raw.extend(split_units_thr(rot[y0:y1, x0:x1], text))
            units = [(fixer.apply(t), n) for t, n in raw]

        pages.append({"p": p, "kind": kind,
                      "u": [t for t, _ in units]})
        nchar += sum(len(t) for t, _ in units)
        if p % 200 == 0:
            el = time.time() - t0
            print("  p%d/%d  %.0fs  %d 字  eta %.1f min"
                  % (p, b, el, nchar, el / max(1, p - a + 1) * (b - p) / 60), flush=True)

    os.makedirs(os.path.dirname(BASE_JSON), exist_ok=True)
    json.dump({"pages": pages}, open(BASE_JSON, "w", encoding="utf-8"),
              ensure_ascii=False)
    print("阶段1 完成: %d 页, %d 字, %.1f min -> %s"
          % (len(pages), nchar, (time.time() - t0) / 60, BASE_JSON))


def stage_punct(model_path=None, out=OUTFILE, backend="auto"):
    """阶段 2：加标点 + 排版输出。

    backend
    -------
      'auto'  优先 RoBERTa（语义强、标点分布更接近参照版），
               不可用时退回 BiLSTM
      'nn'    强制 BiLSTM
      'bert'  强制 RoBERTa
    """
    import nn_infer
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    print("底稿载入: %d 页" % len(pages))

    predictor = None
    bert = None
    if backend in ("auto", "bert"):
        try:
            import bert_infer
            # 模型路径可由环境变量 PUNCT_MODEL 指定，便于换模型重跑
            # 默认用 p9（弹词优先语料 + 修正后的标签对齐），见 docs/
            mdl = os.environ.get("PUNCT_MODEL", "punct_bert_p9.pt")
            if not os.path.isabs(mdl):
                mdl = os.path.join(BASE, "models", mdl)
            # 边界头阈值（双头决策）：句界位置由边界头决定
            bnd = float(os.environ.get("BND_THRESH", "0.60"))
            bp = bert_infer.BertPredictor(path=mdl, bnd_thresh=bnd)
            if bp.ok:
                bert = bp
                print("RoBERTa 模型: %s  边界阈值: %.2f" % (mdl, bnd))
        except Exception as e:
            print("RoBERTa 加载失败: %r" % (e,))
    if bert is None and backend in ("auto", "nn"):
        predictor = nn_infer.NNPredictor(model_path)
    print("标点模型: %s" % ("RoBERTa" if bert is not None else
                            ("BiLSTM" if predictor is not None else "不可用")))

    t0 = time.time()
    out_pages = []
    vlayer = verse_layer.VerseSegmenter() if USE_VERSE_LAYER else None
    for i, pg in enumerate(pages):
        # 回目补丁**先于**标点推理应用：
        # 回号行必须作为完整单元进入标点流程，否则短句「第X回」会被模型
        # 切碎并带上标点；随后由 hui_authority.process 统一置空标点，
        # 保证回目标题「独占一行」。
        units = hui_patch_apply.apply_patch(pg["u"], pg["p"])
        kind = pg["kind"]
        if kind in ("title", "toc", "portrait"):
            labeled = [(t, "") for t in units]
        else:
            # 回号单元标记为**硬边界**：
            # 模型对「第X回」这类短串给出高 p(NONE)（训练语料里它几乎
            # 不带标点），若不保护，它会被并入前面的散文段，
            # 导致回目标题行消失（实测回数从 32 掉到 23）。
            hard = set()
            for k, t in enumerate(units):
                ts = str(t).strip()
                if len(ts) <= 8 and RE_HUI_ROW.match(ts):
                    hard.add(k)
            # v7：**权威补丁指定的回目标题行**也必须设为硬边界。
            #
            # 实测根因（diag_patch_shift.py）：若不保护，标点模型会把
            # 「第X回」并进前面的散文段（模型对这些短串给出高 p(NONE)），
            # 单元序列被**合并** -> 补丁下标整体失效，32 处全部失配，
            # 成品只剩 18 个回目。
            # 保护后回号行独立成行，补丁下标在 verse_layer 之后依然有效。
            for k in hui_authority.patch_title_indices(pg["p"], len(units)):
                hard.add(k)
            if bert is not None:
                labeled = bert.predict_units(
                    [(t, "") for t in units],
                    none_veto=NONE_VETO, use_prior=True, hard=hard)
            elif predictor is not None:
                labeled = predictor.predict_units(
                    [(t, "") for t in units],
                    none_veto=NONE_VETO, use_prior=True, hard=hard)
            else:
                labeled = [(t, "。") for t in units]
            # 体裁规则层：韵文切分 + 联句配对
            if vlayer is not None:
                labeled = vlayer.split(labeled)
                labeled = vlayer.assign(labeled)
            if predictor is not None:
                labeled = longsplit.refine_long_units(labeled, predictor)
            labeled = [(huifix.fix_hui_numbers(t), p) for t, p in labeled]
        out_pages.append((pg["p"], labeled))
        if (i + 1) % 100 == 0:
            print("  标点 %d/%d  %.0fs" % (i + 1, len(pages), time.time() - t0), flush=True)

    # 回目号权威化 + 版心剔除：用三源锚点（正文回目行 + 目录联句 + 版心投票）
    # 确定的「页 -> 回号」映射，替换旧的 DP 校正（后者权重反向，会把真回目纠错）
    out_pages = hui_authority.process(out_pages, drop_shumei=True)

    nlines = M.render_output(out_pages, out, "")
    print("输出 %d 行 -> %s (%.1f min)"
          % (nlines, out, (time.time() - t0) / 60))

    # QA
    len_dist = collections.Counter()
    punct_dist = collections.Counter()
    hui_nums = []
    for _, r in out_pages:
        for t, pu in r:
            len_dist[len(t)] += 1
            punct_dist[pu] += 1
            # 只统计**独占一行**的回目标题（正文提及「第X回……」不算）
            m = re.match(r"^第([0-9一二三四五六七八九十百零两]+)回$", t.strip())
            if m:
                v = huifix.cn_to_int(m.group(1))
                if v:
                    hui_nums.append(v)
    hui_nums.sort()
    dup = [x for x, c in collections.Counter(hui_nums).items() if c > 1]
    gaps = [(hui_nums[i], hui_nums[i + 1]) for i in range(len(hui_nums) - 1)
            if hui_nums[i + 1] > hui_nums[i] + 1]
    tot_p = sum(punct_dist.values()) or 1
    nchar = sum(k * v for k, v in len_dist.items())
    rep = {"pages": len(out_pages), "chars": nchar, "lines": nlines,
           "hui_count": len(hui_nums),
           "hui_min": hui_nums[0] if hui_nums else None,
           "hui_max": hui_nums[-1] if hui_nums else None,
           "hui_duplicated": dup, "hui_gaps": gaps[:40],
           "punct_dist": dict(punct_dist.most_common()),
           "len_dist": {str(k): v for k, v in sorted(len_dist.items())}}
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    json.dump(rep, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n===== QA =====")
    print("字数 %d, 回目 %d 个 (%s~%s)"
          % (nchar, len(hui_nums), rep["hui_min"], rep["hui_max"]))
    print("重复回目:", dup if dup else "无")
    print("缺号区间:", gaps[:15] if gaps else "无")
    print("标点分布:", {k: "%d(%.1f%%)" % (v, v / tot_p * 100)
                          for k, v in punct_dist.most_common(6)})
    print("句长 top:", collections.Counter(
        l for l, _ in len_dist.most_common(10)).most_common(8))
    print("报告:", REPORT)


def fix_hui_globally(pages):
    """用全书严格递增 + 连续约束，校正回目号。"""
    hits = huiseq.collect(pages)
    if not hits:
        return pages
    res = huiseq.dp_correct(hits)
    if not res:
        return pages
    changes, seq = res
    by_page = {}
    for (idx, newv) in changes:
        pno, ui, pos, orig, digits, val = hits[idx]
        by_page.setdefault(pno, []).append((ui, pos, newv))
    out = []
    for pno, units in pages:
        if pno not in by_page:
            out.append((pno, units)); continue
        edits = by_page[pno]
        new_units = []
        ei = 0
        for ui, (text, pu) in enumerate(units):
            mine = [e for e in edits if e[0] == ui]
            if not mine:
                new_units.append((text, pu)); continue
            t = text
            for _, pos, newv in sorted(mine, key=lambda x: -x[1]):
                m = huiseq.RE_HUI.search(t, pos)
                if m and m.start() == pos:
                    t = t[:pos] + ("第%s回" % huifix.int_to_cn(newv)) + t[m.end():]
            new_units.append((t, pu))
        out.append((pno, new_units))
    print("回目号校正: %d 处改写" % len(changes))
    for idx, newv in changes[:10]:
        pno, ui, pos, orig, digits, val = hits[idx]
        print("   p%-4d %s -> 第%s回" % (pno, orig, huifix.int_to_cn(newv)))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "base":
        stage_base()
    elif cmd == "punct":
        stage_punct(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        stage_base()
        stage_punct()
