# -*- coding: utf-8 -*-
"""《榴花梦》机械校订本生成器 v3（DP 对齐版）。

相对 v2（lhm_make_product2.py）的改动
------------------------------------
1. **底稿换成书序** `work/lhm_teng_base3.json`。v2 用的 base2 是**文件名字符串序**
   （09 → 100 → 101 … → 10 → 110 …），全书行序是乱的，成品读起来也是乱的。
2. **对齐表换成 DP 版** `work/lhm_align_page/line_map8.npz`
   （`lhm_align_dp.py` 产出：册级全局单调 DP，不是 v7 的 stride-1 对角投票）。
3. **附册（校勘/目录/题词）不进正文**，单独输出到
   `榴花梦-附冊校勘.txt`。附册是**简体现代散文**（校勘说明），1998 侧无对应正文。
4. **合并列拆分**：誊印 OCR 有 7.55% 的行 >7 字（一行挤两个韵句）。
   v2 把它们当一整行输出，成品里就出现「一行两句」，破坏七言节奏。
   v3 把多出来的字**归还给相邻韵句**（前导余字 → 上一韵句的尾部，
   后随余字 → 下一韵句的头部），实在贴不上的才单列成「残文行」并记入校记。
5. **补行**：OCR 整列漏检的韵句（1998 侧有、誊印侧无对应行）在**两个已对齐行之间**
   按 1998 原文补进正文，不让正文少掉一整列。
6. 校记新增三类：**补行**、**串列**（合并列拆分记录）、**残文**。

保守原则（可用 --fix-wrong 改）：**讹字只记录不改**。
底本取誊印影印本，1998 排印本作参校本；讹字保留誊印本用字，
1998 的异文写进校记，留给人工定夺。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

import numpy as np
import opencc

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses
from lhm_align_dp import load_rows

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
OUTDIR = os.path.join(NEWBOOK, "榴花梦-李桂玉")
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
HAN = re.compile(r"[\u3400-\u9fff]")
_s2t = opencc.OpenCC("s2t")
_t2s = opencc.OpenCC("t2s")


def align_chars(a, b):
    """字符级对齐（Needleman-Wunsch：匹配 +2 / 不匹配 -1 / 空位 -1）。

    a: 誊印行（简体）  b: 1998 韵句（简体）
    返回 (pairs, miss, wrong, extra)
      pairs : [(ia, ib)]  配上的位置
      miss  : [ib]        1998 有、誊印没有（**缺字**）
      wrong : [(ia,ib,ac,bc)]  两边都有但字不同（**讹字**）
      extra : [ia]        誊印有、1998 没有（**行内余字**，多半是串列）
    """
    if not a or not b:
        return [], list(range(len(b))), [], list(range(len(a)))
    mp = {}
    ca, cb = [], []
    for ch in a:
        ca.append(mp.setdefault(ch, len(mp)))
    for ch in b:
        cb.append(mp.setdefault(ch, len(mp)))
    v = np.array(ca, dtype=np.int32)
    t = np.array(cb, dtype=np.int32)
    n, m = len(v), len(t)
    NEG = np.float32(-1e18)
    F = np.full((n + 1, m + 1), NEG, dtype=np.float32)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    F[0, 0] = 0.0
    F[0, 1:] = np.arange(1, m + 1, dtype=np.float32) * -1.0
    ptr[0, 1:] = 2
    F[1:, 0] = np.arange(1, n + 1, dtype=np.float32) * -1.0
    ptr[1:, 0] = 1
    eq = (v[:, None] == t[None, :])
    sc = np.where(eq, 2.0, -1.0).astype(np.float32)
    jj = np.arange(1, m + 1, dtype=np.float32)
    for i in range(1, n + 1):
        diag = F[i - 1, :-1] + sc[i - 1]
        up = F[i - 1, 1:] - 1.0
        cand = np.maximum(diag, up)
        X = np.maximum.accumulate(cand + jj)
        best = X - jj
        F[i, 1:] = best
        p = np.where(diag >= best, 0, np.where(up >= best, 1, 2))
        ptr[i, 1:] = p
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i, j] == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or ptr[i, j] == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    ma = set(x for x, _ in pairs)
    mb = set(y for _, y in pairs)
    miss = [ib for ib in range(m) if ib not in mb]
    wrong = [(ia, ib, a[ia], b[ib]) for ia, ib in pairs if a[ia] != b[ib]]
    extra = [ia for ia in range(n) if ia not in ma]
    return pairs, miss, wrong, extra


def attach(frag, target):
    """把残字 frag 贴到 target 上，返回 ({位置: 字}, 命中数)。"""
    if not frag or not target:
        return {}, 0
    pairs, miss, wrong, extra = align_chars(frag, target)
    hits = {}
    for ia, ib in pairs:
        if frag[ia] == target[ib]:
            hits[ib] = frag[ia]
    return hits, len(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(ALIGN_DIR, "line_map9.npz"))
    ap.add_argument("--out-txt", default=os.path.join(OUTDIR, "榴花梦-校訂本.txt"))
    ap.add_argument("--out-log", default=os.path.join(OUTDIR, "榴花梦-校記.txt"))
    ap.add_argument("--out-aux", default=os.path.join(OUTDIR, "榴花梦-附冊校勘.txt"))
    ap.add_argument("--use-model", type=int, default=1)
    ap.add_argument("--fix-wrong", type=int, default=0,
                    help="1 = 用 1998 的字改讹字（默认保守：只记不改）")
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_product3_report.json"))
    a = ap.parse_args()

    t0 = time.time()
    print("加载 1998 韵句 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [v[1] for v in verses]
    vpuncts = [v[2] if len(v) > 2 else "" for v in verses]
    n_v = len(vtexts)

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    rtexts = [r[0] for r in rows]
    rsimp = [_t2s.convert(t) for t in rtexts]
    print("  底稿页 %d，正文行 %d" % (len(pages), len(rows)), flush=True)

    z = np.load(a.align)
    row2v = z["row2v"]
    v2row = z["v2row"]
    M = len(rows)
    print("  对齐表：命中行 %d / %d（%.1f%%），认领韵句 %d / %d（%.1f%%）"
          % (int((row2v >= 0).sum()), M, 100.0 * (row2v >= 0).sum() / max(1, M),
             int((v2row >= 0).sum()), n_v, 100.0 * (v2row >= 0).sum() / max(1, n_v)),
          flush=True)

    rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        rowidx[(pi, li)] = i

    # ---------------- 逐行字符级对齐 + 串列拆分 ----------------
    print("字符级对齐 ...", flush=True)
    info = {}
    for ri in range(M):
        v = int(row2v[ri])
        if v < 0:
            continue
        pairs, miss, wrong, extra = align_chars(rsimp[ri], vtexts[v])
        info[ri] = {"v": v, "pairs": pairs, "miss": miss, "wrong": wrong,
                    "extra": extra}
    print("  已处理 %d 行 (%.0fs)" % (len(info), time.time() - t0), flush=True)

    # 残字归位：后随余字 -> 下一韵句头部；前导余字 -> 前面未认领的韵句尾部
    overlay = {}          # 韵句 -> {位置: 字}
    frag_log = []
    for ri, d0 in info.items():
        extra = d0["extra"]
        if not extra:
            continue
        v = d0["v"]
        mat = set(p[0] for p in d0["pairs"])
        first = min(mat) if mat else len(rtexts[ri])
        last = max(mat) if mat else -1
        lead = [ia for ia in extra if ia < first]
        trail = [ia for ia in extra if ia > last]
        mid = [ia for ia in extra if first <= ia <= last]
        if trail:
            cand = v + 1
            if cand < n_v and v2row[cand] < 0:
                frag = "".join(rsimp[ri][ia] for ia in trail)
                hits, nh = attach(frag, vtexts[cand])
                if nh >= 2 and nh >= 0.4 * len(frag):
                    overlay.setdefault(cand, {}).update(hits)
                    frag_log.append((ri, cand, frag, "尾字归下一韵句", nh))
                    d0["extra"] = mid + lead
                    continue
        if lead:
            best = None
            for cand in range(max(0, v - 10), v):
                if v2row[cand] >= 0:
                    continue
                frag = "".join(rsimp[ri][ia] for ia in lead)
                hits, nh = attach(frag, vtexts[cand])
                if nh >= 2 and nh >= 0.4 * len(frag):
                    if best is None or nh > best[2]:
                        best = (cand, hits, nh, frag)
            if best:
                cand, hits, nh, frag = best
                overlay.setdefault(cand, {}).update(hits)
                frag_log.append((ri, cand, frag, "首字归前一韵句", nh))
                d0["extra"] = mid + trail
                continue
        if mid:
            frag_log.append((ri, -1, "".join(rsimp[ri][ia] for ia in mid), "行中余字", len(mid)))
    print("  残字归位 %d 处" % len(frag_log), flush=True)

    # ---------------- 模型兜底（未对齐列） ----------------
    model_punct = {}
    if a.use_model:
        try:
            import torch
            from transformers import AutoTokenizer
            import punct_decide
            from train_punct_bert import BertPunct, BERT_DIR
            from bert_fast import CharTokenizer
            torch.set_num_threads(8)
            tok = AutoTokenizer.from_pretrained(BERT_DIR)
            tk = CharTokenizer(tok)
            model = BertPunct(BERT_DIR)
            ck = torch.load(os.path.join(BASE, "models", "punct_bert_p10.pt"),
                            map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state"])
            model.eval()
            print("  模型兜底已加载（p10）", flush=True)
            by_file = collections.OrderedDict()
            for pi, pg in enumerate(pages):
                if pg.get("aux"):
                    continue
                for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
                    if k != "t":
                        continue
                    ri = rowidx.get((pi, li))
                    if ri is None or row2v[ri] >= 0:
                        continue
                    by_file.setdefault(pg["f"], []).append(ri)
            for fname, ris in by_file.items():
                chars = []
                spans = []
                for ri in ris:
                    st = len(chars)
                    chars.extend(list(rsimp[ri]))
                    spans.append((st, len(chars) - 1, ri))
                if not chars:
                    continue
                tp, bp, valid = punct_decide.char_probs_dual(
                    model, tok, chars, max_len=256, stride=224, batch=24)
                pred = punct_decide.decide(tp, bp, bnd_thresh=0.30)
                for (st, en, ri) in spans:
                    model_punct[ri] = {p: punct_decide.LABELS[pred[p]]
                                       for p in range(st, en + 1) if pred[p] > 0}
                print("    %s：未对齐行 %d 已用模型断句" % (fname[:18], len(ris)), flush=True)
        except Exception as e:
            print("  ⚠ 模型兜底不可用（%s），未对齐行按原样输出" % e, flush=True)

    # ---------------- 主输出 ----------------
    lines = []
    log = []
    stat = collections.Counter()
    aux_lines = []
    cur_file = None
    pending_v = -1          # 下一个待插入的韵句
    ins_log = []

    def verse_line(v):
        """未认领韵句的补行文本（繁体 + 1998 标点）。"""
        ov = overlay.get(v, {})
        t = vtexts[v]
        s = "".join(ov.get(i, _s2t.convert(t[i])) for i in range(len(t)))
        return s + vpuncts[v]

    for pi, pg in enumerate(pages):
        fname = pg["f"]
        if pg.get("aux"):
            aux_lines.append("【%s】" % fname.replace("_RapidOCRver_", "").replace(".txt", ""))
            for t, k in zip(pg["u"], pg["k"]):
                if k == "t" and t.strip():
                    aux_lines.append(t.strip())
            continue
        if fname != cur_file:
            cur_file = fname
            lines.append("")
            lines.append("【%s】" % fname.replace("_RapidOCRver_", "").replace(".txt", ""))
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k == "j":
                lines.append(t.strip())
                stat["卷标记"] += 1
                continue
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if not h:
                continue
            ri = rowidx.get((pi, li))
            if ri is None:
                lines.append(h)
                stat["短行"] += 1
                continue
            v = int(row2v[ri])
            if v < 0 or ri not in info:
                mp = model_punct.get(ri)
                if mp:
                    buf = []
                    for i, ch in enumerate(h):
                        buf.append(ch)
                        if i in mp:
                            buf.append(mp[i])
                    lines.append("".join(buf))
                else:
                    lines.append(h)
                stat["未校行"] += 1
                continue
            # --- 已对齐 ---
            d0 = info[ri]
            vtext = vtexts[v]
            pairs = d0["pairs"]
            miss = d0["miss"]
            wrong = d0["wrong"]
            extra = set(d0["extra"])
            by_vpos = {ib: ia for ia, ib in pairs}
            s = []
            for ib in range(len(vtext)):
                if ib in by_vpos:
                    ia = by_vpos[ib]
                    if a.fix_wrong and any(w[0] == ia for w in wrong):
                        w = [x for x in wrong if x[0] == ia][0]
                        s.append(_s2t.convert(w[3]))
                    else:
                        s.append(h[ia])
                else:
                    s.append(_s2t.convert(vtext[ib]))
            # 行内余字（贴不上的）：追加在后面并记校记
            leftover = "".join(h[ia] for ia in sorted(extra))
            if leftover:
                s.append(leftover)
                stat["残文"] += 1
            body = "".join(s)
            if vpuncts[v]:
                body += vpuncts[v]
            lines.append(body)
            stat["校订行"] += 1
            if miss:
                stat["补字"] += len(miss)
            if wrong:
                stat["讹字"] += len(wrong)
            # --- 插入中间漏检的韵句 ---
            if pending_v < 0:
                pending_v = v
            while pending_v < v:
                if v2row[pending_v] < 0:
                    lines.append(verse_line(pending_v))
                    stat["补行"] += 1
                    ins_log.append((pending_v, verse_line(pending_v)))
                pending_v += 1
            pending_v = v + 1

    # ---------------- 落盘 ----------------
    os.makedirs(os.path.dirname(a.out_txt), exist_ok=True)
    with open(a.out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.out_aux, "w", encoding="utf-8") as f:
        f.write("\n".join(aux_lines) + "\n")

    # 校记
    with open(a.out_log, "w", encoding="utf-8") as f:
        f.write("《榴花梦》誊印影印本 · 机械校订校记（DP 对齐版 v3）\n")
        f.write("底本：誊印影印本（OCR，繁体）　参校本：1998 影印排印本（OCR，简体）\n")
        f.write("方法：册级全局单调 DP 行级对齐 + 字符级补字 + 标点迁移 + 串列拆分；\n")
        f.write("      未对齐行由 p10 双头模型断句；讹字只记不改（留人工定夺）\n")
        f.write("统计：%s\n\n" % json.dumps(dict(stat), ensure_ascii=False))
        f.write("【一】补行（1998 有、誊印整列漏检）共 %d 行\n" % stat["补行"])
        for v, s in ins_log[:400]:
            f.write("  V%-7d %s\n" % (v, s))
        if len(ins_log) > 400:
            f.write("  …… 余 %d 行略\n" % (len(ins_log) - 400))
        f.write("\n【二】串列拆分（誊印一行挤两个韵句）共 %d 处\n" % len(frag_log))
        for ri, v, frag, kind, nh in frag_log[:2000]:
            f.write("  行%-7d -> V%-7d %s：%s（贴上 %d 字）\n"
                    % (ri, v, kind, frag, nh))
        if len(frag_log) > 2000:
            f.write("  …… 余 %d 处略\n" % (len(frag_log) - 2000))
        f.write("\n【三】逐行改动\n")
        n = 0
        for pi, pg in enumerate(pages):
            if pg.get("aux"):
                continue
            for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
                if k != "t":
                    continue
                ri = rowidx.get((pi, li))
                if ri is None or ri not in info:
                    continue
                d0 = info[ri]
                if not d0["miss"] and not d0["wrong"] and not d0["extra"]:
                    continue
                h = "".join(HAN.findall(t))
                v = d0["v"]
                vtext = vtexts[v]
                by_vpos = {ib: ia for ia, ib in d0["pairs"]}
                s = []
                for ib in range(len(vtext)):
                    if ib in by_vpos:
                        s.append(h[by_vpos[ib]])
                    else:
                        s.append(_s2t.convert(vtext[ib]))
                det = []
                if d0["miss"]:
                    det.append("补「%s」" % "".join(_s2t.convert(vtext[ib]) for ib in d0["miss"]))
                if d0["wrong"]:
                    det.append("讹「%s→%s」" % (
                        "".join(w[2] for w in d0["wrong"]),
                        "".join(w[3] for w in d0["wrong"])))
                if d0["extra"]:
                    det.append("余「%s」" % "".join(h[ia] for ia in d0["extra"]))
                log.append("【%s·第%d页·第%d行】\n  誊印：%s\n  校订：%s\n  %s"
                           % (pg["f"].replace("_RapidOCRver_", "").replace(".txt", ""),
                              pg["p"], li, h, "".join(s), "；".join(det)))
                n += 1
                if n >= 200000:
                    break
            if n >= 200000:
                break
        f.write("\n".join(log))

    print("\n输出：\n  %s\n  %s\n  %s" % (a.out_txt, a.out_log, a.out_aux))
    print("统计：%s" % json.dumps(dict(stat), ensure_ascii=False))
    print("用时 %.0fs" % (time.time() - t0))
    json.dump(dict(stat), open(a.report, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
