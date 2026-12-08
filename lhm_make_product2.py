# -*- coding: utf-8 -*-
"""《榴花梦》机械校订本生成器 v2（行级对齐版）

输入
----
* 誊印影印本底稿（OCR，繁体，含正文列 / 卷标记 / 版心）
* 1998 影印排印本韵句（简体，带印刷标点）
* 行级对齐表 work/lhm_align_page/line_map7.npz（v7 行级对角线投票）

三件事
------
1. **补字**：誊印本 OCR 掉字严重（整列 7 字的完整韵句只有 23.4 万 / 56.3 万列）。
   用行级对齐把 1998 版对应韵句的字**补回**（简体转繁体）。
2. **迁标点**：1998 版是印刷本，标点可靠。对齐上的列直接迁入该韵句的标点；
   未对齐的列用 **p10 双头模型**断句。
3. **校记**：逐列记录补字 / 讹字 / 未校。

输出（D:\\文稿夹\\新书\\榴花梦-李桂玉\\）：
   榴花梦-校訂本.txt   校订正文（保持誊印影印版式：每列一行）
   榴花梦-校記.txt     校记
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
import lhm_align_sent as L
import lhm_align_line as A

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
HAN = re.compile(r"[一-鿿]")
PUNCT = "，。？！：；、"
MAX_ALIGN_LEN = 8          # 超过这个长度的列按散文处理（不迁标点、不补字）
_s2t = opencc.OpenCC("s2t")
_t2s = L._t2s


def align_chars(a, b):
    """字符级对齐（Levenshtein，numpy 行向量化）。

    a: 誊印列（简体），b: 1998 韵句（简体）
    返回 (pairs[(ia,ib)], 缺字位置[(ia, ib)], 讹字[(ia,ib,a_ch,b_ch)])
    """
    if not a or not b:
        return [], [], []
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
        up = F[i - 1, 1:] + -1.0
        cand = np.maximum(diag, up)
        X = np.maximum.accumulate(cand - jj * -1.0)
        best = (X + jj * -1.0).astype(np.float32)
        F[i, 1:] = best
        p = np.where(diag >= best, 0, np.where(up >= best, 1, 2))
        ptr[i, 1:] = p.astype(np.int8)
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
    matched_a = set(i for i, _ in pairs)
    matched_b = set(j for _, j in pairs)
    miss = []
    wrong = []
    for ia, ib in pairs:
        if a[ia] != b[ib]:
            wrong.append((ia, ib, a[ia], b[ib]))
    # 缺字：1998 侧有、誊印侧没有的位置；按其在 1998 句中的位置挂到最近的左邻
    jset = sorted(matched_b)
    for ib in range(len(b)):
        if ib in matched_b:
            continue
        # 挂到前一个已匹配的誊印位置之后
        prev = None
        for x in jset:
            if x < ib:
                prev = x
            else:
                break
        ia = None
        for (x, y) in pairs:
            if y == prev:
                ia = x
                break
        miss.append((ia, ib))
    return pairs, miss, wrong


def load_teng(base_json=None, min_len=3):
    """-> (units, t_orig)
    units: [(kind, orig繁, simp简, file, page, colidx, start, len)]

    ⚠️ **顺序必须与 lhm_align_row7.py 的 rows 完全一致**，
    否则对齐表的行号会错位。两者都按「页序 → 页内行序」、
    都只取 k=='t'、都过滤掉汉字数 < min_len 的行。
    """
    if base_json is None:
        base_json = os.path.join(BASE, "work", "lhm_teng_base2.json")
        if not os.path.exists(base_json):
            base_json = os.path.join(BASE, "work", "lhm_teng_base.json")
    d = json.load(open(base_json, encoding="utf-8"))
    units = []
    o_parts = []
    acc = 0
    for pg in d["pages"]:
        for ci, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            h = "".join(HAN.findall(t))
            if k == "t":
                if len(h) < min_len:
                    continue
                units.append(("t", h, _t2s.convert(h), pg["f"], pg["p"], ci,
                              acc, len(h)))
                o_parts.append(h)
                acc += len(h)
            elif k == "j":
                units.append(("j", t.strip(), "", pg["f"], pg["p"], ci, acc, 0))
            elif k == "b":
                units.append(("b", t.strip(), "", pg["f"], pg["p"], ci, acc, 0))
    return units, "".join(o_parts)


def load_align(align_file=None):
    """载入对齐表 -> (row2v 数组)"""
    if align_file is None:
        for name, key in (("line_map7.npz", "row2v"), ("line_map.npz", "col2v")):
            p = os.path.join(ALIGN_DIR, name)
            if os.path.exists(p):
                z = np.load(p)
                if key in z:
                    print("  对齐表：%s（%s）" % (p, key))
                    return z[key]
    z = np.load(align_file)
    for key in ("row2v", "col2v"):
        if key in z:
            print("  对齐表：%s（%s）" % (align_file, key))
            return z[key]
    raise RuntimeError("对齐表缺 row2v/col2v")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-txt", default=os.path.join(
        NEWBOOK, "榴花梦-李桂玉", "榴花梦-校訂本.txt"))
    ap.add_argument("--out-log", default=os.path.join(
        NEWBOOK, "榴花梦-李桂玉", "榴花梦-校記.txt"))
    ap.add_argument("--use-model", type=int, default=1)
    ap.add_argument("--report", default=os.path.join(
        BASE, "logs", "lhm_product2_report.json"))
    ap.add_argument("--base", default="", help="底稿 JSON（默认正序底稿）")
    ap.add_argument("--align", default="", help="对齐表 npz")
    args = ap.parse_args()

    t0 = time.time()
    print("加载 1998 韵句 ...", flush=True)
    verses = A.load_v98_verses(verbose=True)
    print("加载誊印底稿 ...", flush=True)
    units, t_orig = load_teng(args.base or None)
    col_idx = [i for i, u in enumerate(units) if u[0] == "t"]
    print("  单元 %d（正文列 %d），誊印原字 %d"
          % (len(units), len(col_idx), len(t_orig)), flush=True)

    col2v = load_align(args.align or None)
    print("  对齐表载入：命中列 %d / %d" % (int((col2v >= 0).sum()), len(col2v)), flush=True)

    # ⚠️ **索引口径**：对齐表按「文本行序」索引（只含 k=='t' 的行），
    # 而本脚本的 ci 是「全文单元序」（含卷标记/版心）。
    # 两者内容逐行一致（已核验 0 不匹配），但下标不同 → 建映射。
    if len(col2v) == len(col_idx):
        row2col = np.full(len(col_idx), -1, dtype=np.int64)
        for ri, ci in enumerate(col_idx):
            row2col[ri] = ci
        print("  对齐表按文本行序索引，需经 row2col 映射（%d 行）" % len(col_idx), flush=True)
    else:
        row2col = None
        print("  ⚠️ 对齐表长度 %d 与文本行数 %d 不符，需检查" % (len(col2v), len(col_idx)),
              flush=True)

    # 建立「单元序 -> 文本行序」的反向映射，供 verse_of() 使用
    col2row = np.full(len(units), -1, dtype=np.int64)
    for ri, ci in enumerate(col_idx):
        col2row[ci] = ri

    def verse_of(ci):
        """单元序 ci -> 对齐到的 1998 韵句下标（-1 = 未对齐）。"""
        r = col2row[ci]
        if r < 0 or r >= len(col2v):
            return -1
        return int(col2v[r])

    # ---- 模型兜底（未对齐的列）----
    model_punct = {}
    if args.use_model:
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
        for ci in col_idx:
            if verse_of(ci) >= 0:
                continue
            by_file.setdefault(units[ci][3], []).append(ci)
        for fname, cis in by_file.items():
            chars = []
            spans = []
            for ci in cis:
                st = len(chars)
                s = units[ci][2]
                chars.extend(list(s))
                spans.append((st, len(chars) - 1, ci))
            if not chars:
                continue
            tp, bp, valid = punct_decide.char_probs_dual(
                model, tok, chars, max_len=256, stride=224, batch=24)
            pred = punct_decide.decide(tp, bp, bnd_thresh=0.30)
            for (st, en, ci) in spans:
                model_punct[ci] = {p: punct_decide.LABELS[pred[p]]
                                   for p in range(st, en + 1) if pred[p] > 0}
            print("  %s：未对齐列 %d 已用模型断句"
                  % (fname[:16], len(cis)), flush=True)

    # ---- 主循环：按底稿单元顺序输出，卷标记 / 版心原样保留 ----
    lines = []
    log = []
    stat = collections.Counter()
    cur_file = None
    ci = 0
    for u in units:
        kind = u[0]
        if kind != "t":
            if kind == "j":
                lines.append(u[1])
                stat["卷标记"] += 1
            continue
        fname, page, colidx, orig, simp = u[3], u[4], u[5], u[1], u[2]
        if fname != cur_file:
            cur_file = fname
            lines.append("")
            lines.append("【%s】" % fname.replace("_RapidOCRver_", "")
                         .replace(".txt", ""))
        v = verse_of(ci)
        if v >= 0 and u[7] <= MAX_ALIGN_LEN:
            vtext, vpunct = verses[v][1], verses[v][2]
            pairs, miss, wrong = align_chars(simp, vtext)
            ins = collections.defaultdict(list)
            for ia, ib in miss:
                ins[ia if ia is not None else -1].append(ib)
            merged = []
            rest = []
            for ia in range(len(orig)):
                for ib in sorted(ins.get(ia, [])):
                    merged.append((ia, _s2t.convert(vtext[ib])))
                    rest.append((ib, vtext[ib]))
                merged.append((ia, orig[ia]))
            for ib in sorted(ins.get(-1, [])):
                merged.append((len(orig), _s2t.convert(vtext[ib])))
                rest.append((ib, vtext[ib]))
            s = "".join(ch for _, ch in merged)
            if vpunct:
                s += vpunct
            stat["迁入标点"] += 1
            stat["补字"] += len(rest)
            stat["讹字"] += len(wrong)
            stat["校订列"] += 1
            lines.append(s)
            if rest or wrong:
                det = []
                if rest:
                    det.append("补「%s」" % "".join(x[1] for x in rest))
                if wrong:
                    det.append("讹「%s→%s」" % (
                        "".join(w[2] for w in wrong),
                        "".join(w[3] for w in wrong)))
                log.append("【%s·第%d页·第%d列】\n  誊印：%s\n  校订：%s\n  %s"
                           % (fname.replace("_RapidOCRver_", "")
                              .replace(".txt", ""), page, colidx,
                              orig, s, "；".join(det)))
        else:
            stat["未校列"] += 1
            mp = model_punct.get(ci)
            if mp:
                buf = []
                for i, ch in enumerate(orig):
                    buf.append(ch)
                    if i in mp:
                        buf.append(mp[i])
                lines.append("".join(buf))
            else:
                lines.append(orig)
        ci += 1

    os.makedirs(os.path.dirname(args.out_txt), exist_ok=True)
    with open(args.out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(args.out_log, "w", encoding="utf-8") as f:
        f.write("《榴花梦》誊印影印本 · 机械校订校记（行级对齐版）\n")
        f.write("底本：誊印影印本（OCR，繁体）　"
                "参校本：1998 影印排印本（OCR，简体）\n")
        f.write("方法：行级对齐（col2v）+ 字符级补字 + 标点迁移；"
                "未对齐列由 p10 双头模型断句\n")
        f.write("统计：%s\n\n" % json.dumps(dict(stat), ensure_ascii=False))
        f.write("\n".join(log))
    print("\n输出：%s" % args.out_txt)
    print("      %s" % args.out_log)
    print("统计：%s" % dict(stat))
    print("用时 %.0fs" % (time.time() - t0))
    json.dump(dict(stat), open(args.report, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
