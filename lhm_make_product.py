# -*- coding: utf-8 -*-
"""《榴花梦》机械校订本生成器
   誊印影印本（OCR，繁体） + 1998 影印排印本（OCR，简体，带印刷标点）
   -> 校订本（繁体，带标点） + 校记

三件事
------
1. **补字**：誊印本 OCR 丢了约 22% 的字（全书 376.5 万 vs 原书 483.8 万）。
   借助字符级对齐（`lhm_align_prod.py` 的 vpos2t / tpos2v），
   把 1998 版对应位置上的字**补回**（简体转繁体）。
2. **迁标点**：1998 版是印刷本，标点可靠。把句界与标点类型迁到誊印本。
   若 1998 版把两句并成一句（14/21 字），按弹词体例补出 7 字韵句界
   （奇数句「，」、偶数句「。」），并在校记里标明「据体例补」。
3. **校记**：逐列记录补字 / 衍字 / 未校。

输出（默认 D:\\文稿夹\\新书\\榴花梦-李桂玉\\）：
   榴花梦-校訂本.txt   校订正文（每列一行，保持影印版式）
   榴花梦-校記.txt     校记
"""
import os
import re
import sys
import json
import time
import argparse
import bisect
import collections

import numpy as np
import opencc

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import lhm_align_sent as L

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_prod")
HAN = re.compile(r"[一-鿿]")
PUNCT = "，。？！：；、"
VERSE = 7
_s2t = opencc.OpenCC("s2t")


def trad(s):
    return _s2t.convert(s)


def load_teng():
    """-> (units, t_orig)
    units: [(kind, orig, simp, file, page, colidx, start, len)]"""
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base.json"),
                       encoding="utf-8"))
    units = []
    o_parts = []
    s_parts = []
    acc = 0
    for pg in d["pages"]:
        for ci, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            h = "".join(HAN.findall(t))
            if k == "t":
                simp = L._t2s.convert(h)
                units.append(("t", h, simp, pg["f"], pg["p"], ci, acc, len(h)))
                o_parts.append(h)
                s_parts.append(simp)
                acc += len(h)
            elif k == "j":
                units.append(("j", t.strip(), "", pg["f"], pg["p"], ci, acc, 0))
    return units, "".join(o_parts), "".join(s_parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-txt", default=os.path.join(
        NEWBOOK, "榴花梦-李桂玉", "榴花梦-校訂本.txt"))
    ap.add_argument("--out-log", default=os.path.join(
        NEWBOOK, "榴花梦-李桂玉", "榴花梦-校記.txt"))
    ap.add_argument("--use-model", type=int, default=1)
    ap.add_argument("--report", default=os.path.join(
        BASE, "logs", "lhm_product_report.json"))
    args = ap.parse_args()

    t0 = time.time()
    print("加载 1998 版句子 ...")
    sents = L.load_v98_sentences()
    print("加载誊印底稿 ...")
    units, t_orig, _ = load_teng()
    cols = [u for u in units if u[0] == "t"]
    print("  单元 %d（正文列 %d），誊印原字 %d"
          % (len(units), len(cols), len(t_orig)))

    align = {}
    for p in sorted(os.listdir(ALIGN_DIR)):
        if not p.endswith(".npz"):
            continue
        z = np.load(os.path.join(ALIGN_DIR, p))
        align[int(p[1:4])] = {
            "vpos2t": z["vpos2t"].astype(np.int64),
            "tpos2v": z["tpos2v"].astype(np.int64),
            "v_lo": int(z["v_lo"]), "v_hi": int(z["v_hi"]),
            "t_lo": int(z["t_lo"]), "t_hi": int(z["t_hi"]),
        }
    print("  对齐 %d 卷" % len(align))

    # ---- 全局 V 句表 ----
    v_start = [0]
    v_text = []
    v_punct = []
    for s in sents:
        v_text.append(s[1])
        v_punct.append(s[2])
        v_start.append(v_start[-1] + len(s[1]))
    v_len = [len(t) for t in v_text]
    v_end = v_start[1:]

    def sent_of(vp):
        return bisect.bisect_right(v_start, vp) - 1

    # ---- 列 -> 卷 ----
    col_end = [u[6] + u[7] for u in cols]

    def col_of_tpos(t):
        i = bisect.bisect_right(col_end, t) - 1
        return i if 0 <= i < len(cols) else -1

    # **列 -> 卷**：从实际匹配位置反推（不能信 t_lo/t_hi：首尾窗口偏移不可靠）
    col_score = collections.defaultdict(collections.Counter)
    vol_tmin = {}
    vol_tmax = {}
    for v, a in align.items():
        tpos = a["tpos2v"]
        idx = np.flatnonzero(tpos >= 0)
        if len(idx) == 0:
            continue
        ts = idx + a["t_lo"]
        vol_tmin[v] = int(ts.min())
        vol_tmax[v] = int(ts.max())
        for t in ts:
            ci = col_of_tpos(int(t))
            if ci >= 0:
                col_score[ci][v] += 1
    col_vol = {}
    for ci, cnt in col_score.items():
        col_vol[ci] = cnt.most_common(1)[0][0]
    # 把卷的实际 t 范围写回 align（供后续使用）
    for v in align:
        if v in vol_tmin:
            align[v]["t_lo"] = vol_tmin[v]
            align[v]["t_hi"] = vol_tmax[v] + 1

    # ---- 模型兜底（未对齐列）----
    model = None
    tok = None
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
        print("  模型兜底已加载（p10）")

    model_punct = {}
    if model is not None:
        by_file = collections.OrderedDict()
        for ci, u in enumerate(cols):
            if ci in col_vol:
                continue
            by_file.setdefault(u[3], []).append(ci)
        import punct_decide
        for fname, cis in by_file.items():
            chars = []
            spans = []
            for ci in cis:
                st = len(chars)
                s = cols[ci][2]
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
            print("  %s：未对齐列 %d 已用模型断句" % (fname[:16], len(cis)),
                  flush=True)

    # ---- 主循环 ----
    lines = []
    log = []
    cur_file = None
    stat = collections.Counter()
    cache_v = None
    vmap_all = {}
    tmap_all = {}
    t0 = time.time()
    for ci, u in enumerate(cols):
        kind, orig, simp, fname, page, colidx, cstart, clen = u
        if fname != cur_file:
            cur_file = fname
            lines.append("")
            lines.append("【%s】" % fname.replace("_RapidOCRver_", "")
                         .replace(".txt", ""))
        v = col_vol.get(ci)
        if v is None or v not in align:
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
            continue
        a = align[v]
        # 本卷的全局 V->T / T->V（**每卷只建一次**）
        if cache_v != v:
            cache_v = v
            vmap_all = {}
            tmap_all = {}
            for j in range(len(a["vpos2t"])):
                t = a["vpos2t"][j]
                if t >= 0:
                    vmap_all[a["v_lo"] + j] = a["t_lo"] + t
                    tmap_all[a["t_lo"] + t] = a["v_lo"] + j
        pairs = []
        for t in range(cstart, cstart + clen):
            vp = tmap_all.get(t, -1)
            if vp >= 0:
                pairs.append((t, vp))
        if not pairs:
            stat["未校列"] += 1
            lines.append(orig)
            continue
        first_vp = pairs[0][1]
        last_vp = pairs[-1][1]
        seg_start = first_vp
        p = first_vp - 1
        while p >= a["v_lo"] and p not in vmap_all:
            seg_start = p
            p -= 1
        seg_end = last_vp
        p = last_vp + 1
        while p < a["v_hi"] and p not in vmap_all:
            seg_end = p
            p += 1
        # ---- 组装 ----
        out = []            # [(vpos_or_None, char)]
        rest = []
        extra = []
        last_t = cstart - 1
        for vp in range(seg_start, seg_end + 1):
            t = vmap_all.get(vp, -1)
            if t >= 0:
                for x in range(last_t + 1, t):
                    out.append((None, t_orig[x]))
                    extra.append(x)
                out.append((vp, t_orig[t]))
                last_t = t
            else:
                si = sent_of(vp)
                off = vp - v_start[si]
                ch = trad(v_text[si][off]) if 0 <= off < len(v_text[si]) else ""
                out.append((vp, ch))
                rest.append((vp, ch))
        for x in range(last_t + 1, cstart + clen):
            out.append((None, t_orig[x]))
            extra.append(x)
        # ---- 标点 ----
        sent_punct = {}
        s_lo = max(0, sent_of(seg_start))
        s_hi = min(len(v_text) - 1, sent_of(seg_end))
        for si in range(s_lo, s_hi + 1):
            pu = v_punct[si]
            n = v_len[si]
            end_v = v_end[si] - 1
            if n > VERSE + 1 and n % VERSE == 0:
                for j in range(n // VERSE):
                    vv = v_start[si] + j * VERSE + VERSE - 1
                    if vv < seg_start or vv > seg_end:
                        continue
                    sent_punct[vv] = "，" if (j % 2 == 0) else "。"
                    stat["据体例补标点"] += 1
            elif pu:
                if seg_start <= end_v <= seg_end:
                    sent_punct[end_v] = pu
        # ---- 输出 ----
        s = []
        for vpos, ch in out:
            s.append(ch)
            if vpos is not None and vpos in sent_punct:
                s.append(sent_punct[vpos])
                stat["迁入标点"] += 1
        txt = "".join(s)
        lines.append(txt)
        stat["校订列"] += 1
        stat["补字"] += len(rest)
        stat["衍字"] += len(extra)
        if rest or extra:
            det = []
            if rest:
                det.append("补字「%s」" % "".join(c for _, c in rest))
            if extra:
                det.append("衍字「%s」" % "".join(t_orig[x] for x in extra))
            log.append("【%s·第%d页·第%d列】\n  誊印：%s\n  校订：%s\n  %s"
                       % (fname.replace("_RapidOCRver_", "").replace(".txt", ""),
                          page, colidx, orig, txt, "；".join(det)))

    os.makedirs(os.path.dirname(args.out_txt), exist_ok=True)
    with open(args.out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(args.out_log, "w", encoding="utf-8") as f:
        f.write("《榴花梦》誊印影印本 · 机械校订校记\n")
        f.write("底本：誊印影印本（OCR，繁体）　参校本：1998 影印排印本（OCR，简体）\n")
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
