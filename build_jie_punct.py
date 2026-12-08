# -*- coding: utf-8 -*-
"""**刻本「自身可读化」管线**（栏级 OCR → 格律切韵句 → 模型标点 → 機械校對版）。

适用
----
  * **没有排印本底本**的书：《玉钏缘》《再造天》道光本
  * 与《榴花梦-機械校對版.txt》**同性质**：影印本自身的可读化版本
    （不是对校本；没有底本就没有「校记」）。

与 E-60 的关系
--------------
  E-60 在 1998 排印本上定案的流程是：
    格律候选（硬约束）+ 模型 argmax + 兜底（低置信标「待核」），
    双集验证句界 F1 0.9804 / 0.9913。
  本脚本把同一套流程**平移到刻本侧**，只改两处：
    ① 输入单元 = **栏**（刻本竖排栏），不是行；
    ② 候选门槛放开（`min_verse_len=1`）—— 刻本一栏常只有 7~15 字。

★ 为什么刻本侧同样能用格律硬约束
  天雨花实测：正文栏固定 **13~15 字** ⇒ 一栏 ≈ **两个韵句（7+7=14）**
  ⇒ 栏内第 7 字处即联界；漏字时模型可在候选位上**不落点**（E-60 同机制）。

用法（环境 B，需要 torch/onnxruntime）：
  "C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe" \\
      build_jie_punct.py --spec yuchuanyuan --out "D:/文稿夹/新书/玉釧緣-機械校對版.txt"
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import time

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands_text as GT

HAN = re.compile(r"[\u3400-\u9fff]")
PUNCT = "，。？！；：、"


def load_columns(spec, work_root):
    """栏级 OCR → [(卷号, 全局页, [栏文本...])]"""
    d = os.path.join(work_root, spec, "ocr")
    files = sorted(glob.glob(os.path.join(d, "p*.json")))
    log = os.path.join(work_root, spec, "ocr_log.jsonl")
    srcmap = {}
    if os.path.exists(log):
        with open(log, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    dd = json.loads(line)
                except Exception:
                    continue
                if "p" in dd and "src" in dd:
                    srcmap[int(dd["p"])] = dd["src"]
    # 源文件序 → 卷号（重算页数，确定性）
    import book_registry as REG
    src_order = []
    src_range = {}
    try:
        for sp, _ in REG.build_registry():
            if sp.name != spec:
                continue
        sp = [x for x, _ in REG.build_registry() if x.name == spec][0]
        src = REG.DjvuSource(sp)
        g0 = 0
        for f in src.list_files():
            n = src.count_pages(f)
            src_order.append(f)
            src_range[f] = (g0 + 1, g0 + n)
            g0 += n
    except Exception as e:
        print("★ 页数重算失败（用日志 src）：%r" % (e,))
        for f in files:
            s = srcmap.get(int(os.path.basename(f)[1:5]), "")
            if s and s not in src_order:
                src_order.append(s)
    src_vol = {s: i + 1 for i, s in enumerate(src_order)}

    out = []
    for p in files:
        g = int(os.path.basename(p)[1:5])
        dd = json.load(open(p, encoding="utf-8"))
        items = [it for it in dd.get("items", []) if HAN.findall(it.get("text", ""))]
        items.sort(key=lambda it: -float(it.get("ox", 0)))   # 竖排右起
        cols = ["".join(HAN.findall(it.get("text", ""))) for it in items]
        cols = [c for c in cols if c]
        if not cols:
            continue
        vol = 0
        for s, (a, b) in src_range.items():
            if a <= g <= b:
                vol = src_vol.get(s, 0)
                break
        out.append((vol, g, cols))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="注册表书名（yuchuanyuan / zaizaotian_dg …）")
    ap.add_argument("--work", default=os.path.join(BASE, "books"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="punct_bert_p10.pt")
    ap.add_argument("--th-cand", type=float, default=0.10)
    ap.add_argument("--type-floor", type=float, default=0.40)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    t0 = time.time()
    pages = load_columns(a.spec, a.work)
    if not pages:
        print("★ 没有栏级 OCR 产物（%s/%s/ocr）" % (a.work, a.spec))
        return 2
    n_col = sum(len(c) for _, _, c in pages)
    n_han = sum(len(x) for _, _, c in pages for x in c)
    print("栏 %d（%d 页）/ %d 字｜载入 %.0fs" % (n_col, len(pages), n_han, time.time() - t0))

    # ---- 模型 ----
    import torch
    from transformers import AutoTokenizer
    import punct_decide
    from train_punct_bert import BertPunct, BERT_DIR
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = BertPunct(BERT_DIR)
    sd = torch.load(os.path.join(BASE, "models", a.model), map_location="cpu")
    if isinstance(sd, dict):
        for k in ("state", "model_state", "model"):
            if k in sd:
                sd = sd[k]
                break
    model.load_state_dict(sd)
    model.eval()
    torch.set_num_threads(a.threads)
    print("模型：%s（%.0fs）" % (a.model, time.time() - t0))

    LAB = punct_decide.LABELS
    out_lines = []
    n_cut = n_cand = n_flag = 0
    punct_cnt = collections.Counter()
    conf_all = []
    # 逐页批量推理（保留页内上下文）
    for pi, (vol, g, cols) in enumerate(pages):
        allchars = []
        spans = []
        for c in cols:
            spans.append((len(allchars), len(allchars) + len(c)))
            allchars.extend(c)
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, allchars, max_len=256, stride=224, batch=24)
        for (s0, s1) in spans:
            col = allchars[s0:s1]
            cands, meta = GT.candidates_text("".join(col), min_verse_len=1)
            cand_han = set()
            cells, _n = GT.cells_of(GT.strip_punct("".join(col)))
            for ci in cands:
                hi = GT.to_han_index(cells, ci)
                if hi >= 0:
                    cand_han.add(hi)
            buf = []
            for i in range(len(col)):
                gi = s0 + i
                if i in cand_han and valid[gi] and bp[gi, 1] >= a.th_cand:
                    pmax = float(tp[gi, 1:].max())
                    cls = LAB[int(tp[gi, 1:].argmax()) + 1]
                    buf.append(col[i])
                    buf.append(cls)
                    n_cut += 1
                    punct_cnt[cls] += 1
                    conf_all.append(pmax)
                    if pmax < a.type_floor:
                        n_flag += 1
                else:
                    buf.append(col[i])
            out_lines.append("".join(buf))
        if (pi + 1) % 200 == 0:
            print("  %d/%d 页  断句 %d（%.0fs）" % (pi + 1, len(pages), n_cut, time.time() - t0), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for ln in out_lines:
            f.write(ln + "\n")
    n_punct = sum(punct_cnt.values())
    rep = {"spec": a.spec, "n_pages": len(pages), "n_cols": n_col, "n_han": n_han,
           "n_cuts": n_cut, "cuts_per_col": n_cut / max(1, n_col),
           "punct_dist": {k: "%d(%.2f%%)" % (v, 100.0 * v / max(1, n_punct))
                          for k, v in punct_cnt.most_common()},
           "flagged": n_flag, "flag_pct": 100.0 * n_flag / max(1, n_cut),
           "conf_mean": float(np.mean(conf_all)) if conf_all else -1,
           "th_cand": a.th_cand, "model": a.model, "out": a.out,
           "elapsed_s": round(time.time() - t0, 1)}
    rp = a.report or os.path.join(BASE, "logs", "jie_punct_%s.json" % a.spec)
    json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n断句 %d（每栏 %.2f）｜标点分布 %s｜待核 %d（%.2f%%）"
          % (n_cut, n_cut / max(1, n_col), rep["punct_dist"], n_flag, rep["flag_pct"]))
    print("  -> %s" % a.out)
    print("  -> %s" % rp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
