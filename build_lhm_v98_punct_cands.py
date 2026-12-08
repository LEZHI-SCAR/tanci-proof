# -*- coding: utf-8 -*-
"""E-60：候选生成器接入 1998 排印本的标点生产（**适用域判别 + 兜底**）。

背景
----
交接提示词「下一步 4」：候选生成器对 1998 排印本召回 99.4803%、密度 1.0893、
每行候选中位 4 ⇒ 可直接用；但**漏召回全在散文行**，散文必须走模型自由断句
⇒ 需要**适用域判别 + 兜底**。

设计要点（对齐 E-56 的方法论：候选改动先离线核算，别反复跑模型）
------------------------------------------------------------------
  ① **模型概率落盘缓存**：每卷一个 npz（chars / tp / bp / valid + 行元数据 JSON）
     ⇒ 阈值、适用域参数、兜底策略的**离线扫描**零模型成本。
  ② **模型输入一律去标点**（标点模型输入不得依赖标点）；
     1998 原书自带标点**只作评测真值**，不参与推理。
  ③ 适用域判别信号 = `infer_phase_text` 的**格律自洽度**
     （「该相位下长度恰为 7 格的段占比」）：弹词行≈1.0，散文行≈0.1~0.3。
  ④ 兜底：候选位四类概率最大值 < `--type-floor` ⇒ 标「待核」。

用法（环境 B，需要 torch）：
  # 1) 落盘缓存（跑一次模型）
  python build_lhm_v98_punct_cands.py --files "v0[0-3][0-9].txt" --cache-dir work/e60_cache
  # 2) 离线扫描（无模型）
  python build_lhm_v98_punct_cands.py --cache-dir work/e60_cache --sweep
"""
import config_paths as _cfg
import argparse
import collections
import glob
import json
import os
import re
import sys
import time

import numpy as np

BASE = _cfg.BASE
sys.path.insert(0, BASE)

import lhm_grid_cands_text as GT

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUNCT = "，。？！；：、"


def parse_line(line):
    """→ (汉字流, 真值标点 [(汉字下标, 标点)], 噪声字符数)"""
    chars = []
    truth = []
    noise = 0
    for ch in line:
        if HAN.match(ch):
            chars.append(ch)
        elif ch in PUNCT:
            if chars:
                truth.append((len(chars) - 1, ch))
            else:
                noise += 1
        elif ch in " \t　\r\n":
            continue
        else:
            noise += 1
    return chars, truth, noise


def line_domain(truth):
    """按**真值**给行贴域标签（只用于评测分域，不参与推理）。"""
    if len(truth) < 2:
        return "prose"
    ends = [e for e, _ in truth]
    lens = []
    prev = -1
    for e in ends:
        lens.append(e - prev)
        prev = e
    return "verse" if all(L == 7 for L in lens) else "prose"


def build_cache(files, cache_dir, model_name, threads, limit_lines=0, verbose=True):
    """跑模型，落盘每卷的概率缓存。"""
    import torch
    from transformers import AutoTokenizer
    import punct_decide
    from train_punct_bert import BertPunct, BERT_DIR

    os.makedirs(cache_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = BertPunct(BERT_DIR)
    sd = torch.load(os.path.join(BASE, "models", model_name), map_location="cpu")
    if isinstance(sd, dict):
        for key in ("state", "model_state", "model"):
            if key in sd:
                sd = sd[key]
                break
    model.load_state_dict(sd)
    model.eval()
    torch.set_num_threads(threads)
    print("标点模型：%s" % model_name, flush=True)

    t0 = time.time()
    for fp in files:
        vol = os.path.splitext(os.path.basename(fp))[0]
        out = os.path.join(cache_dir, vol + ".npz")
        if os.path.exists(out):
            continue
        lines = []
        for raw in open(fp, encoding="utf-8", errors="replace"):
            raw = raw.rstrip("\n")
            if not raw:
                continue
            ch, truth, noise = parse_line(raw)
            if not ch:
                continue
            lines.append((ch, truth, noise))
            if limit_lines and len(lines) >= limit_lines:
                break
        if not lines:
            continue
        all_chars = []
        spans = []
        for ch, truth, noise in lines:
            spans.append({"s0": len(all_chars), "s1": len(all_chars) + len(ch),
                          "truth": truth, "noise": noise})
            all_chars.extend(ch)
        tp, bp, valid = punct_decide.char_probs_dual(
            model, tok, all_chars, max_len=256, stride=224, batch=24)
        # 每行的适用域信号与候选位
        for sp in spans:
            ch = all_chars[sp["s0"]:sp["s1"]]
            cells, n_han = GT.cells_of(GT.strip_punct("".join(ch)))
            phase, gconf = GT.infer_phase_text(cells)
            cand_cells, meta = GT.candidates_text("".join(ch))
            cand_han = []
            for ci in cand_cells:
                hi = GT.to_han_index(cells, ci)
                if hi >= 0:
                    cand_han.append(hi)
            sp["gconf"] = float(gconf)
            sp["phase"] = int(phase)
            sp["n_cells"] = len(cells)
            sp["cand"] = cand_han
            sp["domain"] = line_domain(sp["truth"])
        np.savez_compressed(out,
                            chars=np.array("".join(all_chars)),
                            tp=tp.astype(np.float32),
                            bp=bp.astype(np.float32),
                            valid=valid,
                            lines=np.array(json.dumps(spans, ensure_ascii=False)))
        if verbose:
            print("  缓存 %s（%d 行 / %d 字）%.0fs" %
                  (vol, len(lines), len(all_chars), time.time() - t0), flush=True)
    return time.time() - t0


def load_cache(cache_dir, files):
    """读缓存 → [(vol, chars, tp, bp, valid, spans)]"""
    out = []
    for fp in files:
        vol = os.path.splitext(os.path.basename(fp))[0]
        p = os.path.join(cache_dir, vol + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        spans = json.loads(str(z["lines"]))
        out.append((vol, str(z["chars"]), z["tp"], z["bp"], z["valid"], spans))
    return out


def evaluate(cache, mode="auto", grid_conf=0.5, th_cand=0.2, th_free=0.8,
             type_floor=0.4):
    """按给定参数评估（纯离线，无模型）。"""
    import punct_decide
    LAB = punct_decide.LABELS
    st = collections.defaultdict(lambda: collections.Counter())
    tp_f = collections.defaultdict(lambda: [0, 0, 0])   # TP, FP, FN
    type_hit = collections.defaultdict(lambda: [0, 0])
    len_pred = collections.Counter()
    len_true = collections.Counter()
    n_flag = 0
    conf_hist = collections.Counter()
    route = collections.Counter()

    for vol, chars, tp, bp, valid, spans in cache:
        for sp in spans:
            s0, s1 = sp["s0"], sp["s1"]
            L = s1 - s0
            tpos = {e: p for e, p in sp["truth"]}
            gconf = sp["gconf"]
            cand = set(sp["cand"])
            dom = sp["domain"]
            conf_hist[round(gconf, 1)] += 1

            if mode == "grid":
                m = "grid"
            elif mode == "free":
                m = "free"
            else:
                m = "grid" if gconf >= grid_conf else "free"
            route[(dom, m)] += 1

            pred = {}
            for i in range(L):
                gi = s0 + i
                if not valid[gi]:
                    continue
                if m == "grid":
                    if i not in cand or bp[gi, 1] < th_cand:
                        continue
                else:
                    if bp[gi, 1] < th_free:
                        continue
                if float(tp[gi, 1:].max()) < type_floor:
                    n_flag += 1
                pred[i] = LAB[int(tp[gi, 1:].argmax()) + 1]

            key = dom
            st[key]["lines"] += 1
            st[key]["chars"] += L
            pset = set(pred)
            tp_f[key][0] += len(pset & set(tpos))
            tp_f[key][1] += len(pset - set(tpos))
            tp_f[key][2] += len(set(tpos) - pset)
            for i in pset & set(tpos):
                type_hit[key][1] += 1
                if pred[i] == tpos[i]:
                    type_hit[key][0] += 1

            def lens_of(pos_set):
                out_l, prev = [], -1
                for i in sorted(pos_set):
                    out_l.append(i - prev)
                    prev = i
                return out_l
            for Lx in lens_of(pset):
                len_pred[Lx] += 1
            for Lx in lens_of(set(tpos)):
                len_true[Lx] += 1

    def prf(t):
        P = t[0] / max(1, t[0] + t[1])
        R = t[0] / max(1, t[0] + t[2])
        return P, R, (2 * P * R / max(1e-9, P + R))

    all_t = [sum(tp_f[k][i] for k in tp_f) for i in range(3)]
    P, R, F1 = prf(all_t)
    res = {
        "mode": mode, "grid_conf": grid_conf, "th_cand": th_cand, "th_free": th_free,
        "type_floor": type_floor,
        "overall": {"P": P, "R": R, "F1": F1, "TP": all_t[0], "FP": all_t[1], "FN": all_t[2]},
        "type_acc": type_hit["verse"][0] / max(1, type_hit["verse"][1]),
        "flagged": n_flag,
        "route": {"%s|%s" % k: v for k, v in sorted(route.items())},
        "by_domain": {},
        "conf_hist": {str(k): v for k, v in sorted(conf_hist.items())},
        "len_pred": len_pred, "len_true": len_true,
    }
    for dom in ("verse", "prose"):
        if dom in tp_f:
            p, r, f = prf(tp_f[dom])
            res["by_domain"][dom] = {
                "lines": st[dom]["lines"], "P": p, "R": r, "F1": f,
                "type_acc": type_hit[dom][0] / max(1, type_hit[dom][1]),
                "n_type": type_hit[dom][1],
            }
    return res


def write_verses(cache, outdir, mode="grid", grid_conf=0.5, th_cand=0.10,
                 th_free=0.8, type_floor=0.4):
    """按**《再生缘》标注集同构 schema** 输出 verses.jsonl / couplets.jsonl / report.json。

    schema（对齐 `work/zy_trad_verses/verses.jsonl`）：
      file, line, text, punct, nchar, n_slot, gaps, role, anomaly,
      ord_in_line, cells, hui, couplet_id, couplet_pos, couplet_end,
      inline_markers, lead_markers
    ⇒ 该标注集可直接喂给训练管线（`build_e3_cand_data.py` 等）。
    """
    import punct_decide
    LAB = punct_decide.LABELS
    os.makedirs(outdir, exist_ok=True)
    fv = open(os.path.join(outdir, "verses.jsonl"), "w", encoding="utf-8")
    fc = open(os.path.join(outdir, "couplets.jsonl"), "w", encoding="utf-8")
    n_verse = 0
    n_couplet = 0
    flagged_total = 0
    n_line = 0
    for vol, chars, tp, bp, valid, spans in cache:
        for li, sp in enumerate(spans, 1):
            s0, s1 = sp["s0"], sp["s1"]
            m = "grid" if (mode == "grid" or
                           (mode == "auto" and sp["gconf"] >= grid_conf)) else "free"
            cand = set(sp["cand"])
            segs = []          # [(start, end, punct, flagged)]
            for i in range(s1 - s0):
                gi = s0 + i
                if not valid[gi]:
                    continue
                if m == "grid":
                    if i not in cand or bp[gi, 1] < th_cand:
                        continue
                else:
                    if bp[gi, 1] < th_free:
                        continue
                pmax = float(tp[gi, 1:].max())
                segs.append((i, i + 1, LAB[int(tp[gi, 1:].argmax()) + 1],
                             pmax < type_floor))
            if not segs:
                continue
            n_line += 1
            # 按预测句界切成韵句
            bounds = [s[0] for s in segs]
            text = chars[s0:s1]
            cuts = []
            # ★ 韵句 k = chars[b_{k-1}+1 .. b_k]（b_{-1} = -1）
            #   ⇒ 首段从**行首**起（不是从第一个句界起），否则会把上一联末字吞进来
            for k, (st, en, p, fl) in enumerate(segs):
                start = 0 if k == 0 else bounds[k - 1] + 1
                end = en if k == len(segs) - 1 else bounds[k] + 1
                cuts.append((start, end, p, fl))
            nseg = len(cuts)
            for k, (a, b, p, fl) in enumerate(cuts):
                t = text[a:b]
                if not t:
                    continue
                cells = list(t)
                cid = k // 2
                cpos = k % 2 + 1
                fv.write(json.dumps({
                    "file": "%s.txt" % vol, "line": li, "text": t, "punct": p,
                    "nchar": len(t), "n_slot": len(cells), "gaps": [],
                    "role": "verse", "anomaly": (len(t) != 7),
                    "ord_in_line": k + 1, "cells": cells, "hui": 0,
                    "couplet_id": cid, "couplet_pos": cpos,
                    "couplet_end": (cpos == 2),
                    "inline_markers": [], "lead_markers": [],
                    "flagged": bool(fl), "grid_mode": m,
                }, ensure_ascii=False) + "\n")
                n_verse += 1
                flagged_total += 1 if fl else 0
            for cid in range((nseg + 1) // 2):
                ups = [c for k, c in enumerate(cuts) if k // 2 == cid]
                up = ups[0][2] if len(ups) > 0 else ""
                dn = ups[1][2] if len(ups) > 1 else ""
                fc.write(json.dumps({
                    "file": "%s.txt" % vol, "line": li, "couplet_id": cid,
                    "up": up, "down": dn,
                    "up_text": text[ups[0][0]:ups[0][1]] if len(ups) > 0 else "",
                    "down_text": text[ups[1][0]:ups[1][1]] if len(ups) > 1 else "",
                    "punct_end": dn or up,
                }, ensure_ascii=False) + "\n")
                n_couplet += 1
    fv.close()
    fc.close()
    rep = {"verses": n_verse, "couplets": n_couplet, "lines": n_line,
           "flagged": flagged_total, "mode": mode, "th_cand": th_cand,
           "th_free": th_free, "type_floor": type_floor}
    json.dump(rep, open(os.path.join(outdir, "report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    return rep


def run_text_mode(a):
    """通用模式：对任意纯文本（每行一段）做「格律候选 + 模型 argmax」标点。

    与 1998 主流程同口径：候选位由格律给出（硬约束），
    模型只在候选位上判「断不断」与「断成什么标点」；低置信位标「待核」。
    """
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
    LAB = punct_decide.LABELS

    lines = [l.rstrip("\n") for l in open(a.text, encoding="utf-8") if l.strip()]
    print("输入 %s：%d 段" % (a.text, len(lines)))
    n_cut = n_flag = 0
    pc = collections.Counter()
    outp = a.out_jsonl or (a.text + ".punct")
    # ★ **按块推理**（逐段调用有极大固定开销：16,809 段 ⇒ 16,809 次模型调用）
    #   ⇒ 把多段拼成一条长字符流一次推理，再按偏移切回各段。
    CHUNK = 20000
    # ★ E-64：**概率落盘**（供离线扫描各种策略，避免反复跑模型）
    dump = a.dump_probs
    TP = BP = VA = None
    CHAR = []
    row_off = [0]
    if dump:
        _tot = sum(len(x) for x in lines)
        TP = np.zeros((_tot, 5), dtype=np.float32)
        BP = np.zeros((_tot, 2), dtype=np.float32)
        VA = np.zeros(_tot, dtype=bool)
    with open(outp, "w", encoding="utf-8", newline="\n") as fo:
        for c0 in range(0, len(lines), 200):
            grp = lines[c0:c0 + 200]
            flat = []
            offs = []
            for ln in grp:
                offs.append(len(flat))
                flat.extend(list(ln))
            for c1 in range(0, len(flat), CHUNK):
                pass
            tp, bp, valid = punct_decide.char_probs_dual(
                model, tok, flat, max_len=256, stride=224, batch=24)
            if dump:
                _o = row_off[-1]
                TP[_o:_o + len(flat)] = tp
                BP[_o:_o + len(flat)] = bp
                VA[_o:_o + len(flat)] = valid
                CHAR.extend(flat)
            for li, ln in enumerate(grp):
                base = offs[li]
                chars = list(ln)
                cells, _n = GT.cells_of(GT.strip_punct(ln))
                cands, meta = GT.candidates_text(ln, min_verse_len=1)
                cand_han = set()
                for ci in cands:
                    hi = GT.to_han_index(cells, ci)
                    if hi >= 0:
                        cand_han.add(hi)
                buf = []
                for i, ch in enumerate(chars):
                    gi = base + i
                    if i in cand_han and valid[gi] and bp[gi, 1] >= a.th_cand:
                        pmax = float(tp[gi, 1:].max())
                        cls = LAB[int(tp[gi, 1:].argmax()) + 1]
                        buf.append(ch)
                        buf.append(cls)
                        n_cut += 1
                        pc[cls] += 1
                        if pmax < a.type_floor:
                            n_flag += 1
                    else:
                        buf.append(ch)
                fo.write("".join(buf) + "\n")
                row_off.append(row_off[-1] + len(chars))
            if (c0 // 200) % 10 == 0:
                print("  %d/%d 段  断句 %d" % (c0, len(lines), n_cut), flush=True)
    if dump:
        np.savez_compressed(dump, tp=TP, bp=BP, valid=VA,
                            chars=np.array("".join(CHAR)),
                            row_off=np.array(row_off, dtype=np.int64))
        print("  概率已落盘：%s" % dump)
    rep = {"n_lines": len(lines), "n_cuts": n_cut,
           "cuts_per_line": n_cut / max(1, len(lines)),
           "punct_dist": {k: "%d(%.2f%%)" % (v, 100.0 * v / max(1, n_cut))
                          for k, v in pc.most_common()},
           "flagged": n_flag, "flag_pct": 100.0 * n_flag / max(1, n_cut),
           "out": outp, "th_cand": a.th_cand, "model": a.model}
    json.dump(rep, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("断句 %d（每段 %.2f）｜标点 %s｜待核 %d（%.2f%%）"
          % (n_cut, n_cut / max(1, len(lines)), rep["punct_dist"], n_flag, rep["flag_pct"]))
    print("  -> %s" % outp)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols-dir", default=os.path.join(BASE, "work", "lhm_v98_vols"))
    ap.add_argument("--files", default="v*.txt")
    ap.add_argument("--cache-dir", default=os.path.join(BASE, "work", "e60_cache"))
    ap.add_argument("--model", default="punct_bert_p10.pt")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit-lines", type=int, default=0)
    # ★ E-60 定案（开发集 v001-v039 + 隔离验证集 v040-v079 双集一致）：
    #   mode = grid（格律硬约束全局生效；**适用域分流被证伪**）
    #   th_cand = 0.10（两集平台区 0.03~0.10；>0.15 单调下降）
    #   th_free = 0.80（仅候选位为空的行走此路径）
    ap.add_argument("--mode", choices=["grid", "free", "auto"], default="grid")
    ap.add_argument("--grid-conf", type=float, default=0.5)
    ap.add_argument("--th-cand", type=float, default=0.10)
    ap.add_argument("--th-free", type=float, default=0.8)
    ap.add_argument("--type-floor", type=float, default=0.4)
    ap.add_argument("--sweep", action="store_true", help="离线扫描（不需要模型）")
    ap.add_argument("--no-cache-build", action="store_true", help="只用已有缓存，不跑模型")
    ap.add_argument("--out-jsonl", default=None)
    ap.add_argument("--dump-probs", default=None,
                    help="把模型概率落盘到该 npz（供离线扫描策略）")
    ap.add_argument("--out-verses", default=None,
                    help="《再生缘》同构 schema 的标注集输出目录（verses/couplets/report）")
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "e60_v98_punct_cands.json"))
    ap.add_argument("--text", default=None,
                    help="通用模式：对任意纯文本（每行一段）做「格律候选 + 模型」标点"
                         "（用于《天雨花》等非 1998 底稿）")
    a = ap.parse_args()

    if a.text:
        return run_text_mode(a)

    files = sorted(glob.glob(os.path.join(a.vols_dir, a.files)))
    if not files:
        print("★ 没有匹配到卷文件：%s" % a.files)
        return 2

    if not a.no_cache_build:
        el = build_cache(files, a.cache_dir, a.model, a.threads, a.limit_lines)
        print("缓存完成（%.0fs）" % el, flush=True)

    cache = load_cache(a.cache_dir, files)
    if not cache:
        print("★ 缓存为空：%s" % a.cache_dir)
        return 2
    n_chars = sum(len(c[1]) for c in cache)
    n_lines = sum(len(c[5]) for c in cache)
    print("缓存：%d 卷 / %d 行 / %d 字\n" % (len(cache), n_lines, n_chars))

    if a.sweep:
        rows = []
        print("===== 扫描 1：模式 × 适用域阈值 θ =====")
        print("  %-6s %-6s %8s %8s %8s | %8s %8s | %8s %8s" %
              ("mode", "θ", "F1", "P", "R", "verseF1", "proseF1", "typeAcc", "flag%"))
        for mode in ("grid", "free", "auto"):
            thetas = (0.0,) if mode != "auto" else (
                0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
            for th in thetas:
                r = evaluate(cache, mode=mode, grid_conf=th, th_cand=a.th_cand,
                             th_free=a.th_free, type_floor=a.type_floor)
                v = r["by_domain"].get("verse", {})
                pz = r["by_domain"].get("prose", {})
                print("  %-6s %-6.2f %8.4f %8.4f %8.4f | %8.4f %8.4f | %8.4f %8.2f" %
                      (mode, th, r["overall"]["F1"], r["overall"]["P"], r["overall"]["R"],
                       v.get("F1", -1), pz.get("F1", -1), r["type_acc"],
                       100.0 * r["flagged"] / max(1, n_lines)))
                rows.append({"mode": mode, "theta": th, "F1": r["overall"]["F1"],
                             "verseF1": v.get("F1", -1), "proseF1": pz.get("F1", -1),
                             "type_acc": r["type_acc"], "route": r["route"]})
        print("\n===== 扫描 2：断句阈值（θ=最优）=====")
        print("  %-8s %-8s %8s %8s %8s" % ("th_cand", "th_free", "F1", "verseF1", "proseF1"))
        for tc in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
            for tf in (0.5, 0.6, 0.7, 0.8):
                r = evaluate(cache, mode="auto", grid_conf=0.5, th_cand=tc,
                             th_free=tf, type_floor=a.type_floor)
                v = r["by_domain"].get("verse", {})
                pz = r["by_domain"].get("prose", {})
                print("  %-8.2f %-8.2f %8.4f %8.4f %8.4f" %
                      (tc, tf, r["overall"]["F1"], v.get("F1", -1), pz.get("F1", -1)))
                rows.append({"th_cand": tc, "th_free": tf, "F1": r["overall"]["F1"],
                             "verseF1": v.get("F1", -1), "proseF1": pz.get("F1", -1)})
        json.dump(rows, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("\n  -> %s" % a.report)
        return 0

    if a.out_verses:
        rep_v = write_verses(cache, a.out_verses, mode=a.mode, grid_conf=a.grid_conf,
                             th_cand=a.th_cand, th_free=a.th_free, type_floor=a.type_floor)
        print("  标注集 -> %s（韵句 %d / 联 %d / 行 %d / 待核 %d）"
              % (a.out_verses, rep_v["verses"], rep_v["couplets"],
                 rep_v["lines"], rep_v["flagged"]))

    r = evaluate(cache, mode=a.mode, grid_conf=a.grid_conf, th_cand=a.th_cand,
                 th_free=a.th_free, type_floor=a.type_floor)
    o = r["overall"]
    print("===== E-60 评测（%d 卷 / %d 行 / %d 字）=====" % (len(cache), n_lines, n_chars))
    print("  参数：mode=%s θ=%.2f th_cand=%.2f th_free=%.2f type_floor=%.2f"
          % (a.mode, a.grid_conf, a.th_cand, a.th_free, a.type_floor))
    print("  路由：%s" % r["route"])
    print("  句界：P %.4f  R %.4f  F1 %.4f  (TP %d / FP %d / FN %d)"
          % (o["P"], o["R"], o["F1"], o["TP"], o["FP"], o["FN"]))
    print("  类型准确率：%.4f" % r["type_acc"])
    for dom, d in r["by_domain"].items():
        print("  【%s】行 %d  P %.4f R %.4f F1 %.4f  类型 %.4f (n=%d)"
              % (dom, d["lines"], d["P"], d["R"], d["F1"], d["type_acc"], d["n_type"]))
    print("  待核标记：%d (%.2f%%)" % (r["flagged"], 100.0 * r["flagged"] / max(1, n_lines)))

    if a.out_jsonl:
        with open(a.out_jsonl, "w", encoding="utf-8") as f:
            for vol, chars, tp, bp, valid, spans in cache:
                for sp in spans:
                    s0, s1 = sp["s0"], sp["s1"]
                    m = "grid" if (a.mode == "grid" or
                                   (a.mode == "auto" and sp["gconf"] >= a.grid_conf)) else "free"
                    cand = set(sp["cand"])
                    pred = []
                    for i in range(s1 - s0):
                        gi = s0 + i
                        if not valid[gi]:
                            continue
                        if m == "grid":
                            if i not in cand or bp[gi, 1] < a.th_cand:
                                continue
                        else:
                            if bp[gi, 1] < a.th_free:
                                continue
                        pred.append([i, ["NONE", "，", "。", "？", "！"][int(tp[gi, 1:].argmax()) + 1]])
                    f.write(json.dumps({"vol": vol, "chars": chars[s0:s1],
                                        "gconf": round(sp["gconf"], 4), "mode": m,
                                        "pred": pred}, ensure_ascii=False) + "\n")
        print("  标注集 -> %s" % a.out_jsonl)

    r2 = dict(r)
    r2.pop("len_pred", None)
    r2.pop("len_true", None)
    r2["n_lines"] = n_lines
    r2["n_chars"] = n_chars
    json.dump(r2, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  -> %s" % a.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
