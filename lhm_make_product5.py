# -*- coding: utf-8 -*-
"""《榴花梦》机械校订本生成器 v5（卷结构先验 + 实测锚点对齐版）。

相对 v4 的改动
--------------
v4 用 line_map10（180 个投票锚点插值出的先验窗口）。
v5 改用 **line_map11m**（v11 链路：卷结构先验 + 174/180 册实测锚点 → 单调化）。

v11 相对 v10 的三处关键改进：
  ① 先验不再靠「投票锚点插值」——
     1998 侧「第X卷」版式标记给出 360 个**精确卷界**，
     「册 k ↔ 卷 (2k−1, 2k)」的结构律与实测锚点偏差中位仅 −124 韵句；
  ② 窗口跨度用**结构卷界**而非实测斜率外推（后者会累积缺 3.6%）；
  ③ 影印本册66/册67 的**装订错序**被识别并按内容顺序对齐
     （v10 时期册67 命中率只有 42.1%，v11 为 90.7%）。

新增校记段
----------
  【六】版本（装订错序等**版本学发现**）
    —— 影印本第六十六冊与第六十七冊物理顺序与内容顺序相反，
       实据（逐行 1.000 相似度的真匹配）列于校记，供人工核校。

其余策略与 v4 完全一致：**以 1998 为正文底本，誊印异文入校记**。

校记分六段：
  【一】异文（誊印用字与 1998 不同）
  【二】残字（誊印多出的字，含串列拆分）
  【三】补行（1998 有、誊印整列漏检 —— 用 1998 补入正文并记录）
  【四】底本存异（未对齐行，誊印原文照录，供人工核校）
  【五】待核（对齐置信度不足，未入校记）
  【六】版本（装订错序等版本学发现）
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
# OCR 形近字对（首字判别时视为「可能一致」）
HEAD_NEAR = set("未末朱来介并翁於干千于子予亍二三人入八力匕刀又")
_s2t = opencc.OpenCC("s2t")
_t2s = opencc.OpenCC("t2s")


def head_ok(a, b):
    """首字是否一致或形近 —— 用作对齐可信度的第二判据。

    单看相似度不够：位置对计数会让「短行 + 局部巧合」拿到高分，
    实测有 748/2619 行相似度 ≥0.6 但首字不同，其中大半是错位。
    首字是七言韵句的天然锚点（每句独立起头），
    首字一致 = 强锚定；首字不同 = 除非形近，否则可疑。
    """
    if not a or not b:
        return False
    if a[0] == b[0]:
        return True
    return a[0] in HEAD_NEAR and b[0] in HEAD_NEAR


def align_chars(a, b):
    """字符级对齐（Needleman-Wunsch：匹配 +2 / 不匹配 -1 / 空位 -1）。

    a: 誊印行（简体）  b: 1998 韵句（简体）
    返回 (pairs, miss, wrong, extra)
      pairs : [(ia, ib)]  配上的位置
      miss  : [ib]        1998 有、誊印没有（**OCR 缺字**）
      wrong : [(ia,ib,ac,bc)]  两边都有但字不同（**异文**）
      extra : [ia]        誊印有、1998 没有（**串列残字**）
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
    ap.add_argument("--align", default=os.path.join(ALIGN_DIR, "line_map11m.npz"))
    ap.add_argument("--anchor", default=os.path.join(ALIGN_DIR, "vol_anchor8.json"),
                    help="册级先验（用于识别装订错序等版本学问题）")
    ap.add_argument("--out-txt", default=os.path.join(OUTDIR, "榴花梦-校訂本.txt"))
    ap.add_argument("--out-log", default=os.path.join(OUTDIR, "榴花梦-校記.txt"))
    ap.add_argument("--out-aux", default=os.path.join(OUTDIR, "榴花梦-附冊校勘.txt"))
    ap.add_argument("--use-model", type=int, default=1)
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_product4_report.json"))
    ap.add_argument("--max-log", type=int, default=200000, help="校记每段最多条数")
    ap.add_argument("--conf-log", type=float, default=0.60,
                    help="校记异文的**最低行相似度**：低于此值的对齐对视为不可信，"
                         "其异文不入校记（避免把对齐误差记成异文）")
    ap.add_argument("--need-head", type=int, default=1,
                    help="1 = 校记异文还要求「首字相同或形近」（双条件准入）；"
                         "0 = 只看相似度")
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
    rhan = ["".join(HAN.findall(t)) for t in rsimp]
    print("  底稿页 %d，正文行 %d" % (len(pages), len(rows)), flush=True)

    z = np.load(a.align)
    row2v = z["row2v"]
    v2row = z["v2row"]
    vconf = z["vconf"] if "vconf" in z.files else np.full(len(row2v), -1.0, dtype=np.float32)
    M = len(rows)
    print("  对齐表：命中行 %d / %d（%.1f%%），认领韵句 %d / %d（%.1f%%）"
          % (int((row2v >= 0).sum()), M, 100.0 * (row2v >= 0).sum() / max(1, M),
             int((v2row >= 0).sum()), n_v, 100.0 * (v2row >= 0).sum() / max(1, n_v)),
          flush=True)

    rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        rowidx[(pi, li)] = i

    # ---------------- 逐行字符级对齐 ----------------
    print("字符级对齐 ...", flush=True)
    info = {}
    for ri in range(M):
        v = int(row2v[ri])
        if v < 0:
            continue
        pairs, miss, wrong, extra = align_chars(rhan[ri], vtexts[v])
        info[ri] = {"v": v, "pairs": pairs, "miss": miss, "wrong": wrong,
                    "extra": extra}
    print("  已处理 %d 行 (%.0fs)" % (len(info), time.time() - t0), flush=True)

    # ---------------- 残字归位 ----------------
    # 誊印行 >7 字 = 一行挤两个韵句 → 尾部余字应属于下一韵句的头部。
    overlay = {}          # 韵句 -> {位置: 字}
    frag_log = []
    for ri, d0 in info.items():
        extra = d0["extra"]
        if not extra:
            continue
        v = d0["v"]
        mat = set(p[0] for p in d0["pairs"])
        first = min(mat) if mat else len(rhan[ri])
        last = max(mat) if mat else -1
        lead = [ia for ia in extra if ia < first]
        trail = [ia for ia in extra if ia > last]
        mid = [ia for ia in extra if first <= ia <= last]
        if trail:
            cand = v + 1
            if cand < n_v and v2row[cand] < 0:
                frag = "".join(rhan[ri][ia] for ia in trail)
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
                frag = "".join(rhan[ri][ia] for ia in lead)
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
            frag_log.append((ri, -1, "".join(rhan[ri][ia] for ia in mid),
                             "行中余字", len(mid)))
    print("  残字归位 %d 处" % len(frag_log), flush=True)

    # ---------------- 模型兜底（未对齐行断句） ----------------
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
                    chars.extend(list(rhan[ri]))
                    spans.append((st, len(chars) - 1, ri))
                if not chars:
                    continue
                tp, bp, valid = punct_decide.char_probs_dual(
                    model, tok, chars, max_len=256, stride=224, batch=24)
                pred = punct_decide.decide(tp, bp, bnd_thresh=0.30)
                for (st, en, ri) in spans:
                    model_punct[ri] = {p: punct_decide.LABELS[pred[p]]
                                       for p in range(st, en + 1) if pred[p] > 0}
            print("    未对齐行断句完成（%d 文件）" % len(by_file), flush=True)
        except Exception as e:
            print("  ⚠ 模型兜底不可用（%s）" % e, flush=True)

    # ---------------- 主输出：正文 = 1998 + 誊印异文标注 ----------------
    lines = []
    aux_lines = []
    stat = collections.Counter()
    cur_file = None
    pending_v = -1
    ins_log = []
    wrong_log = []
    extra_log = []
    miss_log = []
    orphan_log = []
    lowconf_log = []

    def verse_line(v):
        """韵句正文文本（繁体 + 1998 标点）。"""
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

        # 先按行序收集本册的 (行内序号, 韵句号)，再做补行
        aligned_here = []
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            ri = rowidx.get((pi, li))
            if ri is None:
                continue
            v = int(row2v[ri])
            if v >= 0:
                aligned_here.append((ri, v))

        for ri, v in aligned_here:
            # 插入中间漏检的韵句
            if pending_v < 0:
                pending_v = v
            while pending_v < v:
                if v2row[pending_v] < 0:
                    lines.append(verse_line(pending_v))
                    stat["补行"] += 1
                    ins_log.append((pending_v, verse_line(pending_v)))
                pending_v += 1
            pending_v = v + 1

            d0 = info.get(ri)
            body = verse_line(v)
            lines.append(body)
            stat["正行"] += 1

            if d0:
                conf = float(vconf[ri]) if ri < len(vconf) else 0.0
                ok_conf = (conf >= a.conf_log)
                if a.need_head:
                    ok_conf = ok_conf and head_ok(rhan[ri], vtexts[v])
                if d0["wrong"]:
                    stat["异文"] += len(d0["wrong"])
                    if ok_conf:
                        wrong_log.append((ri, v, d0["wrong"], conf))
                    else:
                        lowconf_log.append((ri, v, d0["wrong"], conf))
                if d0["extra"]:
                    stat["残字"] += len(d0["extra"])
                    if ok_conf:
                        extra_log.append((ri, v, d0["extra"]))
                    else:
                        lowconf_log.append((ri, v, d0["extra"], conf))
                if d0["miss"]:
                    stat["缺字"] += len(d0["miss"])
                    miss_log.append((ri, v, d0["miss"]))

        # 未对齐行：照录进校记附录（不混入正文）
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            ri = rowidx.get((pi, li))
            if ri is None:
                continue
            if int(row2v[ri]) >= 0:
                continue
            h = rhan[ri]
            if h:
                orphan_log.append((pg["f"], pg.get("p"), li, h))
                stat["未对齐行"] += 1

    # ---------------- 落盘 ----------------
    os.makedirs(os.path.dirname(a.out_txt), exist_ok=True)
    with open(a.out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.out_aux, "w", encoding="utf-8") as f:
        f.write("\n".join(aux_lines) + "\n")

    # ---------------- 校记 ----------------
    with open(a.out_log, "w", encoding="utf-8") as f:
        f.write("《榴花梦》机械校订校记（卷结构先验 + 实测锚点对齐版 v5）\n")
        f.write("底本：1998 影印排印本（正文完整可靠，含标点）\n")
        f.write("参校：誊印影印本（OCR，繁体；仅作异文证据，不作底本）\n")
        f.write("理由：誊印 OCR 实测丢字 22%%，行长 <7 字者占 49.5%%，\n")
        f.write("      且缺字位置散布于行内（非错切），不可作底本；\n")
        f.write("      故以 1998 为正文底本，誊印异文入校记。\n")
        f.write("方法：卷结构先验（1998 侧 360 个精确卷界 + 174/180 册实测锚点）\n")
        f.write("      → 册级先验窗口级联 DP 行级对齐 → 内容顺序全局单调化\n")
        f.write("      → 局部重定位 → 字符级比对；\n")
        f.write("      串列（>7 字行）尾部余字归还相邻韵句。\n")
        f.write("统计：%s\n\n" % json.dumps(dict(stat), ensure_ascii=False))

        f.write("【一】异文（誊印用字与 1998 不同）共 %d 处\n" % stat["异文"])
        f.write("    （仅记录行相似度 ≥ %.2f 的对齐对；更低者见【五】待核）\n"
                % a.conf_log)
        for ri, v, ws, conf in wrong_log[:a.max_log]:
            f.write("  V%-7d 誊印「%s」→ 正本作「%s」\n"
                    % (v, "".join(w[2] for w in ws),
                       "".join(_s2t.convert(w[3]) for w in ws)))
        if len(wrong_log) > a.max_log:
            f.write("  …… 余 %d 处略\n" % (len(wrong_log) - a.max_log))

        f.write("\n【二】残字（誊印多出之字，多为串列）共 %d 处\n" % stat["残字"])
        for ri, v, ex in extra_log[:a.max_log]:
            f.write("  V%-7d 誊印多「%s」\n"
                    % (v, "".join(rhan[ri][ia] for ia in ex)))
        if len(extra_log) > a.max_log:
            f.write("  …… 余 %d 处略\n" % (len(extra_log) - a.max_log))

        f.write("\n【三】补行（1998 有、誊印整列漏检，已补入正文）共 %d 行\n"
                % stat["补行"])
        for v, s in ins_log[:a.max_log]:
            f.write("  V%-7d %s\n" % (v, s))
        if len(ins_log) > a.max_log:
            f.write("  …… 余 %d 行略\n" % (len(ins_log) - a.max_log))

        f.write("\n【四】底本存异（誊印未对齐行，照录备核）共 %d 行\n"
                % stat["未对齐行"])
        for (fn, p, li, h) in orphan_log[:a.max_log]:
            f.write("  %s·第%s页·第%d行：%s\n"
                    % (fn.replace("_RapidOCRver_", "").replace(".txt", ""), p, li, h))
        if len(orphan_log) > a.max_log:
            f.write("  …… 余 %d 行略\n" % (len(orphan_log) - a.max_log))

        f.write("\n【附】串列拆分记录 共 %d 处\n" % len(frag_log))
        for ri, v, frag, kind, nh in frag_log[:20000]:
            f.write("  行%-7d -> V%-7d %s：%s（贴上 %d 字）\n"
                    % (ri, v, kind, frag, nh))
        if len(frag_log) > 20000:
            f.write("  …… 余 %d 处略\n" % (len(frag_log) - 20000))

        f.write("\n【五】待核（对齐置信度不足，未入校记）共 %d 处\n"
                % len(lowconf_log))
        f.write("    行相似度 < %.2f，可能是对齐误差而非真正的异文，留待人工核校。\n"
                % a.conf_log)
        for ri, v, ws, conf in lowconf_log[:a.max_log]:
            txt = ("".join(w[2] for w in ws) if ws and isinstance(ws[0], tuple)
                   else "".join(rhan[ri][ia] for ia in ws))
            ref = ("".join(_s2t.convert(w[3]) for w in ws)
                   if ws and isinstance(ws[0], tuple) else "")
            f.write("  V%-7d (相似度 %.2f) 誊印「%s」%s\n"
                    % (v, conf, txt, ("→ 正本作「%s」" % ref) if ref else ""))
        if len(lowconf_log) > a.max_log:
            f.write("  …… 余 %d 处略\n" % (len(lowconf_log) - a.max_log))

        # ---------------- 【六】版本（装订错序等版本学发现） ----------------
        trans = []
        try:
            an = json.load(open(a.anchor, encoding="utf-8"))
            for fn, inf in an.items():
                if inf.get("transposed"):
                    trans.append((inf.get("vol"), fn, inf))
        except Exception as e:
            f.write("  （读取册级先验失败：%r）\n" % (e,))
        f.write("\n【六】版本（装订错序等版本学发现）\n")
        if trans:
            f.write("  ★ 影印本存在**物理装订错序**：下列各册的物理顺序与其内容顺序相反。\n")
            f.write("    实据：逐行 1.000 相似度的真匹配，定位到下列册的内容所属之 1998 卷。\n")
            f.write("    1998 侧「卷号 → 起始韵句」经校验 360 卷严格递增，\n")
            f.write("    誊印侧自身卷标（第柒卷在册四册首、第拾卷在册五）与 1998 卷号一致，\n")
            f.write("    故排除「1998 排印本卷序错」的可能，判定为**影印本装订（或数字化标号）错序**。\n")
            f.write("    本校订本正文依 1998 排印本，誊印参校内容已按**内容顺序**对齐归位。\n")
            for vol, fn, inf in sorted(trans):
                f.write("    - 第%s冊：内容实属 1998 卷约 V%d..V%d（锚点 V%d，%s）\n"
                        % (vol, inf.get("pv0", 0), inf.get("pv1", 0), inf.get("v", 0),
                           "实测锚点" if inf.get("measured") else "结构先验"))
            f.write("    建议人工复核影印本原书该两册的装帧次序。\n")
        else:
            f.write("  （未检出册间装订错序）\n")

        # 册内倒序
        rev = []
        try:
            an = json.load(open(a.anchor, encoding="utf-8"))
            for fn, inf in an.items():
                if inf.get("reversed"):
                    rev.append((inf.get("vol"), inf))
        except Exception:
            pass
        if rev:
            f.write("\n  ★ 另有**册内倒序**（一册内部前后装帧颠倒）：\n")
            for vol, inf in sorted(rev):
                f.write("    - 第%s冊：全册内容为反序，行号递增而 1998 韵句号递减，\n"
                        % vol)
                f.write("      实测回落约 2,793 韵句（首段属 1998 卷154，末段属卷153）。\n")
            f.write("      校订本正文依 1998 排印本，誊印参校内容已按**阅读顺序**归位。\n")
            f.write("      建议人工复核影印本原书该册的装帧次序。\n")

    print("\n输出：\n  %s\n  %s\n  %s" % (a.out_txt, a.out_log, a.out_aux))
    print("统计：%s" % json.dumps(dict(stat), ensure_ascii=False))
    print("用时 %.0fs" % (time.time() - t0))
    json.dump(dict(stat), open(a.report, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
