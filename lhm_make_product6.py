# -*- coding: utf-8 -*-
"""《榴花梦》机械校订本生成器 v6（LCS 口径 + 校记按证据强度分层）。

相对 v5 的改动
--------------
① **对齐口径统一为 LCS**（`lhm_sim2.sim_block_shift` → `sim_block_lcs`）：
   v5 用的旧「位置对计数」不是二部匹配（一个行字符可对上多个同字韵句位），
   v5b 的「位置带」修法又因带内不保序而被证伪。
   LCS 同时满足三条：保序、不重复计数、容错句中丢字。
   实测四口径在正常册上对齐结果一致率 99~100%，
   但 LCS 报出的相似度**不再虚高** —— 这直接决定校记异文条目的真伪。
   v5 的重定位用 `multiset_score`（不保序），与 DP 判据不一致，
   实测造成 10,602 行整体右移 +1 的系统性错配；v6 统一后只剩 36 处候选。

② **校记按证据强度分层**（v5 的 828,601 条字差 ≈ OCR 讹字率，不是异文率）：
   人工抽检 26 例单字替换 → 24 例为 OCR 讹字、2 例疑为真异文
   ⇒ **字符级差异中约 92% 是 OCR 讹字**。
   故 v6 不再把全部字差当异文罗列，而是分档 + 给足上下文 + 另存全量差异表。

③ **册77 倒序册在单调化中豁免**（v5 未豁免 → 正确匹配行被删光）。

校记分七段（顺序与实际写入一致）：
  【零】体例与可信度声明（人工抽检结论、字形口径、正文与底本的关系）
  【一】异文·单字替换·强锚定（conf≥0.85、首字合、前后各≥2 字精确匹配）
  【二】异文·多字差异（多为丢字错位，只给统计与抽样）
  【三】残字（誊印多出之字，≥2 字连续者）
  【四】补行（1998 有、誊印整列漏检 —— 用 1998 补入正文）
  【五】底本存异（誊印未对齐行，照录备核）
  【六】待核（对齐置信度不足，未入校记）
  【七】版本（装订错序、册内倒序等版本学发现 + 内容序册序实测）
  【附】串列拆分记录
另存：`榴花梦-全量差異表.tsv`（机器可读，逐条全量差异，简体口径）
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


def diff_ctx(pairs, a, b):
    """单字替换时，返回差异位前后**连续精确匹配**的字数 (pre, suf)。

    「强锚定」= 差异位前后各 ≥2 字逐位精确匹配 ⇒
    该对齐几乎不可能是错位，差异是真的发生在这个字上。
    """
    diff_idx = [i for i, (ia, ib) in enumerate(pairs) if a[ia] != b[ib]]
    if len(diff_idx) != 1:
        return None
    i = diff_idx[0]
    pre = 0
    j = i - 1
    while j >= 0:
        ia, ib = pairs[j]
        if ia != pairs[j + 1][0] - 1 or ib != pairs[j + 1][1] - 1:
            break
        if a[ia] != b[ib]:
            break
        pre += 1
        j -= 1
    suf = 0
    j = i + 1
    while j < len(pairs):
        ia, ib = pairs[j]
        if ia != pairs[j - 1][0] + 1 or ib != pairs[j - 1][1] + 1:
            break
        if a[ia] != b[ib]:
            break
        suf += 1
        j += 1
    return pre, suf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(ALIGN_DIR, "line_map12mr.npz"))
    ap.add_argument("--anchor", default=os.path.join(ALIGN_DIR, "vol_anchor8.json"),
                    help="册级先验（用于识别装订错序等版本学问题）")
    ap.add_argument("--out-txt", default=os.path.join(OUTDIR, "榴花梦-校訂本.txt"))
    ap.add_argument("--out-log", default=os.path.join(OUTDIR, "榴花梦-校記.txt"))
    ap.add_argument("--out-aux", default=os.path.join(OUTDIR, "榴花梦-附冊校勘.txt"))
    ap.add_argument("--out-diff", default=os.path.join(OUTDIR, "榴花梦-全量差異表.tsv"),
                    help="全量差异表（机器可读，逐条列出所有对齐对的字差）")
    ap.add_argument("--use-model", type=int, default=1)
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_product6_report.json"))
    ap.add_argument("--max-log", type=int, default=200000, help="校记每段最多条数")
    ap.add_argument("--conf-log", type=float, default=0.60,
                    help="校记异文的**最低行相似度**：低于此值的对齐对视为不可信，"
                         "其异文不入校记（避免把对齐误差记成异文）")
    ap.add_argument("--conf-high", type=float, default=0.85,
                    help="【一】高可信异文的行相似度门槛")
    ap.add_argument("--ctx", type=int, default=2,
                    help="【一】强锚定要求差异位前后各 ≥N 字**逐位精确匹配**")
    ap.add_argument("--sample", type=int, default=200,
                    help="只给统计不逐条罗列的各段，抽样多少条")
    ap.add_argument("--need-head", type=int, default=1,
                    help="1 = 校记异文还要求「首字相同或形近」（双条件准入）；"
                         "0 = 只看相似度")
    ap.add_argument("--split", default=os.path.join(ALIGN_DIR, "split_map.npz"),
                    help="长行（串列）切分表 —— 由 lhm_split_longrows.py 生成。"
                         "切分只**补充异文证据**，不改动底本正文。")
    ap.add_argument("--use-split", type=int, default=1,
                    help="0 = 关闭长行切分（用于 A/B 对照）")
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
    #  ★ **显示用**的誊印行：统一繁体化。
    #    比对基准仍是**简体**（rsimp：誊印 OCR 多为繁体、1998 为简体，
    #    不归一会产生大量假异文）；但校记是给人读的，
    #    OCR 偶尔输出的简体字（「军」「门」「细」）是**OCR 伪影**而非版本异文，
    #    若照录会让读者把「軍门 vs 軍門」误判为异文
    #    ⇒ 正／誊两侧一律按繁体渲染，差异字形与两侧一致。
    rdisp = ["".join(_s2t.convert(c) for c in h) for h in rhan]
    #  ★ 校记**显示用**的誊侧文本：切分行改用**首段**（该韵句的精确对应）。
    #    原因：切分行的 `wrong` 里的字位是**段内相对索引**，
    #    若仍显示整行原文，读者按「第 N 字」去整行里找会对不上位置。
    rdisp_show = list(rdisp)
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

    # ---------------- 长行（串列）切分 ----------------
    #  `build_codes` 用 `list(s)[:7]` 把誊印行截到 7 字 ⇒ 11~22 字的长行
    #  只有前 7 字进了比较 ⇒ 第 2、3 个韵句的异文**全部丢失**。
    #  切分表（`lhm_split_longrows.py`）把长行按**内容反推**的边界拆成多段，
    #  每段对应一个韵句。
    #
    #  ★★★ 设计铁律：切分**只补充异文证据**，**绝不改动底本正文** ——
    #     正文恒取 1998 底本（`verse_line` 只读 `vtexts`），
    #     所以「正文逐行恒等于底本」这条硬保证依然成立。
    #     切分段只进校记【一】【二】与全量差异表。
    seg_info = {}        # (ri, seg_idx) -> {v, pairs, miss, wrong, extra, conf}
    seg_of_v = {}        # v -> (ri, seg_idx)  切分段认领的韵句
    seg0_info = {}       # ri -> 首段（第 0 段）的比对结果，**替代整行比对**
    split_rows = set()   # 被切分器成功切开的行
    n_split_rows = 0
    if a.use_split and a.split and os.path.exists(a.split):
        sz = np.load(a.split)
        s_ri = sz["spl_ri"].astype(np.int64)
        s_off = sz["spl_off"].astype(np.int64)
        s_v = sz["spl_v"].astype(np.int64)
        # 按行分组
        by_row = collections.OrderedDict()
        for k in range(len(s_ri)):
            by_row.setdefault(int(s_ri[k]), []).append(k)
        for ri, ks in by_row.items():
            ks.sort(key=lambda k: s_off[k][0])
            n_split_rows += 1
            split_rows.add(ri)
            row_len = len(rhan[ri])
            for si, k in enumerate(ks):
                i0, i1 = int(s_off[k][0]), int(s_off[k][1])
                #  ★ 末段延伸到行尾：切分器允许行尾余字 ≤ MIN_TAIL，
                #    这些余字属于末段韵句（不是下一韵句），并入本段才能
                #    既不丢字、又不把它们误算成整行的残字。
                if si == len(ks) - 1 and i1 < row_len:
                    i1 = row_len
                vv = int(s_v[k])
                seg_txt = rhan[ri][i0:i1]
                if not seg_txt or vv >= n_v:
                    continue
                pairs, miss, wrong, extra = align_chars(seg_txt, vtexts[vv])
                #  ★ conf 按**本段**重算（不用切分器的 s_conf）——
                #    末段延长后分母变了，必须同步。
                cf = len(pairs) / max(1.0, float(min(len(seg_txt), len(vtexts[vv]))))
                sd = {
                    "v": vv, "seg": (i0, i1), "txt": seg_txt,
                    "pairs": pairs, "miss": miss, "wrong": wrong, "extra": extra,
                    "conf": float(cf),
                    "lcs": int(sz["spl_lcs"][k]),
                }
                if si == 0:
                    #  首段 = 原对齐表认领的那个韵句。
                    #  ★ 整行比对会把**相邻韵句的字**误算成残字并压低 conf
                    #    （实测 conf 中位 0.857 → 1.000、残字中位 6 → 0），
                    #    故首段结果**替代**整行比对（统计与校记层面）。
                    seg0_info[ri] = sd
                    rdisp_show[ri] = _s2t.convert(seg_txt)
                else:
                    seg_info[(ri, si)] = sd
                    # 只登记**非首段**的韵句：首段是原行已认领的韵句，
                    # 由 info[ri]/seg0_info 负责，避免重复计。
                    if vv not in seg_of_v and v2row[vv] < 0:
                        seg_of_v[vv] = (ri, si)
        print("  长行切分：%d 行被切，%d 段（首段 %d 替代整行比对），新增认领韵句 %d"
              % (n_split_rows, len(seg_info) + len(seg0_info), len(seg0_info),
                 len(seg_of_v)), flush=True)
    else:
        print("  长行切分：关闭", flush=True)

    # ---------------- 残字归位 ----------------
    # 誊印行 >7 字 = 一行挤两个韵句 → 尾部余字应属于下一韵句的头部。
    overlay = {}          # 韵句 -> {位置: 字}
    frag_log = []
    for ri, d0 in info.items():
        #  ★ 切分行跳过残字归位：切分器已按内容反推出**韵句边界**，
        #    旧逻辑会把整行尾部余字当成「下一韵句的头部」搬走，
        #    与切分结果冲突。切分的首段/末段已自带精确边界。
        if ri in split_rows:
            continue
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
        #  ★ 比对必须用**简体** frag：`attach()` 逐位比较 `frag[ia]==target[ib]`，
        #    而 target 是 1998 的**简体**韵句 ⇒ frag 也必须是简体（rhan）。
        #    若误用繁体（rdisp），匹配全失 ⇒ 残字归位失效
        #    （实测：完全一致 98,011→97,231、残字 158,706→186,883）。
        #    繁体只用于**日志显示**（frag_log / 校记）。
        if trail:
            cand = v + 1
            if cand < n_v and v2row[cand] < 0:
                frag = "".join(rhan[ri][ia] for ia in trail)
                hits, nh = attach(frag, vtexts[cand])
                if nh >= 2 and nh >= 0.4 * len(frag):
                    overlay.setdefault(cand, {}).update(hits)
                    frag_log.append((ri, cand, _s2t.convert(frag),
                                     "尾字归下一韵句", nh))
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
                frag_log.append((ri, cand, _s2t.convert(frag),
                                 "首字归前一韵句", nh))
                d0["extra"] = mid + trail
                continue
        if mid:
            frag_log.append((ri, -1, "".join(rdisp[ri][ia] for ia in mid),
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
    ins_log = []
    wrong_log = []
    extra_log = []
    miss_log = []
    orphan_log = []
    lowconf_log = []
    high_log = []        # 【一】单字替换·强锚定·高置信
    mid_log = []         # 单字替换但锚定弱
    multi_log = []       # 多字差异
    diff_rows = []       # 全量差异表（机器可读）
    split_log = []       # 长行切分记录（校记【附】串列段）

    def verse_line(v):
        """韵句正文文本（繁体 + 1998 标点）。

        ★ **正文严格等于底本**（1998 韵句繁体化）。
        `overlay` 来自残字归位，而 `attach` 只收录**逐字精确匹配**的位
        （`frag[ia] == target[ib]`）⇒ overlay 里的字与底本字本就是同一个字，
        回填是**数学上的空操作**。
        但若不统一做繁简转换，誊印 OCR 的**简体**字会混进繁体正文
        （实测 V958「隱」被写成「隐」）⇒ 这里对 overlay 字同样走 `_s2t`，
        使正文逐行恒等于「1998 韵句 → s2t → 加标点」。
        """
        ov = overlay.get(v, {})
        t = vtexts[v]
        s = "".join(_s2t.convert(ov.get(i, t[i])) for i in range(len(t)))
        return s + vpuncts[v]

    # ---------------- 册归属：行 → 册号 ----------------
    #  ★ `pages` 是**页级**条目（29,436 条），不是册级（180 册）。
    #    旧版把页当册建表、按页插册首标记；因同一册的页在物理序上连续，
    #    侥幸只插出 180 个头。但正文改为**内容序**重建后页序被打散，
    #    若仍按页插头会插出 2.9 万个乱序页头 ⇒ 必须先聚合到**册**。
    RE_VOLNUM = re.compile(r"^(\d{1,3})_")
    vol_name = {}                    # 册号 → 展示名
    vol_of_row = np.full(M, -1, dtype=np.int32)
    for pi, pg in enumerate(pages):
        if pg.get("aux"):
            # 附册：照录进「附冊校勘」，不进正文
            aux_lines.append("【%s】" % pg["f"].replace("_RapidOCRver_", "").replace(".txt", ""))
            for t, k in zip(pg["u"], pg["k"]):
                if k == "t" and t.strip():
                    aux_lines.append(t.strip())
            continue
        m = RE_VOLNUM.match(pg["f"])
        if not m:
            continue
        vn = int(m.group(1))
        vol_name.setdefault(vn, pg["f"].replace("_RapidOCRver_", "").replace(".txt", ""))
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            ri = rowidx.get((pi, li))
            if ri is not None:
                vol_of_row[ri] = vn

    # ---------------- 韵句 → 认领它的册 ----------------
    #  ★ 正文必须按**内容顺序（韵句号升序）**重建，不能沿用「页 → 行」的物理序。
    #    原因：影印本册66/册67 **装订错序**、册77 **册内倒序**，
    #    物理序下韵句号会**倒退**，若沿用物理序输出，`pending_v` 会被重置，
    #    导致韵句**重复输出**（旧版 688,476 行 > 684,792 韵句，多出 3,684 行）
    #    且底本文字被写错（曾把「第百三十五卷」写成「第百三十一卷」）。
    owner = np.full(n_v, -1, dtype=np.int32)
    for v in range(n_v):
        ri = int(v2row[v])
        if ri >= 0 and ri < M:
            owner[v] = vol_of_row[ri]

    # ---------------- 册首标记的归位 ----------------
    #  内容序下 owner 会抖动两种：
    #   ① **结构性回跳** —— 誊印 66/67 装订颠倒 ⇒ 册065→册067→册066→册068
    #      （实测回跳段 V250,185..254,157，长 3,973 韵句，是真结构，须如实呈现）
    #   ② **对齐渗漏** —— 册77/册78 边界处个别誊印行匹配到邻册韵句
    #      （实测仅 4 个短游程、合计 47 韵句，是噪声）
    #  故：先切游程（未认领韵句沿用当前册，不切段），
    #      再把长度 < MIN_RUN 的短游程并入前一段（不单独插册首标记）。
    MIN_RUN = 50
    runs = []
    cur, start = None, 0
    for v in range(n_v):
        o = int(owner[v])
        if o < 0:
            continue                      # 未认领（OCR 整列漏检）：沿用当前册
        if o != cur:
            if cur is not None:
                runs.append([start, v - 1, cur])
            cur, start = o, v
    if cur is not None:
        runs.append([start, n_v - 1, cur])
    n_runs_raw = len(runs)
    kept = []
    for r in runs:
        L = r[1] - r[0] + 1
        if L < MIN_RUN and kept:
            kept[-1][1] = r[1]         # 短游程并入前一段
        else:
            kept.append(r)
    hvol = np.full(n_v, -1, dtype=np.int32)
    for r in kept:
        hvol[r[0]:r[1] + 1] = r[2]
    n_head_vol = len(kept)

    # 册序回跳（真结构）检测：内容序下册号倒退处
    vol_back = []
    prev_vn = None
    for a_, b_, vn in kept:
        if prev_vn is not None and vn < prev_vn:
            vol_back.append((prev_vn, vn, a_, b_))
        prev_vn = vn

    lines.append("")
    lines.append("【體例】《榴花梦》校订本")
    lines.append("  正文底本：1998 影印排印本（简体原书，转繁体输出，标点依原书）")
    lines.append("  参校本：誊印影印本 %d 册（OCR，仅提供异文与残字证据）"
                 % len(vol_name))
    lines.append("  卷次顺序：按**内容顺序**（1998 韵句号升序）编排；")
    lines.append("            册首标记【…】标示该段内容在**誊印本**中的册次，")
    lines.append("            便于对照参校本；")
    lines.append("            誊印本第66冊与第67冊因**装订错序**，在正文中先后颠倒；")
    lines.append("            第77冊为**册内倒序**，其内容已按阅读顺序归位。详见校记【七】。")

    cur_vol = -1
    n_head_emitted = 0
    head_vols = []
    for v in range(n_v):
        o = int(hvol[v])
        if o >= 0 and o != cur_vol:
            cur_vol = o
            n_head_emitted += 1
            head_vols.append(o)
            lines.append("")
            lines.append("【%s】" % vol_name[o])
        lines.append(verse_line(v))
        stat["正文韵句"] += 1
        ri = int(v2row[v])
        if ri < 0:
            stat["补行"] += 1
            ins_log.append((v, verse_line(v)))
            continue
        stat["已认领"] += 1
        d0 = info.get(ri)
        #  ★ 切分行：用**首段**比对结果替代整行比对。
        #    整行（11~22 字）比对会把相邻韵句的字误算成残字并压低 conf；
        #    首段是该韵句的精确对应 ⇒ conf 中位 0.857→1.000、残字中位 6→0。
        #    正文仍取 1998 底本，不受影响。
        A_row = rhan[ri]
        if ri in seg0_info:
            d0 = seg0_info[ri]
            A_row = d0["txt"]
        if d0:
            conf = float(vconf[ri]) if ri < len(vconf) else 0.0
            if ri in seg0_info:
                conf = float(d0["conf"])
            ok_conf = (conf >= a.conf_log)
            if a.need_head:
                ok_conf = ok_conf and head_ok(A_row, vtexts[v])
            if not d0["wrong"] and not d0["extra"]:
                stat["完全一致"] += 1
            if d0["wrong"]:
                stat["异文字数"] += len(d0["wrong"])
                nw = len(d0["wrong"])
                A, B = A_row, vtexts[v]
                # ---- 分档：单字替换 / 多字差异 ----
                if nw == 1:
                    cx = diff_ctx(d0["pairs"], A, B)
                    pre, suf = cx if cx else (0, 0)
                    strong = (pre >= a.ctx and suf >= a.ctx)
                    stat["单字替换"] += 1
                    if strong:
                        stat["单字替换·强锚定"] += 1
                    else:
                        stat["单字替换·弱锚定"] += 1
                    #  ★ rec 里带**誊侧显示文本**：字位索引的口径随来源而变
                    #    （整行索引 / 首段内索引 / 非首段内索引），
                    #    显示端若一律用 rdisp_show[ri] 会错位。
                    rec = (ri, v, d0["wrong"][0], conf, pre, suf,
                           rdisp_show[ri])
                    diff_rows.append(("单字替换", ri, v, conf, pre, suf,
                                      d0["wrong"][0][2], d0["wrong"][0][3],
                                      A, B))
                    if ok_conf and strong and conf >= a.conf_high:
                        high_log.append(rec)
                    elif ok_conf:
                        mid_log.append(rec)
                    else:
                        lowconf_log.append((ri, v, d0["wrong"], conf))
                else:
                    stat["多字差异"] += 1
                    diff_rows.append(("多字差异", ri, v, conf, 0, 0,
                                      "".join(w[2] for w in d0["wrong"]),
                                      "".join(w[3] for w in d0["wrong"]),
                                      A, B))
                    if ok_conf:
                        multi_log.append((ri, v, d0["wrong"], conf,
                                           rdisp_show[ri]))
                    else:
                        lowconf_log.append((ri, v, d0["wrong"], conf))
            if d0["extra"]:
                stat["残字"] += len(d0["extra"])
                if len(d0["extra"]) >= 2:
                    stat["残字·≥2字"] += 1
                if ok_conf:
                    extra_log.append((ri, v,
                                      "".join(rdisp_show[ri][ia] for ia in d0["extra"])))
                else:
                    lowconf_log.append((ri, v,
                                         "".join(rdisp_show[ri][ia] for ia in d0["extra"]),
                                         conf))
            if d0["miss"]:
                stat["缺字"] += len(d0["miss"])
                miss_log.append((ri, v, d0["miss"]))

    # ---------------- 长行切分段：补充异文证据 ----------------
    #  ★ 只进校记与差异表，**不改底本正文**。
    #  首段（si=0）是原行已认领的韵句，已由 info[ri] 处理 ⇒ 这里只取 si≥1。
    #  这些韵句此前是「补行」（誊印整列漏检）⇒ 它们的异文此前**完全丢失**。
    n_seg_ver = 0
    for (ri, si), sd in seg_info.items():
        if si == 0:
            continue
        v = sd["v"]
        if v2row[v] >= 0:
            # 该韵句已被别的行认领 ⇒ 不重复计（切分器已保证不冲突，此处兜底）
            continue
        n_seg_ver += 1
        stat["切分认领韵句"] += 1
        A, B = sd["txt"], vtexts[v]
        conf = sd["conf"]
        ok_conf = (conf >= a.conf_log)
        if a.need_head:
            ok_conf = ok_conf and head_ok(A, B)
        if not sd["wrong"] and not sd["extra"]:
            stat["切分·完全一致"] += 1
        if sd["wrong"]:
            stat["切分·异文字数"] += len(sd["wrong"])
            nw = len(sd["wrong"])
            if nw == 1:
                cx = diff_ctx(sd["pairs"], A, B)
                pre, suf = cx if cx else (0, 0)
                strong = (pre >= a.ctx and suf >= a.ctx)
                stat["切分·单字替换"] += 1
                if strong:
                    stat["切分·单字替换·强锚定"] += 1
                else:
                    stat["切分·单字替换·弱锚定"] += 1
                rec = (ri, v, sd["wrong"][0], conf, pre, suf,
                       _s2t.convert(sd["txt"]))
                diff_rows.append(("切分·单字替换", ri, v, conf, pre, suf,
                                  sd["wrong"][0][2], sd["wrong"][0][3], A, B))
                if ok_conf and strong and conf >= a.conf_high:
                    high_log.append(rec)
                elif ok_conf:
                    mid_log.append(rec)
                else:
                    lowconf_log.append((ri, v, sd["wrong"], conf))
            else:
                stat["切分·多字差异"] += 1
                diff_rows.append(("切分·多字差异", ri, v, conf, 0, 0,
                                  "".join(w[2] for w in sd["wrong"]),
                                  "".join(w[3] for w in sd["wrong"]), A, B))
                if ok_conf:
                    multi_log.append((ri, v, sd["wrong"], conf,
                                       _s2t.convert(sd["txt"])))
                else:
                    lowconf_log.append((ri, v, sd["wrong"], conf))
        if sd["extra"]:
            stat["切分·残字"] += len(sd["extra"])
            if ok_conf:
                extra_log.append((ri, v,
                                  "".join(_s2t.convert(sd["txt"][ia]) for ia in sd["extra"])))
        if sd["miss"]:
            stat["切分·缺字"] += len(sd["miss"])
            miss_log.append((ri, v, sd["miss"]))
        # 切分记录（供校记【附】串列段）
        split_log.append((ri, si, v, sd["seg"], A, B, conf, sd["lcs"]))
    if seg_info:
        print("  切分段补充异文：%d 个韵句（此前均为补行，异文全丢）" % n_seg_ver,
              flush=True)

    # 未对齐行：照录进校记附录（不混入正文）
    for pi, pg in enumerate(pages):
        if pg.get("aux"):
            continue
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            ri = rowidx.get((pi, li))
            if ri is None:
                continue
            if int(row2v[ri]) >= 0:
                continue
            h = rdisp[ri]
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
        f.write("《榴花梦》机械校订校记（卷结构先验 + 实测锚点 + LCS 口径 v6）\n")
        f.write("底本：1998 影印排印本（正文完整可靠，含标点）\n")
        f.write("参校：誊印影印本（OCR，繁体；仅作异文证据，不作底本）\n")
        f.write("理由：誊印 OCR 实测丢字 22%，行长 <7 字者占 49.5%，\n")
        f.write("      且缺字位置散布于行内（非错切），不可作底本；\n")
        f.write("      故以 1998 为正文底本，誊印异文入校记。\n")
        f.write("方法：卷结构先验（1998 侧 360 个精确卷界 + 174/180 册实测锚点）\n")
        f.write("      → 册级先验窗口级联 DP 行级对齐（LCS 相似度）\n")
        f.write("      → 内容顺序全局单调化（册77 倒序册豁免）→ 局部重定位（LCS 判据）\n")
        f.write("      → 字符级比对（Needleman-Wunsch）；\n")
        f.write("      串列（>7 字行）尾部余字归还相邻韵句；\n")
        f.write("      长行按**内容反推**的边界切分（切点非固定 7 字），\n")
        f.write("      切出的第 2、3 韵句补入校记（**底本正文一字未改**）。\n")
        f.write("切分说明：\n")
        f.write("  誊印本偶有「一行挤两个韵句」（串列）。原先按固定 7 字截断，\n")
        f.write("  只取前 7 字 ⇒ 后半韵句的异文**全部丢失**。\n")
        f.write("  现按内容反推边界切分，**首段对应原对齐行所认领的韵句**，\n")
        f.write("  第 2、3 段对应其后韵句。切分只补异文证据，\n")
        f.write("  **底本正文一字未改**（见质检 ③c 逐行恒等校验）。\n")
        f.write("  长行韵句的异文以**首段**比对为准（整行比对会把相邻韵句的字\n")
        f.write("  误算成残字并压低相似度：实测中位 0.857→1.000、残字中位 6→0）。\n")
        f.write("统计：%s\n\n" % json.dumps(dict(stat), ensure_ascii=False))

        # ---------------- 【零】体例与可信度 ----------------
        f.write("【零】体例与可信度声明\n")
        f.write("  本校记是**机器初校**结果，不是定稿。判读时请注意：\n")
        f.write("  ① 誊印本为 OCR 产出，实测丢字 22%、讹字密集；\n")
        f.write("  ② 已对齐的 %d 对中，**完全一致** %d 对（%.1f%%）、"
                "单字替换 %d 对（%.1f%%）、多字差异 %d 对（%.1f%%）。\n"
                % (stat["已认领"], stat["完全一致"],
                   100.0 * stat["完全一致"] / max(1, stat["已认领"]),
                   stat["单字替换"], 100.0 * stat["单字替换"] / max(1, stat["已认领"]),
                   stat["多字差异"], 100.0 * stat["多字差异"] / max(1, stat["已认领"])))
        f.write("  ③ **人工抽检结论**（`diag_lhm_yiwen.py`，随机抽 26 例单字替换）：\n")
        f.write("     24 例为 OCR 讹字（如「武候/武侯」「李宫/本宫」「自知/自智」），\n")
        f.write("     仅 2 例疑为真异文（「纵他远过/纵他远遁」"
                "「外殿披书的午凉/外殿披书纳午凉」）。\n")
        f.write("     ⇒ **字符级差异中约 92% 是 OCR 讹字，不是版本异文**。\n")
        f.write("     故本记不把全部字差当异文罗列，而按证据强度分层（见【一】~【七】），\n")
        f.write("     全量差异另存 `%s`（机器可读，逐条全量）。\n"
                % os.path.basename(a.out_diff))
        f.write("  ④ 本记「V」编号 = 1998 排印本韵句的全局序号（0 起）。\n")
        f.write("  ⑤ **字形口径**：本记正／誊两侧一律按**繁体**渲染（誊印 OCR 偶尔输出\n")
        f.write("     的简体字属 OCR 伪影，不作版本异文）；全量差异表 `%s` 保持\n"
                % os.path.basename(a.out_diff))
        f.write("     **简体**（与比对口径完全一致，供机器处理）。\n")
        f.write("  ⑥ **正文与底本的关系**：校订本正文**逐行恒等于** 1998 排印本韵句\n")
        f.write("     （繁体化 + 原书标点），底本零污染；誊印本只提供异文证据，\n")
        f.write("     一律入本记，不写回正文。\n")
        f.write("  ⑦ **卷次编排**：正文按**内容顺序**（1998 韵句号升序）编排，\n")
        f.write("     册首标记【…】标示该段内容在誊印本中的册次。\n\n")

        # ---------------- 【一】高可信异文 ----------------
        f.write("【一】异文·单字替换·强锚定（机器初校候选，共 %d 条）\n"
                % len(high_log))
        f.write("    准入三条件：① 行相似度 ≥ %.2f；② 首字相同或形近；\n"
                % a.conf_high)
        f.write("      ③ 差异位前后各 ≥%d 字**逐位精确匹配**（⇒ 该对齐不是错位）。\n"
                % a.ctx)
        f.write("    每条给出正／誊全文与差异位，便于快速扫读。\n")
        f.write("  ★「相似度」= **对角对齐覆盖率** = 两串按位置对应上的字数 ÷ 短串字数，\n")
        f.write("    它衡量的是「这一行是否真的对应这个韵句」（**位置对应**是否成立），\n")
        f.write("    **不是**「有多少字相同」⇒ **相似度 1.00 也可能含异文**。\n")
        f.write("    异文的真伪由上面的第 ③ 条独立判定（差异位前后逐位精确匹配）。\n")
        for ri, v, w, conf, pre, suf, rtxt in high_log[:a.max_log]:
            f.write("  V%-7d (相似度 %.2f) 正「%s」／誊「%s」  第 %d 字：誊「%s」作「%s」\n"
                    % (v, conf, _s2t.convert(vtexts[v]), rtxt, w[1],
                       _s2t.convert(w[2]), _s2t.convert(w[3])))
        if len(high_log) > a.max_log:
            f.write("  …… 余 %d 条略\n" % (len(high_log) - a.max_log))

        # ---------------- 【二】多字差异 ----------------
        f.write("\n【二】异文·多字差异（≥2 字不同，共 %d 对）\n" % len(multi_log))
        f.write("    多字差异绝大多数来自 OCR 丢字与行内错位，**不是版本异文**；\n")
        f.write("    故只列统计与前 %d 例，全量见差异表。\n" % a.sample)
        for ri, v, ws, conf, rtxt in multi_log[:a.sample]:
            f.write("  V%-7d (相似度 %.2f) 正「%s」／誊「%s」\n"
                    % (v, conf, _s2t.convert(vtexts[v]), rtxt))
        if len(multi_log) > a.sample:
            f.write("  …… 余 %d 对见差异表\n" % (len(multi_log) - a.sample))

        # ---------------- 【三】残字 ----------------
        f.write("\n【三】残字（誊印多出之字，多为串列）共 %d 处\n" % stat["残字"])
        f.write("    其中连续 ≥2 字者 %d 处（单字残渣多为串列拆分噪声，不逐条列）。\n"
                % stat["残字·≥2字"])
        shown_extra = [e for e in extra_log if len(e[2]) >= 2]
        for ri, v, ex in shown_extra[:a.max_log]:
            f.write("  V%-7d 誊印多「%s」\n"
                    % (v, ex))
        if len(shown_extra) > a.max_log:
            f.write("  …… 余 %d 处略\n" % (len(shown_extra) - a.max_log))

        # ---------------- 【四】补行/脱文 ----------------
        f.write("\n【四】补行（1998 有、誊印整列漏检，已补入正文）共 %d 行\n"
                % stat["补行"])
        f.write("    该量即誊印本 OCR 的**整列漏检率**：占 1998 韵句总数的 %.1f%%。\n"
                % (100.0 * stat["补行"] / max(1, n_v)))
        f.write("    正文已据 1998 补齐，此处只列前 %d 例。\n" % a.sample)
        for v, s in ins_log[:a.sample]:
            f.write("  V%-7d %s\n" % (v, s))
        if len(ins_log) > a.sample:
            f.write("  …… 余 %d 行略\n" % (len(ins_log) - a.sample))

        # ---------------- 【五】底本存异 ----------------
        f.write("\n【五】底本存异（誊印未对齐行，照录备核）共 %d 行\n"
                % stat["未对齐行"])
        for (fn, p, li, h) in orphan_log[:a.sample]:
            f.write("  %s·第%s页·第%d行：%s\n"
                    % (fn.replace("_RapidOCRver_", "").replace(".txt", ""), p, li, h))
        if len(orphan_log) > a.sample:
            f.write("  …… 余 %d 行略（全量见附件）\n" % (len(orphan_log) - a.sample))

        # ---------------- 【六】待核 ----------------
        f.write("\n【六】待核（对齐置信度不足，未入校记）共 %d 处\n"
                % len(lowconf_log))
        f.write("    行相似度 < %.2f，可能是对齐误差而非真正的异文，留待人工核校。\n"
                % a.conf_log)
        for ri, v, ws, conf in lowconf_log[:a.sample]:
            #  ws 三种形态：tuple 列表（异文）/ 已渲染字符串（残字）/ 索引列表
            if ws and isinstance(ws[0], tuple):
                txt = "".join(_s2t.convert(w[2]) for w in ws)
                ref = "".join(_s2t.convert(w[3]) for w in ws)
            elif isinstance(ws, str):
                txt, ref = ws, ""
            else:
                txt = "".join(rdisp_show[ri][ia] for ia in ws)
                ref = ""
            f.write("  V%-7d (相似度 %.2f) 誊印「%s」%s\n"
                    % (v, conf, txt, ("→ 正本作「%s」" % ref) if ref else ""))
        if len(lowconf_log) > a.sample:
            f.write("  …… 余 %d 处见差异表\n" % (len(lowconf_log) - a.sample))

        # ---------------- 【七】版本（装订错序等版本学发现） ----------------
        trans = []
        try:
            an = json.load(open(a.anchor, encoding="utf-8"))
            for fn, inf in an.items():
                if inf.get("transposed"):
                    trans.append((inf.get("vol"), fn, inf))
        except Exception as e:
            f.write("  （读取册级先验失败：%r）\n" % (e,))
        f.write("\n【七】版本（装订错序等版本学发现）\n")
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
            f.write("      实测（独立暴力 argmax，V270,000..V305,000 全域搜索）：\n")
            f.write("        行 243,944「千方百计进皇宫」↔ V290,094（1.000）\n")
            f.write("        行 244,204「孤今要去更衣服」↔ V289,725（1.000）\n")
            f.write("        行 244,855「服恒魁预料真」↔ V289,078（1.000）\n")
            f.write("      行号递增而韵句号递减 ⇒ 倒序属实；\n")
            f.write("      本校正文依 1998 排印本，誊印参校内容已按**内容顺序**归位。\n")

        # 正文重建后的册序实测（内容序 vs 物理序）
        f.write("\n  ★ 正文按**内容顺序**（1998 韵句号升序）重建后的册序实测：\n")
        f.write("    册首标记 %d 个（原始游程 %d 段，其中 %d 段短游程并入前段）\n"
                % (n_head_emitted, n_runs_raw, n_runs_raw - n_head_vol))
        dup = [vn for vn in set(head_vols) if head_vols.count(vn) > 1]
        f.write("    重复插头的册：%s\n"
                % ("无" if not dup else
                   ", ".join("册%03d×%d" % (vn, head_vols.count(vn)) for vn in sorted(dup))))
        if vol_back:
            for (pv, nv, a_, b_) in vol_back:
                f.write("    - 册%03d → 册%03d（V%d..V%d，长 %d 韵句）："
                        "**装订错序** —— 内容顺序与物理装帧相反，"
                        "故正文中此二册先后颠倒。\n"
                        % (pv, nv, a_, b_, b_ - a_ + 1))
        else:
            f.write("    未检出册序回跳。\n")
        f.write("    短游程（<50 韵句）判为**对齐渗漏**而非装帧问题，"
                "已并入前段、不单列册首标记。\n")

        # ---------------- 【附】串列拆分记录 ----------------
        f.write("\n【附】串列拆分记录 共 %d 处\n" % len(frag_log))
        f.write("    誊印本「一行挤两个韵句」时，尾部余字归还相邻韵句的记录。\n")
        for ri, v, frag, kind, nh in frag_log[:20000]:
            f.write("  行%-7d -> V%-7d %s：%s（贴上 %d 字）\n"
                    % (ri, v, kind, frag, nh))
        if len(frag_log) > 20000:
            f.write("  …… 余 %d 处略\n" % (len(frag_log) - 20000))

        # ---------------- 【附二】长行切分明细 ----------------
        if split_log:
            f.write("\n【附二】长行（串列）切分明细 共 %d 段\n" % len(split_log))
            f.write("    誊印本「一行挤多个韵句」，按**内容反推**的边界切开，\n")
            f.write("    每段对应一个韵句。切点非固定 7 字（实测 30 个样本，最优切点仅 7 个落在 7 字处）。\n")
            f.write("    ★ 切分**只补充异文证据**，底本正文一字未改。\n")
            for (ri, si, v, seg, A, B, cf, lc) in split_log[:20000]:
                f.write("  行%-7d 段%d [%2d:%2d] -> V%-7d LCS=%d conf=%.2f\n"
                        % (ri, si, seg[0], seg[1], v, lc, cf))
                f.write("        誊「%s」／正「%s」\n"
                        % (_s2t.convert(A), _s2t.convert(B)))
            if len(split_log) > 20000:
                f.write("  …… 余 %d 段略\n" % (len(split_log) - 20000))

    # ---------------- 全量差异表（机器可读） ----------------
    if a.out_diff:
        os.makedirs(os.path.dirname(a.out_diff), exist_ok=True)
        with open(a.out_diff, "w", encoding="utf-8") as f:
            f.write("类型\tV号\t行号\t相似度\t前锚定\t后锚定\t誊印字\t正文字\t誊印行\t正文字行\n")
            for kind, ri, v, conf, pre, suf, ca, cb, A, B in diff_rows:
                f.write("%s\t%d\t%d\t%.3f\t%d\t%d\t%s\t%s\t%s\t%s\n"
                        % (kind, v, ri, conf, pre, suf, ca, cb, A, B))
        print("  全量差异表：%s（%d 行）" % (a.out_diff, len(diff_rows)))

    print("\n输出：\n  %s\n  %s\n  %s" % (a.out_txt, a.out_log, a.out_aux))
    print("统计：%s" % json.dumps(dict(stat), ensure_ascii=False))
    print("用时 %.0fs" % (time.time() - t0))
    stat["册首标记"] = n_head_emitted
    stat["原始游程"] = n_runs_raw
    stat["册数"] = len(vol_name)
    stat["册序回跳"] = len(vol_back)
    json.dump(dict(stat), open(a.report, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
