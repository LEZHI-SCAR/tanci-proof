# -*- coding: utf-8 -*-
"""E-71：《再造天》双源对校 —— 道光本成品(脊) × 石印绘图本新OCR(参校)。

与《天雨花》双源管线（build_tyh_dual2）同构，但针对本对的三点修正：
1. **双侧都是噪声 OCR**（全量 4-gram 命中仅 3.5%，道光本讹字率更高）
   ⇒ 锚链用「双侧唯一 4-gram + LIS」（E-71 探针实测 LIS 5,968/6,181=96.5%）；
2. **道光本正文无可靠回目标记** ⇒ 分节用交付成品的 8 个文件标记；
3. **校记定位**：两源皆 OCR、无权威侧 ⇒ 条目一律「异文候选」；
   ★ E-71 对齐诊断：道光本成品存在**大段 OCR 乱码区**（其侧不可读），
   这些区域无锚点、difflib 亦不可靠 ⇒ 计入 mis/unm，不产异文条目，
   分节行给出可靠覆盖率（cov/size）。

计账纪律：cov/mis/unm 三项互斥，加锚 4 字后总和恰等于全书字数（有 assert）。

输出
----
- D:\\文稿夹\\新书\\再造天-校記（雙源對校）.txt
- work/zzt_dual_yiwen_detail.tsv
- logs/zzt_dual_report.json
"""
import bisect
import difflib
import json
import os
import re
import sys
from collections import Counter

HAN = re.compile(r"[\u4e00-\u9fff]")
DG = r"D:\文稿夹\新书\再造天-機械校對版.txt"
SH = r"D:\Program Files\WorkBuddy\bshtmp\work\zt_sh_text_plain.txt"
OUT = r"D:\文稿夹\新书\再造天-校記（雙源對校）.txt"
TSV = r"D:\Program Files\WorkBuddy\bshtmp\work\zzt_dual_yiwen_detail.tsv"
RPT = r"D:\Program Files\WorkBuddy\bshtmp\logs\zzt_dual_report.json"

GAP_MAX = 1500          # 锚间空隙超过此值 ⇒ 不做块内对齐，记缺口
ERRRUN_MAX = 12         # replace 块最长连续不等段超过此值 ⇒ 错位区
SEC_RE = re.compile(r"^第[一二三四五六七八九十]+回至第[一二三四五六七八九十]+回\s*$")


def han_stream(p):
    return "".join(HAN.findall(open(p, encoding="utf-8").read()))


def unique4(s):
    c = Counter(s[i:i + 4] for i in range(len(s) - 3))
    return {g: i for i in range(len(s) - 3) for g in [s[i:i + 4]] if c[g] == 1}


def lis(pairs):
    """严格递增 LIS（patience）。★ E-71 教训：append 路径 prev 必须接
    tail_idx[p-1]，写成 -1 会使链重建永远断在第二个元素——本探针曾因此
    误判「全书乱序」，O(n^2) DP 复核=5968 才纠出。"""
    pairs = sorted(pairs)
    tails, idxs, prev = [], [], []
    for k, (a, b) in enumerate(pairs):
        p = bisect.bisect_left(tails, b)
        if p == len(tails):
            tails.append(b)
            prev.append(idxs[p - 1] if p > 0 else -1)
            idxs.append(k)
        else:
            tails[p] = b
            prev.append(idxs[p - 1] if p > 0 else -1)
            idxs[p] = k
    out, k = [], (idxs[-1] if idxs else -1)
    while k != -1:
        out.append(pairs[k])
        k = prev[k]
    return out[::-1]


def longest_unequal_run(a, b):
    """块内最长连续不等段（纪律 #6：判错位用这个，不用整体相同率）。"""
    best = cur = 0
    for x, y in zip(a, b):
        if x != y:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main():
    dg_lines = [l.rstrip("\n") for l in open(DG, encoding="utf-8")]
    sec_lines = [i for i, l in enumerate(dg_lines) if SEC_RE.match(l.strip())]
    sec_names = [dg_lines[i].strip() for i in sec_lines]
    dg = han_stream(DG)
    sh = han_stream(SH)
    line_han = [len(HAN.findall(l)) for l in dg_lines]
    pref = [0]
    for n in line_han:
        pref.append(pref[-1] + n)
    sec_off = [pref[i] for i in sec_lines] + [len(dg)]
    n_sec = len(sec_lines)

    def sec_of(pos):
        return min(n_sec - 1, bisect.bisect_right(sec_off, pos) - 1)

    print("道光本 %d 字（%d 分节）| 绘图本 %d 字" % (len(dg), n_sec, len(sh)))

    # ---- 锚链 ----
    u_dg, u_sh = unique4(dg), unique4(sh)
    both = set(u_dg) & set(u_sh)
    chain = lis([(u_dg[g], u_sh[g]) for g in both])
    print("锚链 %d / 候选 %d（%.1f%%）" % (len(chain), len(both),
                                          100.0 * len(chain) / max(1, len(both))))

    # ---- 计账容器（三项互斥）----
    sec_cov = [0] * n_sec
    sec_mis = [0] * n_sec
    sec_unm = [0] * n_sec
    sec_sub = [0] * n_sec
    sec_smi = [0] * n_sec
    sec_sex = [0] * n_sec

    def cov_add(pos, n):
        sec_cov[sec_of(pos)] += n

    def mis_add(pos, n):
        sec_mis[sec_of(pos)] += n

    def unm_add(pos, n):
        sec_unm[sec_of(pos)] += n

    entries = []
    misalign = unmapped = 0
    sh_excess = 0            # 石印侧多出（无道光对应）的大段字数——报告用，不进 dg 预算
    gaps_big = 0
    cov = 0

    # 锚点本身：按区间并集计（相邻锚 a 间距 <4 时 4-gram 重叠，不能每锚死记 4）
    for k, (a, b) in enumerate(chain):
        n = min(4, chain[k + 1][0] - a) if k + 1 < len(chain) else 4
        cov_add(a, n)
        cov += n

    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        if a2 <= a1:
            continue
        if a2 - a1 <= 4 and b2 - b1 <= 4:
            continue
        sd = dg[a1 + 4:a2]
        ss = sh[b1 + 4:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            gaps_big += 1
            n = a2 - (a1 + 4)              # ★ 按 dg 侧跨度计账（预算是道光字数）
            unmapped += n
            unm_add(a1 + 4, n)
            if len(ss) > len(sd):
                sh_excess += len(ss) - len(sd)
            continue
        sm = difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            bd = sd[i1:i2]
            bs = ss[j1:j2]
            pos = a1 + 4 + i1
            if tag == "equal":
                cov_add(pos, len(bd))
                cov += len(bd)
            elif tag == "replace":
                L = longest_unequal_run(bd, bs) if len(bd) == len(bs) else 999
                if L > ERRRUN_MAX or (len(bd) != len(bs) and
                                      min(len(bd), len(bs)) > 6):
                    misalign += i2 - i1            # ★ dg 侧跨度
                    mis_add(pos, i2 - i1)
                    if len(bs) > len(bd):
                        sh_excess += len(bs) - len(bd)
                    continue
                m = min(len(bd), len(bs))
                for t in range(m):
                    if bd[t] != bs[t]:
                        entries.append((sec_of(pos + t), "sub", pos + t,
                                        bd[t], bs[t],
                                        sd[max(0, i1 + t - 4):i1 + t + 5]))
                for t in range(m, len(bs)):
                    entries.append((sec_of(pos), "sh_extra", pos,
                                    "", bs[t], sd[max(0, i1 - 4):i1 + 5]))
                for t in range(m, len(bd)):
                    entries.append((sec_of(pos + t), "dg_extra", pos + t,
                                    bd[t], "", sd[max(0, i1 + t - 4):i1 + t + 5]))
                cov_add(pos, m)
                cov += m
            elif tag == "delete":                       # 绘图本缺
                if len(bd) <= 6:
                    for t, ch in enumerate(bd):
                        entries.append((sec_of(pos + t), "sh_missing", pos + t,
                                        ch, "", sd[max(0, i1 + t - 4):i1 + t + 5]))
                    cov_add(pos, len(bd))
                    cov += len(bd)
                else:
                    misalign += len(bd)
                    mis_add(pos, len(bd))
            elif tag == "insert":                       # 绘图本多
                if len(bs) <= 6:
                    for t, ch in enumerate(bs):
                        entries.append((sec_of(pos), "sh_extra", pos,
                                        "", ch, sd[max(0, i1 - 4):i1 + 5]))
                    sh_excess += len(bs)               # ★ sh 多字不占 dg 预算
                else:
                    sh_excess += len(bs)               # dg 侧无跨度，不进预算
    head = chain[0][0] if chain else 0
    tail = len(dg) - (chain[-1][0] + 4) if chain else len(dg)
    unmapped += head + tail
    unm_add(0, head)
    unm_add(len(dg) - tail, tail)

    # ---- 账目自检 ----
    total_acc = sum(sec_cov) + sum(sec_mis) + sum(sec_unm)
    assert total_acc == len(dg), "计账失衡 %d != %d" % (total_acc, len(dg))
    assert cov == sum(sec_cov), "cov 总分不一致"

    # ---- 分节统计 ----
    for sec, kind, *_ in entries:
        if kind == "sub":
            sec_sub[sec] += 1
        elif kind == "sh_missing":
            sec_smi[sec] += 1
        else:
            sec_sex[sec] += 1

    # ---- 写明细 TSV ----
    os.makedirs(os.path.dirname(TSV), exist_ok=True)
    with open(TSV, "w", encoding="utf-8", newline="\n") as f:
        f.write("分节\t类型\t道光本位置\t道光字\t石印字\t上下文(道光侧)\n")
        for sec, kind, pos, dc, sc, ctx in entries:
            f.write("%s\t%s\t%d\t%s\t%s\t%s\n"
                    % (sec_names[sec], kind, pos, dc, sc, ctx))

    # ---- 写校记 ----
    L = ["《再造天》双源对校 · 异文候选汇总（道光刻本成品 ←→ 石印绘图本）",
         "=" * 62,
         "口径：正文 = 道光本成品（再造天-機械校對版.txt，一字未动）；",
         "      参校 = 石印绘图本新 OCR（E-68 管线，183,124 字）。",
         "★ 定位：两源皆 OCR、无权威侧 ⇒ 本清单为「异文候选」，",
         "　　供引用者回核原件；错位区（对齐不可靠段）不入本清单。",
         "★ 重要：道光本成品存在**大段 OCR 乱码区**（E-71 对齐诊断实测，",
         "　　其侧文字不可读），这些区域无法产生异文条目，只能计入",
         "　　「错位/缺口」。分节行标出可靠覆盖率（可靠对齐字数/节字数），",
         "　　覆盖率低的分节，本清单仅具索引价值，引用须回核绘图本或原图。",
         "锚链：双侧唯一 4-gram + LIS = %d 点（候选的 %.1f%%）" % (len(chain),
            100.0 * len(chain) / max(1, len(both))),
         "可靠对齐 %d 字（%.1f%%）｜错位 %d 字（%.1f%%）｜缺口 %d 字（%.1f%%）"
         % (cov, 100.0 * cov / max(1, len(dg)),
            misalign, 100.0 * misalign / max(1, len(dg)),
            unmapped, 100.0 * unmapped / max(1, len(dg))),
         "差异合计 %d 条（异文 %d／石本缺字 %d／石本多字 %d）"
         % (len(entries), sum(sec_sub), sum(sec_smi), sum(sec_sex)),
         "逐条明细见 work/zzt_dual_yiwen_detail.tsv",
         "=" * 62, ""]
    for i in range(n_sec):
        st_size = sec_off[i + 1] - sec_off[i]
        L.append("【%s】　节 %d 字｜可靠覆盖 %.1f%%（错位 %.1f%%／缺口 %.1f%%）"
                 "｜差异 %d 条（异文 %d／石本缺 %d／石本多 %d）"
                 % (sec_names[i], st_size,
                    100.0 * sec_cov[i] / max(1, st_size),
                    100.0 * sec_mis[i] / max(1, st_size),
                    100.0 * sec_unm[i] / max(1, st_size),
                    sec_sub[i] + sec_smi[i] + sec_sex[i],
                    sec_sub[i], sec_smi[i], sec_sex[i]))
        for sec, kind, pos, dc, sc, ctx in entries:
            if sec != i:
                continue
            if kind == "sub":
                L.append("    异文：石「%s」正「%s」　…%s…" % (sc, dc, ctx))
            elif kind == "sh_missing":
                L.append("    石本缺字：正「%s」　…%s…" % (dc, ctx))
            else:
                L.append("    石本多字：石「%s」　…%s…" % (sc, ctx))
        L.append("")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")

    rpt = {"dg_chars": len(dg), "sh_chars": len(sh),
           "anchors": len(chain), "candidates": len(both),
           "cov": cov, "misalign": misalign, "unmapped": unmapped,
           "gaps_big": gaps_big, "entries": len(entries),
           "sec": [{"name": sec_names[i], "size": sec_off[i + 1] - sec_off[i],
                    "cov": sec_cov[i], "mis": sec_mis[i], "unm": sec_unm[i],
                    "sub": sec_sub[i], "smi": sec_smi[i], "sex": sec_sex[i]}
                   for i in range(n_sec)],
           "out": OUT, "tsv": TSV}
    json.dump(rpt, open(RPT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("可靠对齐 %d（%.1f%%）｜错位 %d（%.1f%%）｜缺口 %d（%.1f%%）"
          % (cov, 100.0 * cov / len(dg), misalign, 100.0 * misalign / len(dg),
             unmapped, 100.0 * unmapped / len(dg)))
    print("差异 %d 条（异文 %d/缺 %d/多 %d）"
          % (len(entries), sum(sec_sub), sum(sec_smi), sum(sec_sex)))
    print("-> %s\n-> %s\n-> %s" % (OUT, TSV, RPT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
