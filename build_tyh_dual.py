# -*- coding: utf-8 -*-
"""**《天雨花》双源融合器**（刻本 ←→ 排印本）—— E-61。

口径（**与《榴花梦》已交付品完全一致**）
----------------------------------------
  * **校订本正文 = 排印本骨架**（1994/1934 排印本文字可靠、自带标点）
    ⇒ 底本忠实，不因刻本 OCR 的讹字而失真；
  * **刻本只提供两样东西**：
      ① **异体/繁体字形**（t2s 相同但字形不同 ⇒ 正文采用刻本字形，
         这是「繁体原貌成品」的来源）；
      ② **异文证据**（内容不同 ⇒ **入校记**，不进正文）。
  ⇒ 与《榴花梦》同理：**誊印异文入校记，正文恒等于底本**。

流程
----
  1. 排印本底稿 v4（work/tyh_pai_base_v4.json）→ 骨架字符流（带原书标点）
  2. 刻本底稿（work/tyh_jie_base.json）→ 参校字符流（栏文本，繁体无标点）
  3. `twin_align.block_align`：**6-gram 唯一锚点 + LIS 保单调** → 分块
  4. 块内 `difflib.SequenceMatcher` 逐字对齐（块小，O(n²) 可接受）
  5. 逐字投票：字形等价 ⇒ 取**刻本繁体形**；内容不同 ⇒ 正文保留排印本字 + 记校记
  6. 输出：融合正文 + 校记条目 + 统计（锚点数 / 对齐率 / 字形替换率 / 异文数）

用法（环境 A，纯读文件）：
  D:/Python/Python314/python.exe build_tyh_dual.py
"""
import argparse
import collections
import difflib
import json
import os
import re
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import twin_align as TA

WORK = os.path.join(BASE, "work")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUNCT = "，。？！；：、…—「」『』《》〈〉“”‘’"
PUNCT_RE = re.compile("[%s]" % re.escape(PUNCT))


def load_pai(path):
    """排印本底稿 v4 → [(回号, [段落...])]"""
    d = json.load(open(path, encoding="utf-8"))
    out = []
    for c in d["chapters"]:
        out.append((c["n"], c.get("units", [])))
    return out


def load_jie(path):
    """刻本底稿 → [(回号, [栏...])]"""
    d = json.load(open(path, encoding="utf-8"))
    per = collections.OrderedDict()
    for p in d["pages"]:
        per.setdefault(p.get("vol", 0), []).extend(p.get("units", []))
    return list(per.items())


def strip_punct_keep(s):
    """去标点但保留位置信息：返回 (纯文字, 标点列表[(位置, 标点)])"""
    chars, marks = [], []
    for ch in s:
        if HAN.match(ch):
            chars.append(ch)
        elif ch in PUNCT:
            marks.append((len(chars) - 1, ch))
    return chars, marks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pai", default=os.path.join(WORK, "tyh_pai_base_v4.json"))
    ap.add_argument("--jie", default=os.path.join(WORK, "tyh_jie_base.json"))
    ap.add_argument("--out-txt", default=os.path.join(WORK, "tyh_dual_base.txt"))
    ap.add_argument("--out-log", default=os.path.join(WORK, "tyh_dual_yiwen.txt"))
    ap.add_argument("--out-hui", default=os.path.join(WORK, "tyh_dual_byhui.txt"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "tyh_dual_report.json"))
    ap.add_argument("--ngram", type=int, default=6)
    ap.add_argument("--max-diff-run", type=int, default=-1,
                    help="★ E-65：块内最长连续不等段超过此值 ⇒ 判为错位块，"
                         "该块**不做字形回填、不记异文**（-1 = 不限制）")
    a = ap.parse_args()

    pai = load_pai(a.pai)
    jie = load_jie(a.jie)
    print("排印本：%d 回；刻本：%d 组" % (len(pai), len(jie)))

    # ---- 骨架（排印本）：逐回保留段落与标点 ----
    # ★ E-63：**剔除书口/版心单元**（识典源把书口也放进正文单元里）
    #   实测 28 条（「天雨花卷一」「天雨花第回三」等）⇒ 若不清掉，
    #   它们会把对齐锚点带偏（实测校记开头就是「刻『用』正『天』」的错位噪声）。
    RE_KOU = re.compile(r"^\s*天雨花(第[^回]{0,6}回|卷[一二三四五六七八九十]+|\s*$)")
    n_kou = 0
    skel = []          # [(回号, 段文本, 段内字符, 段标点)]
    for n, units in pai:
        for u in units:
            ch, marks = strip_punct_keep(u)
            if not ch:
                continue
            if RE_KOU.match(u) or RE_KOU.match("".join(ch)):
                n_kou += 1
                continue
            skel.append((n, u, ch, marks))
    print("剔除书口单元：%d 条" % n_kou)
    # 单元的全局起止（用于把异文归到具体单元/回）
    unit_span = []
    _o = 0
    for (n, u, ch, marks) in skel:
        unit_span.append((_o, _o + len(ch), n))
        _o += len(ch)
    skel_hui = [x[0] for x in skel]
    skel_txt = "".join(s[2][i] for s in skel for i in range(len(s[2])))
    skel_marks = {}
    off = 0
    for n, u, ch, marks in skel:
        for p, m in marks:
            skel_marks[off + p] = m
        off += len(ch)

    # ---- 参校（刻本）：全部栏文字连成一条流 ----
    jie_txt = "".join("".join(units) for _, units in jie)
    print("骨架 %d 字｜参校 %d 字" % (len(skel_txt), len(jie_txt)))
    if not jie_txt:
        print("★ 刻本侧为空，无法融合")
        return 2

    # ---- 分块对齐 ----
    t0 = __import__("time").time()
    # ★ 本地分块（修正 twin_align.block_align 的覆盖漏洞）：
    #   原实现 `if a > ps or b > pd:` 在「锚点的 dst 位置不前进」时**整块跳过**，
    #   而 ps 仍跳到 a+1 ⇒ **src 区间 [ps, a) 直接丢失**
    #   （实测 29,298 字 / 4.7% 未被任何块覆盖 ⇒ 那些字根本没进正文）。
    #   修正：**src 侧必须连续覆盖**；dst 侧不前进时取空区间。
    anchors = TA.align(skel_txt, jie_txt, n=a.ngram)
    blocks = []
    ps = pd = 0
    n_skip_anchor = 0
    for (aa, bb) in anchors:
        # ★ 同一 src 位置可能有多个锚（不同 n-gram 同起点，如「abcdef」「bcdefg」）
        #   ⇒ 后一个锚的 aa <= ps ⇒ 该段 src 已被覆盖，跳过（否则区间倒挂、丢字）
        if aa < ps:
            n_skip_anchor += 1
            continue
        # ★ 块边界取**锚点位置本身**（不是 aa+1）：
        #   锚点 aa 对应 dst bb ⇒ 该 n-gram 区间属于**下一块**的开头；
        #   若用 aa+1/bb+1，则**每个锚点漏掉一个字符**（实测漏 17,827 字 ≈ 块数）。
        blocks.append((ps, aa, pd, max(pd, bb)))
        ps, pd = aa, max(pd, bb)
    blocks.append((ps, len(skel_txt), pd, len(jie_txt)))
    print("跳过同起点锚：%d" % n_skip_anchor)
    n_anchor = len(anchors)
    cov = sum(se - ss for (ss, se, ds, de) in blocks)
    print("骨架覆盖：%d / %d（%.2f%%）" % (cov, len(skel_txt),
                                        100.0 * cov / max(1, len(skel_txt))))
    print("分块 %d 个（锚点 %d）｜%.1fs" % (len(blocks), n_anchor, __import__("time").time() - t0))

    # ---- 块内逐字对齐 + 投票 ----
    out_chars = []          # 融合后的骨架字符（含原书标点由骨架决定）
    yiwen = []              # 异文条目（每条带 unit = 骨架单元号）
    n_paired = n_same = n_shape = n_diff = 0
    n_jie_extra = 0
    n_skip_block = n_skip_chars = 0
    import bisect
    unit_start = [x[0] for x in unit_span]

    def _unit_of(gpos):
        """全局骨架位置 → 单元号（用于把异文归到回/段）。"""
        k = bisect.bisect_right(unit_start, gpos) - 1
        return k if 0 <= k < len(unit_span) else -1
    for (ss, se, ds, de) in blocks:
        s = skel_txt[ss:se]
        d = jie_txt[ds:de]
        if not s and not d:
            continue
        # ★ 口径：**骨架 = s（排印本）**，**参校 = d（刻本）**
        #   SequenceMatcher(None, d, s) ⇒ i 索引 d（刻本），j 索引 s（排印本）
        sm = difflib.SequenceMatcher(None, d, s, autojunk=False)
        ops = sm.get_opcodes()
        # ★ E-65：**最长连续不等段**门槛 —— 错位区的特征是「长 replace 段」，
        #   而真异文只是零星单字差异。
        #   ⇒ 用「块内最长连续不等段长度」而不是整体相同率做判据
        #     （块长中位 21 字，整体相同率阈值会把 90% 的字误杀）。
        if a.max_diff_run >= 0:
            _maxrun = 0
            for tag, i1, i2, j1, j2 in ops:
                if tag != "equal":
                    _maxrun = max(_maxrun, (j2 - j1))
            if _maxrun > a.max_diff_run:
                # 该块含长不等段 ⇒ 判为**错位块**
                #   ⇒ **不做异文记录**（长 replace 段是错位噪声，不是真异文）
                #   ⇒ 但**仍做字形等价替换**（t2s 相同 ⇒ 替换安全，不引入错字）
                #   ★ 长度相同的 replace 段**不会错位** ⇒ 可安全做字形等价替换
                for tag2, i1, i2, j1, j2 in ops:
                    if tag2 == "equal":
                        for k in range(i2 - i1):
                            out_chars.append(s[j1 + k])
                            n_paired += 1
                    elif tag2 == "replace" and (i2 - i1) == (j2 - j1):
                        for k in range(i2 - i1):
                            jc = s[j1 + k]
                            dc = d[i1 + k]
                            out_chars.append(jc)
                            n_paired += 1
                            if jc != dc and TA._t2s(jc) == TA._t2s(dc):
                                out_chars[-1] = dc
                                n_shape += 1
                    else:
                        for k in range(j2 - j1):
                            out_chars.append(s[j1 + k])
                            n_paired += 1
                n_skip_block += 1
                n_skip_chars += len(s)
                continue
        for tag, i1, i2, j1, j2 in ops:
            if tag == "equal":
                for k in range(i2 - i1):
                    out_chars.append(s[j1 + k])       # 骨架字（排印本）
                    n_paired += 1
                    n_same += 1
            elif tag == "replace":
                n = max(i2 - i1, j2 - j1)
                for k in range(n):
                    jc = s[j1 + k] if j1 + k < j2 else ""   # 排印本（骨架）
                    dc = d[i1 + k] if i1 + k < i2 else ""   # 刻本（参校）
                    if not jc:
                        n_jie_extra += 1
                        if dc:
                            yiwen.append({"type": "刻本多字", "jie": dc, "pai": "",
                                          "unit": _unit_of(ss + j1 + k)})
                        continue
                    out_chars.append(jc)             # 正文取骨架字
                    n_paired += 1
                    if not dc:
                        n_diff += 1
                        yiwen.append({"type": "刻本缺字", "jie": "", "pai": jc,
                                      "unit": _unit_of(ss + j1 + k)})
                        continue
                    if jc == dc:
                        n_same += 1
                    elif TA._t2s(jc) == TA._t2s(dc):
                        # 字形等价（繁简/异体）⇒ 正文采用**刻本**字形
                        out_chars[-1] = dc
                        n_shape += 1
                    else:
                        n_diff += 1
                        yiwen.append({"type": "异文", "jie": dc, "pai": jc,
                                      "unit": _unit_of(ss + j1 + k)})
            elif tag == "delete":
                # ★ 语义（a=d 刻本, b=s 排印本）：d 有、s 无 ⇒ **刻本多字**
                #   ⇒ 骨架无字可留；只入校记，不进正文
                for k in range(i1, i2):
                    n_jie_extra += 1
                    yiwen.append({"type": "刻本多字", "jie": d[k], "pai": "",
                                  "unit": _unit_of(ss + j1)})
            elif tag == "insert":
                # ★ 语义：s 有、d 无 ⇒ **排印本多字**
                #   ⇒ **必须保留进正文**（否则骨架长度错位 ⇒ 标点整体错位）
                for k in range(j1, j2):
                    out_chars.append(s[k])
                    n_paired += 1
                    n_diff += 1
                    yiwen.append({"type": "刻本缺字", "jie": "", "pai": s[k],
                                  "unit": _unit_of(ss + j1 + k)})

    # ---- 长度自检：输出必须与骨架等长（否则标点会整体错位）----
    if len(out_chars) != len(skel_txt):
        print("★ 长度不等：输出 %d vs 骨架 %d（差 %d）"
              % (len(out_chars), len(skel_txt), len(out_chars) - len(skel_txt)))
        # 以骨架为准补齐/截断，保证标点不错位
        if len(out_chars) < len(skel_txt):
            out_chars = out_chars + list(skel_txt[len(out_chars):])
        else:
            out_chars = out_chars[:len(skel_txt)]
    # ---- 还原标点 + 写文件 ----
    fused = []
    for i, ch in enumerate(out_chars):
        fused.append(ch)
        if i in skel_marks:
            fused.append(skel_marks[i])
    with open(a.out_txt, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(fused))
    # ---- 按回分段（供成品组装）----
    # 融合字符流与骨架字符流一一对应（out_chars 逐个来自骨架）⇒ 可按骨架的回号切分
    per_hui = collections.OrderedDict()
    idx = 0
    for (n, u, ch, marks) in skel:
        seg = "".join(fused[idx:idx + len(ch)])
        idx += len(ch)
        per_hui.setdefault(n, []).append(seg)
    with open(a.out_hui, "w", encoding="utf-8", newline="\n") as f:
        for n, segs in per_hui.items():
            f.write("@@HUI%d\n" % n)
            for sg in segs:
                f.write(sg + "\n")
    # ---- 校记：★ E-63 改为**按回汇总**（逐条 39 万条不可读）----
    #   逐条明细另存 TSV（--out-detail），汇总给出每回的差异率与样例。
    per_hui_yw = collections.OrderedDict()
    for it in yiwen:
        u = it.get("unit", -1)
        n = unit_span[u][2] if 0 <= u < len(unit_span) else -1
        per_hui_yw.setdefault(n, []).append(it)
    n_han_per_hui = collections.Counter()
    for (_a, _b, n) in unit_span:
        n_han_per_hui[n] += _b - _a

    detail_path = os.path.join(BASE, "work", "tyh_dual_yiwen_detail.tsv")
    with open(detail_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("回\t单元\t类型\t刻本\t排印本\n")
        for it in yiwen:
            u = it.get("unit", -1)
            n = unit_span[u][2] if 0 <= u < len(unit_span) else -1
            f.write("%d\t%d\t%s\t%s\t%s\n" % (n, u, it["type"], it["jie"], it["pai"]))

    with open(a.out_log, "w", encoding="utf-8", newline="\n") as f:
        f.write("《天雨花》双源对校 · 异文汇总（刻本 ←→ 1934 排印本）\n")
        f.write("=" * 62 + "\n")
        f.write("口径：正文 = 排印本骨架（字形可被刻本替换为繁体/异体）；\n")
        f.write("      内容差异（异文 / 刻本缺字 / 刻本多字）一律入本清单，不进正文。\n")
        f.write("共 %d 条差异，按回汇总；逐条明细见 work/tyh_dual_yiwen_detail.tsv\n" % len(yiwen))
        f.write("=" * 62 + "\n\n")
        for n, items in sorted(per_hui_yw.items(),
                               key=lambda kv: (kv[0] if isinstance(kv[0], int) else 0)):
            tc = collections.Counter(it["type"] for it in items)
            hn = n_han_per_hui.get(n, 0)
            f.write("【第%s回】" % (n if isinstance(n, int) else "?"))
            f.write("　正文 %d 字｜差异 %d 条（%s）｜差异率 %.2f%%\n"
                    % (hn, len(items),
                       "／".join("%s %d" % (k, v) for k, v in tc.most_common()),
                       100.0 * len(items) / max(1, hn)))
            # 样例：每类最多 4 条
            shown = collections.Counter()
            for it in items:
                t = it["type"]
                if shown[t] >= 4:
                    continue
                shown[t] += 1
                f.write("    %s：刻「%s」正「%s」\n" % (t, it["jie"], it["pai"]))
            f.write("\n")

    n_out = len(out_chars)
    rep = {
        "pai_chapters": len(pai), "jie_groups": len(jie),
        "skel_chars": len(skel_txt), "jie_chars": len(jie_txt),
        "blocks": len(blocks), "anchors": n_anchor,
        "out_chars": n_out,
        "paired": n_paired, "same": n_same,
        "shape_swap": n_shape, "content_diff": n_diff, "jie_extra": n_jie_extra,
        "skip_blocks": n_skip_block, "skip_chars": n_skip_chars,
        "max_diff_run": a.max_diff_run,
        "align_rate": 100.0 * n_paired / max(1, len(skel_txt)),
        "shape_rate": 100.0 * n_shape / max(1, len(skel_txt)),
        "diff_rate": 100.0 * n_diff / max(1, len(skel_txt)),
        "yiwen_rows": len(yiwen),
        "out_txt": a.out_txt, "out_log": a.out_log,
    }
    json.dump(rep, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n对齐率 %.2f%%｜字形替换 %d（%.2f%%）｜内容差异 %d（%.2f%%）｜刻本多字 %d｜校记条目 %d"
          % (rep["align_rate"], n_shape, rep["shape_rate"], n_diff, rep["diff_rate"],
             n_jie_extra, len(yiwen)))
    print("  -> %s" % a.out_txt)
    print("  -> %s" % a.out_log)
    print("  -> %s" % a.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
