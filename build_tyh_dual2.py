# -*- coding: utf-8 -*-
"""**《天雨花》双源融合 v2：按「回」对齐**（E-65）。

为什么必须改
------------
v1 用**全书连续流**对齐，实测在约 67% 处断裂（刻本侧突然只剩 12 字），
「内容差异」高达 49.79%。
⇒ 根因：**刻本组内页序错乱**（册内倒序/装订错序，同《榴花梦》册 66/67、册 77），
  一处错乱会让 difflib 在其后**连锁错位**，把真实异文淹没在噪声里。

v2 的做法
---------
1. 先用 `build_tyh_jie_map.py` 算出**刻本组 ↔ 排印本回**的映射
   （5-gram 覆盖度 + LIS 保序，实测映射单调递增：组1→回1…组30→回60）。
2. **逐组独立对齐**：组 v 的骨架 = 排印本对应回（R_v）的连续文本；
   参校 = 刻本组 v 的栏文本。组内错乱**不外溢**到其它组。
3. 组内仍用「6-gram 唯一锚点 + LIS 保序 + 块内 difflib 逐字」，
   字形等价（繁简/异体）时正文取**刻本**字形；内容差异入校记。

输出（与 v1 同构，便于复用下游）
- `--out-hui`：`@@HUI<回号>` 分段的**融合正文**
- `--out-log`：**按回汇总**的异文校记（逐条明细另存 TSV）
"""
import argparse
import collections
import difflib
import json
import os
import re
import sys
import time

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import twin_align as TA                # noqa: E402

HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、…—「」『』《》〈〉“”‘’（）"
RE_KOU = re.compile(r"^\s*天雨花(第[^回]{0,6}回|卷[一二三四五六七八九十]+|\s*$)")


def strip_punct_keep(s):
    chars, marks = [], []
    for ch in s:
        if HAN.match(ch):
            chars.append(ch)
        elif ch in PUNCT:
            marks.append((len(chars) - 1, ch))
    return chars, marks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pai", default=os.path.join(BASE, "work", "tyh_pai_base_v4.json"))
    ap.add_argument("--jie", default=os.path.join(BASE, "work", "tyh_jie_base.json"))
    ap.add_argument("--map", default=os.path.join(BASE, "work", "tyh_jie_map.json"))
    ap.add_argument("--out-txt", default=os.path.join(BASE, "work", "tyh_dual_base_v3.txt"))
    ap.add_argument("--out-hui", default=os.path.join(BASE, "work", "tyh_dual_byhui_v3.txt"))
    ap.add_argument("--out-log", default=os.path.join(BASE, "work", "tyh_dual_yiwen_v3.txt"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "tyh_dual_report_v3.json"))
    ap.add_argument("--ngram", type=int, default=6)
    a = ap.parse_args()

    t0 = time.time()
    v4 = json.load(open(a.pai, encoding="utf-8"))
    jie = json.load(open(a.jie, encoding="utf-8"))
    mp = json.load(open(a.map, encoding="utf-8"))["map"]

    # ---- 排印本：按回组织（剔书口）----
    n_kou = 0
    pai_by_hui = collections.OrderedDict()
    for c in v4["chapters"]:
        units = []
        for u in c.get("units", []):
            ch, marks = strip_punct_keep(u)
            if not ch:
                continue
            if RE_KOU.match(u) or RE_KOU.match("".join(ch)):
                n_kou += 1
                continue
            units.append((u, ch, marks))
        if units:
            pai_by_hui[c["n"]] = units
    print("排印本 %d 回（剔书口 %d 条）" % (len(pai_by_hui), n_kou))

    # ---- 刻本：按组组织 ----
    jie_by_vol = collections.OrderedDict()
    for p in jie["pages"]:
        jie_by_vol.setdefault(p["vol"], []).extend(p["units"])
    print("刻本 %d 组" % len(jie_by_vol))

    # ---- 逐组对齐 ----
    fused_by_hui = collections.OrderedDict()     # 回号 → [(单元文本, 标点 marks)]
    yiwen = []                                    # 异文条目（带回号）
    n_paired = n_same = n_shape = n_diff = n_jie_extra = 0
    n_anchor = n_block = 0
    per_group = []
    ub_by_vol = {}

    for v in sorted(jie_by_vol, key=lambda x: int(x)):
        R = mp.get(str(v), [])
        if not R:
            continue
        # 骨架：这些回的连续文本 + 标点位置
        skel = []           # [(回号, 单元号, 文本, marks)]
        for r in R:
            for i, (u, ch, marks) in enumerate(pai_by_hui.get(r, [])):
                skel.append((r, i, "".join(ch), marks))
        if not skel:
            continue
        skel_txt = "".join(s[2] for s in skel)
        skel_marks = {}
        off = 0
        for (r, i, txt, marks) in skel:
            for p, m in marks:
                skel_marks[off + p] = m
            off += len(txt)
        jie_txt = "".join(jie_by_vol[v])
        if not skel_txt or not jie_txt:
            continue

        # 组内锚点 + 块
        anchors = TA.align(skel_txt, jie_txt, n=a.ngram)
        blocks = []
        ps = pd = 0
        for (aa, bb) in anchors:
            if aa < ps:
                continue
            blocks.append((ps, aa, pd, max(pd, bb)))
            ps, pd = aa, max(pd, bb)
        blocks.append((ps, len(skel_txt), pd, len(jie_txt)))
        n_anchor += len(anchors)
        n_block += len(blocks)

        out_chars = []
        unit_of = []      # 每个输出字符对应的 (回号, 单元号)
        for (ss, se, ds, de) in blocks:
            s = skel_txt[ss:se]
            d = jie_txt[ds:de]
            if not s and not d:
                continue
            sm = difflib.SequenceMatcher(None, d, s, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    for k in range(i2 - i1):
                        out_chars.append(s[j1 + k])
                        unit_of.append((ss + j1 + k))
                        n_paired += 1
                        n_same += 1
                elif tag == "replace":
                    n = max(i2 - i1, j2 - j1)
                    for k in range(n):
                        jc = s[j1 + k] if j1 + k < j2 else ""
                        dc = d[i1 + k] if i1 + k < i2 else ""
                        if not jc:
                            n_jie_extra += 1
                            if dc:
                                yiwen.append({"type": "刻本多字", "jie": dc, "pai": "",
                                              "pos": ss + j1 + k, "vol": v})
                            continue
                        out_chars.append(jc)
                        unit_of.append((ss + j1 + k))
                        n_paired += 1
                        if not dc:
                            n_diff += 1
                            yiwen.append({"type": "刻本缺字", "jie": "", "pai": jc,
                                          "pos": ss + j1 + k, "vol": v})
                            continue
                        if jc == dc:
                            n_same += 1
                        elif TA._t2s(jc) == TA._t2s(dc):
                            out_chars[-1] = dc
                            n_shape += 1
                        else:
                            n_diff += 1
                            yiwen.append({"type": "异文", "jie": dc, "pai": jc,
                                          "pos": ss + j1 + k, "vol": v})
                elif tag == "delete":
                    for k in range(i1, i2):
                        n_jie_extra += 1
                        yiwen.append({"type": "刻本多字", "jie": d[k], "pai": "",
                                      "pos": ss + j1, "vol": v})
                elif tag == "insert":
                    for k in range(j1, j2):
                        out_chars.append(s[k])
                        unit_of.append((ss + j1 + k))
                        n_paired += 1
                        n_diff += 1
                        yiwen.append({"type": "刻本缺字", "jie": "", "pai": s[k],
                                      "pos": ss + j1 + k, "vol": v})

        # 长度自检 + 还原标点
        if len(out_chars) != len(skel_txt):
            print("  ★ 组%s 长度不等：%d vs %d（补齐）" % (v, len(out_chars), len(skel_txt)))
            if len(out_chars) < len(skel_txt):
                out_chars += list(skel_txt[len(out_chars):])
                unit_of += [len(skel_txt) - 1] * (len(skel_txt) - len(out_chars))
            else:
                out_chars = out_chars[:len(skel_txt)]
                unit_of = unit_of[:len(skel_txt)]

        # 还原标点 + 按回/单元分段
        # 单元边界
        ub = []
        o = 0
        for (r, i, txt, marks) in skel:
            ub.append((o, o + len(txt), r, i))
            o += len(txt)
        import bisect
        ub_start = [x[0] for x in ub]
        ub_by_vol[v] = (ub, ub_start)

        per_unit = collections.OrderedDict()   # (回, 单元) → 文本
        buf = []
        for gi, ch in enumerate(out_chars):
            buf.append(ch)
            if gi in skel_marks:
                buf.append(skel_marks[gi])
            uinfo = None
            _ub, _ubs = ub_by_vol[v]
            _k = bisect.bisect_right(_ubs, gi) - 1
            if 0 <= _k < len(_ub):
                uinfo = _ub[_k]
            if uinfo:
                key = (uinfo[2], uinfo[3])
                per_unit[key] = per_unit.get(key, "") + "".join(buf)
                buf = []
        if buf:
            last = ub[-1] if ub else None
            if last:
                per_unit[(last[2], last[3])] = per_unit.get((last[2], last[3]), "") + "".join(buf)
        for (r, i, txt, marks) in skel:
            per_unit.setdefault((r, i), "".join(txt))

        for (r, i) in sorted(per_unit):
            fused_by_hui.setdefault(r, []).append(per_unit[(r, i)])

        # 组内统计
        per_group.append({"vol": v, "hui": R, "skel_chars": len(skel_txt),
                          "jie_chars": len(jie_txt), "anchors": len(anchors),
                          "blocks": len(blocks)})
        print("  组%-3s → 回%-12s 骨架 %6d｜刻本 %6d｜锚点 %5d｜块 %5d"
              % (v, ",".join(str(x) for x in R), len(skel_txt), len(jie_txt),
                 len(anchors), len(blocks)))

    # ---- 写文件 ----
    out_hui = []
    for r in sorted(fused_by_hui):
        out_hui.append("@@HUI%d" % r)
        for seg in fused_by_hui[r]:
            out_hui.append(seg)
    with open(a.out_hui, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out_hui) + "\n")
    with open(a.out_txt, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(s for r in sorted(fused_by_hui) for s in fused_by_hui[r]))

    # 校记：按回汇总
    import bisect as _bi
    per_hui_yw = collections.OrderedDict()
    for it in yiwen:
        vv = it.get("vol")
        hui = -1
        if vv in ub_by_vol:
            _ub, _ubs = ub_by_vol[vv]
            _k = _bi.bisect_right(_ubs, it.get("pos", 0)) - 1
            if 0 <= _k < len(_ub):
                hui = _ub[_k][2]
        it["hui"] = hui
        per_hui_yw.setdefault(hui, []).append(it)
    detail = os.path.join(BASE, "work", "tyh_dual_yiwen_detail_v3.tsv")
    with open(detail, "w", encoding="utf-8", newline="\n") as f:
        f.write("回\t类型\t刻本\t排印本\n")
        for it in yiwen:
            f.write("%s\t%s\t%s\t%s\n" % (it.get("hui", -1), it["type"],
                                           it["jie"], it["pai"]))
    with open(a.out_log, "w", encoding="utf-8", newline="\n") as f:
        f.write("《天雨花》双源对校 · 异文汇总（刻本 ←→ 1934 排印本）\n")
        f.write("=" * 62 + "\n")
        f.write("口径：正文 = 排印本骨架（字形可被刻本替换为繁体/异体）；\n")
        f.write("      内容差异（异文 / 刻本缺字 / 刻本多字）一律入本清单，不进正文。\n")
        f.write("对齐单元：**按回**（刻本 30 组 ↔ 排印本 60 回，映射见 work/tyh_jie_map.json）。\n")
        f.write("共 %d 条差异，按回汇总；逐条明细见 %s\n" % (len(yiwen), detail))
        f.write("=" * 62 + "\n\n")
        for n, items in sorted(per_hui_yw.items(), key=lambda kv: (kv[0] if isinstance(kv[0], int) else 0)):
            tc = collections.Counter(it["type"] for it in items)
            hn = sum(len(x) for x in fused_by_hui.get(n, []))
            f.write("【第%s回】　正文 %d 字｜差异 %d 条（%s）｜差异率 %.2f%%\n"
                    % (n, hn, len(items),
                       "／".join("%s %d" % (k, v) for k, v in tc.most_common()),
                       100.0 * len(items) / max(1, hn)))
            shown = collections.Counter()
            for it in items:
                t = it["type"]
                if shown[t] >= 4:
                    continue
                shown[t] += 1
                f.write("    %s：刻「%s」正「%s」\n" % (t, it["jie"], it["pai"]))
            f.write("\n")

    n_han = sum(len(x) for x in skel_txt) if skel_txt else 0
    rep = {"n_groups": len(per_group), "n_hui": len(fused_by_hui),
           "anchors": n_anchor, "blocks": n_block,
           "paired": n_paired, "same": n_same, "shape_swap": n_shape,
           "content_diff": n_diff, "jie_extra": n_jie_extra,
           "diff_rate": round(100.0 * n_diff / max(1, n_paired), 3),
           "shape_rate": round(100.0 * n_shape / max(1, n_paired), 3),
           "n_yiwen": len(yiwen),
           "out_hui": a.out_hui, "out_log": a.out_log,
           "elapsed_s": round(time.time() - t0, 1),
           "per_group": per_group}
    json.dump(rep, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n对齐率 %.2f%%｜字形替换 %d（%.2f%%）｜内容差异 %d（%.2f%%）｜校记 %d 条"
          % (100.0 * n_paired / max(1, n_paired), n_shape,
             100.0 * n_shape / max(1, n_paired), n_diff,
             100.0 * n_diff / max(1, n_paired), len(yiwen)))
    print("  -> %s\n  -> %s\n  -> %s" % (a.out_hui, a.out_log, a.report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
