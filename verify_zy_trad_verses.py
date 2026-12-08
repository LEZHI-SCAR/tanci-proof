#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
《再生缘》繁体标注集验收（步骤 C）

五项验收，每项都**独立于构建器**、可随时复跑：
  ① 全量回溯：标注集能否**无损还原**原文每行的汉字序列
     （逐行比对：还原序列 == 原文该行汉字序列）
  ② 联结构自洽：每联的上句以联内标点收、下句以联末标点收；
     联形必须是 7×7；couplet_id 双向一致（verse 指向 couplet，couplet 指向 verse）
  ③ 覆盖完整：正文每一个汉字要么在韵句里、要么在散文片段里、要么在引首语里
     （三者字数之和 == 正文汉字数，无重复计数）
  ④ 繁体化核验：产物中汉字为繁体；且 s2t 歧义字清单可复现
  ⑤ 抽样人工核对：随机 N 条联打印原文，供人工判读

【解释器】D:/Python/Python314/python.exe
"""
import config_paths as _cfg
import os
import re
import json
import random
import sys
from collections import Counter, defaultdict

BASE = _cfg.BASE
SRC = os.path.join(_cfg.NEWBOOK, r"再生缘-陈端生.txt")
OUT = os.path.join(BASE, "work", "zy_trad_verses")

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
END = set("。？！")
MID = set("，；")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
    CS = opencc.OpenCC("t2s")
except ImportError:
    CC = None
    CS = None

REPORT = []


def out(s=""):
    print(s)
    REPORT.append(s)


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def normalize_punct(s):
    HALF2FULL = {".": "。", "?": "？", "!": "！", ",": "，", ";": "；", ":": "："}

    def is_alnum(ch):
        return ch.isascii() and ch.isalnum()
    out_ = []
    for i, ch in enumerate(s):
        if ch in HALF2FULL:
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            out_.append(ch if (is_alnum(prev) and is_alnum(nxt))
                        else HALF2FULL[ch])
        else:
            out_.append(ch)
    return "".join(out_)


def main():
    out("=" * 78)
    out("《再生缘》繁体标注集验收报告")
    out("=" * 78)
    out("产物目录: %s" % OUT)
    out("")

    verses = read_jsonl(os.path.join(OUT, "verses.jsonl"))
    couplets = read_jsonl(os.path.join(OUT, "couplets.jsonl"))
    markers = read_jsonl(os.path.join(OUT, "markers.jsonl"))
    prose = read_jsonl(os.path.join(OUT, "prose.jsonl"))
    rep = json.load(open(os.path.join(OUT, "report.json"), encoding="utf-8"))

    ok_all = True

    # ================= ① 全量回溯 =================
    out("【① 全量回溯：标注集无损还原原文每行汉字】")
    raw = normalize_punct(read(SRC))
    i_hui = raw.find("第一回")
    j_hui = raw.find("第一回", i_hui + 3)
    body = raw[j_hui:] if j_hui > 0 else raw[i_hui:]
    lines = body.split("\n")

    # 按行重建：韵句 + 引首语 + 散文 + 回目
    # ⚠️ 必须**按原文位置**排序后再拼接，不能按类型分组拼接 ——
    #    产物里 V / M / P / T 分表存储，拼接顺序与原文行内顺序不一致
    #    （实测会误报 8 行不匹配，且表现为「诗曰」跑到行尾、散文串行错位）。
    by_line = {}
    for v in verses:
        by_line.setdefault(v["line"], []).append((v["ord_in_line"], v["text"]))
    for m in markers:
        if m["role"] == "marker":
            by_line.setdefault(m["line"], []).append(
                (m["ord_in_line"], m["text"]))
        elif m["role"] == "title":
            by_line.setdefault(m["line"], []).append(
                (m["ord_in_line"], m.get("text", "") + m.get("title_name", "")))
    for p in prose:
        by_line.setdefault(p["line"], []).append(
            (p.get("ord_in_line", 10 ** 9), p["text"]))

    checked = 0
    mismatch = []
    for ln, raw_line in enumerate(lines, 1):
        if not raw_line.strip():
            continue
        orig = "".join(HAN.findall(raw_line))
        if not orig:
            continue
        parts = by_line.get(ln, [])
        # ⚠️ 必须**按 ord_in_line 排序**后再拼接 —— 产物分 V/M/P/T 四表存储，
        #    append 顺序不是原文行内顺序。
        parts.sort(key=lambda x: x[0])
        rebuilt = "".join("".join(HAN.findall(t)) for _k, t in parts)
        checked += 1
        if rebuilt != orig:
            if len(mismatch) < 8:
                mismatch.append((ln, orig[:40], rebuilt[:40]))
    rate = 1.0 - len(mismatch) / max(1, checked)
    passed = (len(mismatch) == 0)
    ok_all &= passed
    out("  检验行数 %d" % checked)
    out("  逐行还原一致 %d / %d = **%.4f%%**  ⇒ %s" %
        (checked - len(mismatch), checked, 100.0 * rate,
         "通过 ✓" if passed else "不通过 ✗"))
    for ln, o, r in mismatch:
        out("    ✗ line %d  原=%s  还原=%s" % (ln, o, r))
    out("")

    # ================= ② 联结构自洽 =================
    out("【② 联结构自洽】")
    v_by_id = {}
    for v in verses:
        v_by_id[v["line"]] = v
    bad_up = bad_dn = bad_shape = bad_ref = 0
    shape = Counter()
    for c in couplets:
        up, dn = c["up"], c["down"]
        if c["up_punct"] not in MID:
            bad_up += 1
        if c["down_punct"] not in END:
            bad_dn += 1
        if len(HAN.findall(up)) != 7 or len(HAN.findall(dn)) != 7:
            bad_shape += 1
        shape["%d×%d" % (len(HAN.findall(up)), len(HAN.findall(dn)))] += 1
    # 引用断裂：verse 指向的 couplet 必须存在
    cpl_ids = {c["id"] for c in couplets}
    for v in verses:
        cid = v.get("couplet_id", -1)
        if cid >= 0 and cid not in cpl_ids:
            bad_ref += 1
    n_c = len(couplets)
    # 双向：couplet 里的上下句必须能在 verses 里找到同一条记录
    # ⚠️ 键必须含 couplet_pos，否则同一行内**文本重复**的韵句会互相覆盖
    #    （实测 line 815 的 ord 52 与 ord 80 同为「含笑上前呼贵客」）。
    v_by_cid_pos = {}
    for v in verses:
        cid = v.get("couplet_id", -1)
        if cid >= 0:
            v_by_cid_pos[(cid, v.get("couplet_pos", 0))] = v
    bad_bidir = 0
    for c in couplets:
        up = v_by_cid_pos.get((c["id"], 1))
        dn = v_by_cid_pos.get((c["id"], 2))
        if (up is None or up["text"] != c["up"] or up["punct"] != c["up_punct"]
                or up["line"] != c["line"]
                or dn is None or dn["text"] != c["down"] or dn["punct"] != c["down_punct"]
                or dn["line"] != c["line"]):
            bad_bidir += 1
    # 引首语归属：按**角色**分别反查
    #   上句位引首语 → couplet.lead_markers
    #   联内衬字     → couplet.inline_markers
    bad_inline = 0
    for m in markers:
        mt = m.get("marker_type")
        if mt == "联内衬字":
            key = "inline_markers"
        elif mt == "上句位引首语":
            key = "lead_markers"
        else:
            continue
        if not any(m["text"] in c.get(key, [])
                   for c in couplets if c["line"] == m["line"]):
            bad_inline += 1
    bad_mk_ref = 0
    mk_texts = {(m["line"], m["text"]) for m in markers if m.get("role") == "marker"}
    for c in couplets:
        for t in c.get("lead_markers", []) + c.get("inline_markers", []):
            if (c["line"], t) not in mk_texts:
                bad_mk_ref += 1
    p2 = (bad_up == 0 and bad_dn == 0 and bad_shape == 0 and bad_ref == 0
          and bad_bidir == 0 and bad_inline == 0 and bad_mk_ref == 0)
    ok_all &= p2
    out("  联总数 %d" % n_c)
    out("  联形分布 %s" % dict(shape.most_common(5)))
    out("  上句标点非联内符 %d / 下句标点非联末符 %d / 联形非 7×7 %d / 引用断裂 %d"
        % (bad_up, bad_dn, bad_shape, bad_ref))
    out("  联↔韵句 双向不一致 %d / 引首语未挂联 %d / 联→引首语引用断裂 %d"
        % (bad_bidir, bad_inline, bad_mk_ref))
    out("  ⇒ %s" % ("通过 ✓" if p2 else "不通过 ✗"))
    out("")

    # ================= ③ 覆盖完整（无重复计数） =================
    out("【③ 覆盖完整：正文汉字无遗漏、无重复】")
    body_han = len(HAN.findall(body))
    n_v = sum(len(HAN.findall(v["text"])) for v in verses)
    n_m = sum(len(HAN.findall(m["text"])) for m in markers
              if m["role"] == "marker")
    n_p = sum(len(HAN.findall(p["text"])) for p in prose)
    n_t = sum(len(HAN.findall(m.get("text", "") + m.get("title_name", "")))
              for m in markers if m["role"] == "title")
    total = n_v + n_m + n_p + n_t
    diff = body_han - total
    p3 = (diff == 0)
    ok_all &= p3
    out("  正文汉字 %d" % body_han)
    out("  韵句 %d + 引首语 %d + 散文 %d + 回目 %d = %d" % (n_v, n_m, n_p, n_t, total))
    out("  差值 %d ⇒ %s" % (diff, "通过 ✓（无遗漏无重复）" if p3 else "不通过 ✗"))
    out("")

    # ================= ④ 繁体化核验 =================
    out("【④ 繁体化核验】")
    trad_txt = os.path.join(OUT, "正文-繁體.txt")
    p4 = True
    if os.path.exists(trad_txt) and CC is not None:
        t = read(trad_txt)
        han = [c for c in t if HAN.match(c)]
        # ⚠️ **判定口径（v1 曾错，必须用这个）**：
        #   不可用「t2s(c)==c ⇒ 是简体」——「一/不/人/是/了」等**简繁同形字**
        #   t2s 后仍等于自身，会被误判成简体（实测虚报 69.97% 简体）。
        #   正确口径：**「s2t(c) != c」⇒ 该字是简体字形残留**（繁体化未生效）。
        #   反之，s2t(c)==c 的字要么已是繁体，要么是简繁同形（无法也不必区分）。
        resid = [c for c in han if CC.convert(c) != c]
        ratio = 100.0 * len(resid) / max(1, len(han))
        p4 = (ratio < 1.0)
        out("  繁体正文 %d 字" % len(han))
        out("  简体字形残留 %d (%.4f%%)  %s" %
            (len(resid), ratio,
             "（简繁同形字不计）" if ratio < 1 else ""))
        out("  残留 Top10: %s" % dict(Counter(resid).most_common(10)))
        out("  ⇒ 繁体化 %s" % ("通过 ✓" if p4 else "不通过 ✗"))
        # ---- s2t 歧义三层口径（2026-10-30 修正）----
        out("")
        out("  ── s2t 歧义三层口径（修正后）──")
        # ⚠️ 旧口径 {ch : t2s(s2t(ch)) != ch} 的 3,562 个字**全是繁体字**，
        #    测的是「繁体字 t2s 不可逆」，与「s2t 一对多歧义」不是一回事。
        pre = defaultdict(set)
        for cp in range(0x4E00, 0x9FA6):
            ch = chr(cp)
            c = CS.convert(ch)
            if c != ch:
                pre[c].add(ch)
        ambset = {c: ts for c, ts in pre.items() if len(ts) >= 2}
        out("  全字表一对多歧义简体字 %d / %d = %.2f%%" %
            (len(ambset), len(pre), 100.0 * len(ambset) / max(1, len(pre))))

        src_han = [c for c in body if HAN.match(c)]
        true_simp = [c for c in src_han if CC.convert(c) != c]
        amb_hit = Counter()
        for c in true_simp:
            if c in ambset:
                amb_hit[c] += 1
        out("  ① 歧义面（真简体∩一对多） %d 次 / %d 种  Top10: %s" %
            (sum(amb_hit.values()), len(amb_hit), dict(amb_hit.most_common(10))))

        rt_bad = sorted({c for c in true_simp if CS.convert(CC.convert(c)) != c})
        out("  ② 往返保真（t2s(s2t(c))!=c） %d 个 %s" %
            (len(rt_bad), "".join(rt_bad)[:40]))
        out("     ⇒ %s" % ("s2t 转换无损 ✓（不引入错字）" if not rt_bad
                             else "存在错字风险 ✗"))

        risky = set()
        for c, ts in ambset.items():
            risky |= (ts - {CC.convert(c)})
        pending = Counter()
        for v in verses:
            for ch in v["text"]:
                if ch in risky:
                    pending[ch] += 1
        out("  ③ 选形待判（与底本用字可能不一致） %d 次 / %d 种  %s" %
            (sum(pending.values()), len(pending), dict(pending.most_common(10))))
        out("     ⇒ 人工逐条核对即可（%d 处）" % sum(pending.values()))
        if rt_bad:
            p4 = False
        out("  ⇒ 歧义面核验 %s" % ("通过 ✓" if p4 else "不通过 ✗"))
    else:
        out("  ⚠ 未找到繁体正文或 opencc 不可用")
        p4 = False
    ok_all &= p4
    out("")

    # ================= ⑤ 抽样人工核对 =================
    out("【⑤ 抽样人工核对（随机 20 条联）】")
    random.seed(20261030)
    sample = random.sample(couplets, min(20, len(couplets)))
    for c in sample:
        lead = ("".join(c["lead_markers"]) + "｜") if c["lead_markers"] else ""
        inner = ("⟪" + "".join(c["inline_markers"]) + "⟫") if c["inline_markers"] else ""
        out("  第%-4d回 %s%s%s%s%s" % (c["hui"], lead, c["up"], c["up_punct"],
                                      inner, c["down"] + c["down_punct"]))
    out("")

    # ================= ⑥ 源文级独立校验 =================
    out("【⑥ 源文级独立校验：联记录回到源文复核】")
    out("  ⚠️ 本项**完全独立于构建器**：重新切源文，判定上下句是否同源行、")
    out("     下句是否在后、中间是否夹入别的韵句。")
    out("     （2026-10-30 实测：曾因 pending_dn 用行内下标作键而跨行碰撞，")
    out("      导致 31,488 联几乎全部张冠李戴，而常规验收因只查长度/标点而全部漏过。）")
    import couplet_source_check as CSC
    ok_src, st_src, ex_src = CSC.verify_couplets(read(SRC), couplets, body_only=True)
    for _l in CSC.format_report(ok_src, st_src, ex_src):
        out(_l)
    p6 = (st_src["up_missing"] == 0 and st_src["cross_line"] == 0 and
          st_src["order"] == 0 and st_src["intruder"] == 0)
    ok_all &= p6
    out("")

    # ================= 汇总 =================
    out("=" * 78)
    out("验收结论：%s" % ("全部通过 ✓" if ok_all else "存在不通过项 ✗"))
    out("=" * 78)
    out("")
    out("关键统计：")
    out("  韵句 %d（7字段 %.2f%%）/ 联 %d / 引首语 %d / 散文片段 %d / 回目 %d" %
        (rep["verse_total"], 100.0 * rep["verse_slot7_ratio"],
         rep["couplet_total"], rep["marker_total"],
         rep["prose_fragments"], rep["hui_total"]))
    out("  联形 %s" % rep["couplet_shape"])
    out("  引首语角色 %s" % rep["couplet_form"])

    txt = os.path.join(OUT, "验收报告.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")
    print("\n验收报告已写入: %s" % txt)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
