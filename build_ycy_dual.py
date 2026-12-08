# -*- coding: utf-8 -*-
"""《玉钏缘》双源对校（E-72）：刻本《玉釧緣-機械校對版》×1987 黑龙江人民整理本。

脊   = 刻本成品（830,544 字，竖排繁体 OCR）
参校 = 1987 整理本（全书 1,815 印刷页，横排简体，intake_ycy1987.py 已 OCR）

流程：
  1) 拼装 1987 侧：逐页取正文 items（剔除页脚页码），印刷页码定位，
     用 work/ycy1987_toc.md 的 32 卷起始页切卷；
  2) 全书双侧唯一 4-gram + LIS 锚链（1987 侧 opencc s2t 转繁后对齐）；
  3) 缝隙 difflib → 异文/整理本缺/整理本多，错位块剔除；
  4) 计账以 **1987 侧**为预算：head + 锚区间并集 + 各缝隙 opcode 的 1987 跨度
     （equal/短replace→cov，错位/大insert→mis，大缝→unm）== 全书字数（assert）；
  5) 校记按 32 卷分节输出。

产出：
  work/ycy1987_text_plain.txt      1987 侧简体全文（带卷标记）
  work/ycy1987_dual_yiwen_detail.tsv
  logs/ycy1987_dual_report.json
  D:/文稿夹/新书/玉钏缘-校記（雙源對校）.txt
"""
import bisect
import csv
import difflib
import glob
import json
import os
import re
from collections import Counter

import opencc

BASE = os.path.dirname(os.path.abspath(__file__))
KB_DELIV = r"D:\文稿夹\新书\玉釧緣-機械校對版.txt"
OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan1987", "ocr")
TOC_MD = os.path.join(BASE, "work", "ycy1987_toc.md")
OUT_DELIV = r"D:\文稿夹\新书\玉钏缘-校記（雙源對校）.txt"

HAN = re.compile(r"[\u4e00-\u9fff]")
FOOT_RE = re.compile(r"^[·+＊\-—‐]*\s*(\d{1,4})\s*[·+＊\-—‐]*$")
GAP_MAX = 1500
ERRRUN_MAX = 8
N = 4


def load_pages():
    pages = []
    for f in sorted(glob.glob(os.path.join(OCR_DIR, "p*.json"))):
        g = int(re.search(r"p(\d+)", f).group(1))
        if g < 46:
            continue
        d = json.load(open(f, encoding="utf-8"))
        H = d.get("H", 3000)
        body, printed = [], None
        for it in d.get("items", []):
            t = it["text"].strip()
            if it["cy"] > H * 0.88:
                m = FOOT_RE.match(t.replace(" ", ""))
                if m:
                    v = int(m.group(1))
                    # 页脚合理性：印刷页 ≈ 全局页-45（p0046=第1页）
                    if abs(v - (g - 45)) <= 3:
                        printed = v
                    continue
            body.append(it["text"])
        pages.append((g, printed, "".join(HAN.findall("".join(body)))))
    return pages


def parse_toc():
    """解析总目 -> [(juan_no, start_printed_page)]（1-32）。卷号从中文原文解析。"""
    CN = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
          "七": 7, "八": 8, "九": 9}

    def cn2n(s):
        if s.startswith("十"):
            return 10 + CN.get(s[1:], 0)
        if "十" in s:
            a, b = s.split("十")
            return CN.get(a, 1) * 10 + CN.get(b, 0)
        return CN.get(s, 0)

    rows = []
    for line in open(TOC_MD, encoding="utf-8"):
        m = re.match(r"^\|\s*[-\d]+\s*\|\s*(\d+)\s*\|\s*第([一二三四五六七八九十]+)卷",
                     line)
        if m:
            rows.append((cn2n(m.group(2)), int(m.group(1))))
    assert len(rows) == 32 and [r[0] for r in rows] == list(range(1, 33)), \
        "总目解析异常：%s" % rows[:6]
    return rows


def uniq4_index(s):
    c = Counter(s[i:i + N] for i in range(len(s) - N + 1))
    return {g: i for i in range(len(s) - N + 1)
            for g in (s[i:i + N],) if c[g] == 1}


def lis_chain(pairs):
    pairs = sorted(pairs)
    tails, idx_of, prev = [], [], []
    for k, (_a, b) in enumerate(pairs):
        p = bisect.bisect_left(tails, b)
        if p == len(tails):
            tails.append(b)
            idx_of.append(k)
            prev.append(idx_of[p - 1] if p else -1)
        else:
            tails[p] = b
            prev.append(idx_of[p - 1] if p else -1)
            idx_of[p] = k
    out, k = [], (idx_of[-1] if idx_of else -1)
    while k != -1:
        out.append(pairs[k])
        k = prev[k]
    return out[::-1]


def longest_unequal_run(a, b):
    best = cur = 0
    for x, y in zip(a, b):
        cur = cur + 1 if x != y else 0
        best = max(best, cur)
    return best


def main():
    pages = load_pages()
    toc = parse_toc()
    print("1987 正文页 %d（global p0046..p%04d）" % (len(pages), pages[-1][0]))

    by_printed = {}
    dup = 0
    for g, printed, txt in pages:
        p = printed if printed is not None else g - 45
        if p in by_printed:
            dup += 1
            continue
        by_printed[p] = txt
    print("印刷页 %d 个（重复丢弃 %d，范围 %d..%d）"
          % (len(by_printed), dup, min(by_printed), max(by_printed)))

    juan_ranges = []
    for k, (jno, start) in enumerate(toc):
        end = toc[k + 1][1] - 1 if k + 1 < len(toc) else max(by_printed)
        juan_ranges.append((jno, start, end))

    juan_txt, juan_marks = {}, {}
    for jno, s, e in juan_ranges:
        buf, marks, pos = [], [], 0
        for p in range(s, e + 1):
            t = by_printed.get(p, "")
            marks.append((pos, p))
            buf.append(t)
            pos += len(t)
        juan_txt[jno] = "".join(buf)
        juan_marks[jno] = marks
    np_total = sum(len(v) for v in juan_txt.values())
    print("1987 侧总字数 %d" % np_total)
    # 保存简体全文（带卷标记）
    with open(os.path.join(BASE, "work", "ycy1987_text_plain.txt"), "w",
              encoding="utf-8", newline="\n") as f:
        for jno, s, e in juan_ranges:
            f.write("◇◇◇ 第%d卷（頁%d-%d）◇◇◇\n" % (jno, s, e))
            f.write(juan_txt[jno] + "\n")

    kb = "".join(HAN.findall(open(KB_DELIV, encoding="utf-8").read()))
    print("刻本流 %d 字" % len(kb))

    np_flat = "".join(juan_txt[j] for j in sorted(juan_txt))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_flat)
    assert len(np_t) == len(np_flat), "opencc 改变了长度？"
    np_len = len(np_t)
    print("opencc 转繁完成 %d 字" % np_len)

    u_kb = uniq4_index(kb)
    u_np = uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    print("双侧唯一 %d-gram：%d" % (N, len(both)))
    chain = lis_chain([(u_kb[g], u_np[g]) for g in both])
    print("LIS 锚链 %d / %d = %.1f%%"
          % (len(chain), len(both), 100.0 * len(chain) / max(1, len(both))))
    A = [a for a, _ in chain]
    B = [b for _, b in chain]

    # 卷起点（1987 坐标）
    juan_starts = sorted(juan_txt)
    starts_np = [sum(len(juan_txt[j]) for j in juan_starts[:k])
                 for k in range(len(juan_starts))]

    def np_juan(pos):
        k = bisect.bisect_right(starts_np, pos) - 1
        return juan_starts[max(0, k)]

    # 锚区间并集（1987 侧）：[b-4, b)
    iv = []
    for _a, b in chain:
        s0, e0 = max(0, b - N), b
        if iv and s0 <= iv[-1][1]:
            iv[-1] = (iv[-1][0], max(iv[-1][1], e0))
        else:
            iv.append((s0, e0))
    covered = sum(e - s for s, e in iv)

    def split_add(pos, n, table):
        """把 [pos,pos+n) 计入各卷 table。"""
        if n <= 0:
            return
        k = bisect.bisect_right(starts_np, pos) - 1
        while n > 0 and k < len(starts_np):
            j = juan_starts[k]
            s0 = starts_np[k]
            e0 = s0 + sec_size[j]
            take = min(n, e0 - max(s0, pos))
            if take > 0:
                table[j] += take
                n -= take
                pos += take
            k += 1

    sec_size = {j: len(juan_txt[j]) for j in juan_txt}
    sec_cov = {j: 0 for j in juan_txt}
    sec_mis = {j: 0 for j in juan_txt}
    sec_unm = {j: 0 for j in juan_txt}
    for s, e in iv:
        split_add(s, e - s, sec_cov)

    entries = []
    mis = unm = gap_cov = 0
    kb_only = 0
    gaps_big = 0
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        sd = kb[a1 + N:a2]
        ss = np_t[b1 + N:b2]
        if not sd and not ss:
            continue
        if len(ss) > GAP_MAX or len(sd) > GAP_MAX:
            gaps_big += 1
            unm += len(ss)
            split_add(b1 + N, len(ss), sec_unm)
            kb_only += len(sd)
            continue
        if not ss:                       # 1987 无缝隙（纯刻本侧多余）
            kb_only += len(sd)
            continue
        sm = difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            bd, bs = sd[i1:i2], ss[j1:j2]
            pos_np = b1 + N + j1
            if tag == "equal":
                gap_cov += len(bs)
                split_add(pos_np, len(bs), sec_cov)
            elif tag == "replace":
                L = longest_unequal_run(bd, bs) if len(bd) == len(bs) else 999
                if L > ERRRUN_MAX or (len(bd) != len(bs)
                                      and min(len(bd), len(bs)) > 6):
                    mis += len(bs)
                    split_add(pos_np, len(bs), sec_mis)
                    kb_only += max(0, len(bd) - len(bs))
                    continue
                m = min(len(bd), len(bs))
                for t in range(m):
                    if bd[t] != bs[t]:
                        entries.append(("sub", a1 + N + i1 + t,
                                        bd[t], bs[t],
                                        sd[max(0, i1 + t - 5):i1 + t + 6],
                                        ss[max(0, j1 + t - 5):j1 + t + 6]))
                for t in range(m, len(bd)):
                    entries.append(("kb_extra", a1 + N + i1 + t, bd[t], "",
                                    sd[max(0, i1 + t - 5):i1 + t + 6], ""))
                for t in range(m, len(bs)):
                    entries.append(("np_extra", a1 + N + i1, "", bs[t],
                                    "", ss[max(0, j1 + t - 5):j1 + t + 6]))
                gap_cov += len(bs)
                split_add(pos_np, len(bs), sec_cov)   # 整段 1987 跨度计入覆盖
            elif tag == "delete":                # 刻本有、1987 无
                if len(bd) <= 6:
                    for t, ch in enumerate(bd):
                        entries.append(("np_missing", a1 + N + i1 + t, ch, "",
                                        sd[max(0, i1 + t - 5):i1 + t + 6], ""))
                else:
                    kb_only += len(bd)           # 1987 无跨度，不占预算
            elif tag == "insert":                # 1987 有、刻本无
                if len(bs) <= 6:
                    for t, ch in enumerate(bs):
                        entries.append(("np_extra", a1 + N + i1, "", ch,
                                        "", ss[max(0, j1 + t - 5):j1 + t + 6]))
                    gap_cov += len(bs)
                    split_add(pos_np, len(bs), sec_cov)
                else:
                    mis += len(bs)
                    split_add(pos_np, len(bs), sec_mis)

    head = iv[0][0] if iv else np_len
    tail = (np_len - iv[-1][1]) if iv else 0
    unm += head + tail
    split_add(0, head, sec_unm)
    split_add(np_len - tail, tail, sec_unm)

    total_acc = covered + gap_cov + mis + unm
    print("计账：锚区并集 %d + 缝隙对齐 %d + 错位 %d + 缺口 %d = %d ｜ 1987 总 %d"
          % (covered, gap_cov, mis, unm, total_acc, np_len))
    assert total_acc == np_len, "计账失衡 %d != %d" % (total_acc, np_len)
    print("刻本侧独有多余（不占 1987 预算）：%d 字" % kb_only)

    def kb_to_np(pos):
        k = bisect.bisect_right(A, pos) - 1
        if k < 0:
            return max(0, pos + (B[0] - A[0]) if B else pos)
        if k >= len(A) - 1:
            return B[-1] + (pos - A[-1])
        a1, a2 = A[k], A[k + 1]
        b1, b2 = B[k], B[k + 1]
        if a2 == a1:
            return b1
        return b1 + int(round((pos - a1) * (b2 - b1) / (a2 - a1)))

    kind_key = {"sub": "sub", "np_missing": "nmiss",
                "np_extra": "nextra", "kb_extra": "nextra"}
    sec_n = {j: Counter() for j in juan_txt}
    for kind, pos_kb, *_ in entries:
        j = np_juan(min(np_len - 1, max(0, kb_to_np(pos_kb))))
        sec_n[j][kind_key[kind]] += 1

    # ---- TSV ----
    with open(os.path.join(BASE, "work", "ycy1987_dual_yiwen_detail.tsv"),
              "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["juan", "kind", "kb_pos", "kb_char", "np_char",
                    "kb_ctx", "np_ctx"])
        for kind, pos_kb, dc, nc, cd, cn in entries:
            w.writerow([np_juan(min(np_len - 1, max(0, kb_to_np(pos_kb)))),
                        kind, pos_kb, dc, nc, cd, cn])

    # ---- 校记 ----
    n_sub = sum(1 for e in entries if e[0] == "sub")
    n_miss = sum(1 for e in entries if e[0] == "np_missing")
    n_extra = sum(1 for e in entries if e[0] in ("np_extra", "kb_extra"))
    L = ["《玉钏缘》校記（雙源對校）",
         "=" * 46, "",
         "【兩個來源】",
         "　· **底本（脊）**：清刻本《新刻玉釧緣全傳》——本工程成品",
         "　　《玉釧緣-機械校對版》（%d 字，豎排繁體 OCR）；" % len(kb),
         "　· **參校**：1987 年黑龍江人民出版社整理本（林玉、宋璧整理，",
         "　　橫排簡體帶標點，全書 32 卷 1,815 頁）——讀秀匯雅電子書",
         "　　圖像經 OCR 摄取（intake_ycy1987.py），簡轉繁後對齊。",
         "",
         "【對齊與計賬】",
         "　· 全書錨鏈：雙側唯一 %d-gram + LIS ⇒ %d 錨（候選 %d，成鏈率 %.1f%%）；"
         % (N, len(chain), len(both), 100.0 * len(chain) / max(1, len(both))),
         "　· 計賬以**整理本側**為預算（%d 字）：可靠對齊 %d（%.1f%%，錨區 %d + 縫隙 %d）＋"
         % (np_len, covered + gap_cov, 100.0 * (covered + gap_cov) / np_len,
            covered, gap_cov),
         "　　錯位 %d（%.1f%%）" % (mis, 100.0 * mis / np_len),
         "　　＋缺口 %d（%.1f%%）＝ %d ✔" % (unm, 100.0 * unm / np_len, total_acc),
         "　· 大缺口多為**刻本側 OCR 亂碼/大段脫漏**（刻本側獨有 %d 字），"
         "此類區域無條目；" % kb_only,
         "　　引用低覆蓋分卷的校記前務必回核兩側原件。",
         "",
         "【條目類型】",
         "　· **異文**：刻本「某」↔整理本「某」（兩側皆 OCR，僅為異文候選）；",
         "　· **整理本缺**：刻本有而整理本無（刻本衍文或整理本刪節）；",
         "　· **整理本多**：整理本有而刻本無（刻本脫字或整理本增補）。",
         "",
         "差異合計 **%d 條**（異文 %d／整理本缺 %d／整理本多 %d）"
         % (len(entries), n_sub, n_miss, n_extra),
         "大缺口 %d 處" % gaps_big,
         "", "-" * 46, ""]
    for jno, s, e in juan_ranges:
        st_n = sec_n[jno]
        sz = max(1, sec_size[jno])
        L.append("【第%d卷】　整理本頁%d-%d｜%d字｜可靠覆蓋 %.1f%%（錯位 %.1f%%／缺口 %.1f%%）"
                 % (jno, s, e, sec_size[jno],
                    100.0 * sec_cov[jno] / sz, 100.0 * sec_mis[jno] / sz,
                    100.0 * sec_unm[jno] / sz))
        L.append("　差異 %d 條（異文 %d／整理本缺 %d／整理本多 %d）"
                 % (sum(st_n.values()), st_n["sub"], st_n["nmiss"],
                    st_n["nextra"]))
    L += ["", "-" * 46, ""]
    cur = None
    for kind, pos_kb, dc, nc, cd, cn in sorted(entries, key=lambda x: x[1]):
        j = np_juan(min(np_len - 1, max(0, kb_to_np(pos_kb))))
        if j != cur:
            cur = j
            L.append("◆◆◆ 第%d卷 ◆◆◆" % j)
        if kind == "sub":
            L.append("刻第%d字　「%s」↔整理本「%s」　刻…%s… 整…%s…"
                     % (pos_kb, dc, nc, cd, cn))
        elif kind == "np_missing":
            L.append("刻第%d字　整理本缺「%s」　刻…%s…" % (pos_kb, dc, cd))
        elif kind == "kb_extra":
            L.append("刻第%d字　刻本多「%s」（整理本無）　刻…%s…" % (pos_kb, dc, cd))
        else:
            L.append("刻第%d字　整理本多「%s」　整…%s…" % (pos_kb, nc, cn))
    open(OUT_DELIV, "w", encoding="utf-8", newline="\n").write(
        "\n".join(L) + "\n")
    print("校記 -> %s（%d 行）" % (OUT_DELIV, len(L)))

    rep = dict(chain=len(chain), cand=len(both), kb_chars=len(kb),
               np_chars=np_len, covered=covered, mis=mis, unm=unm,
               kb_only=kb_only, gaps_big=gaps_big, entries=len(entries),
               sub=n_sub, np_missing=n_miss, np_extra=n_extra,
               sec=[dict(juan=j, p0=s, p1=e, size=sec_size[j],
                         cov=sec_cov[j], mis=sec_mis[j], unm=sec_unm[j],
                         **sec_n[j]) for j, s, e in juan_ranges])
    json.dump(rep, open(os.path.join(BASE, "logs", "ycy1987_dual_report.json"),
                        "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("report OK")


if __name__ == "__main__":
    main()
