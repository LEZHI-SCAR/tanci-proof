# -*- coding: utf-8 -*-
"""**刻本「自身可读化」成品组装器**（《再造天》《玉钏缘》）。

输入
----
`build_jie_punct2.py --layout flow` 的产出（每行一句，含 `@@FILE<n>` 分节标记）。

输出
----
《书名-機械校對版.txt》体例：
  【機械校對版說明】 … 口径、来源、局限
  ————————————————————————
  第X回至第Y回（或 卷X上）　　← 分节标题（由源文件名解析）
  　　正文句行…

★ 定位（必须写清）：**没有排印本底本** ⇒ 这是「影印本自身的可读化初稿」，
  **不是对校本、没有校记**；质量定位低于《榴花梦-機械校對版》。
"""
import argparse
import collections
import json
import os
import re
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import book_registry as REG                # noqa: E402

HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、"

HEADER_TMPL = """【機械校對版說明】
本稿為《{title}》**刻本自身**的可讀化初稿（非對校本）。
　一、文字來源：{src_desc}；
　二、OCR 經**欄位切分 + 字格對齊**（自相關基頻定字距 + 頁內多欄聯合投票），
　　　逐欄辨識後串為**連續文本流**；
　三、斷句與標點由**標點模型**生成，並以**「7 字鏈」證據**（相鄰落點間隔恰為 7）
　　　補強韻文處的聯末判定；模型置信度不足者不作強行落點；
　四、**刻本本身無排印本底本可比對** ⇒ 本稿**沒有校記**，
　　　僅為影印原件的可讀化版本，**形近字與繁簡異體錯誤仍在**；
　　　引用前請核對原件。
仍屬機器識別，引用前請核對原件。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--src", required=True, help="build_jie_punct2.py 的产出（flow 布局）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--source-desc", default=None)
    a = ap.parse_args()

    sp = [x for x, _ in REG.build_registry() if x.name == a.spec]
    if not sp:
        print("★ 注册表里没有 spec=%s" % a.spec)
        return 2
    spec = sp[0]
    src = REG.DjvuSource(spec)
    files = src.list_files()
    titles = []
    for i, f in enumerate(files):
        info = REG.parse_filename(f)
        if info.get("hui"):
            t = "第%s回" % REG._cn2int(info["hui"]) if False else None
        titles.append(info)

    def sec_title(idx):
        # @@FILE<n> 的 n 是 **1-based** 的源文件序
        info = titles[idx - 1] if 0 < idx <= len(titles) else {}
        if info.get("hui") and info.get("hui_end"):
            return "第%s回至第%s回" % (CN(info["hui"]), CN(info["hui_end"]))
        if info.get("hui"):
            return "第%s回" % CN(info["hui"])
        if info.get("juan"):
            return "卷%s%s" % (CN(info["juan"]), info.get("juan_part") or "")
        return "第%d 節" % (idx + 1)

    # ---- 读入并分节 ----
    lines = [l.rstrip("\n") for l in open(a.src, encoding="utf-8")]
    secs = collections.OrderedDict()
    cur = -1
    for l in lines:
        if l.startswith("@@FILE"):
            cur = int(l[6:])
            secs.setdefault(cur, [])
            continue
        if l.strip():
            secs.setdefault(cur, []).append(l)

    n_han = 0
    n_p = 0
    pc = collections.Counter()
    out = [HEADER_TMPL.format(title=spec.title,
                              src_desc=a.source_desc or
                              "刻本掃描件（%s）" % os.path.basename(spec.source_dir))]
    for idx in sorted(secs):
        out.append("—" * 30)
        out.append(sec_title(idx))
        # ★ 卷首的**序／目次／牌記**（短行、低质量 OCR）单独标出，
        #   以免读者误当正文；其后才是正文。
        #   ★ 只取**开头连续至多 6 行**的短行（正文首行也常是短行，
        #     故必须有行数上限，否则会把正文开头误划进卷首材料）
        head = []
        body_lines = []
        for l in secs[idx]:
            nh = len(HAN.findall(l))
            if not body_lines and nh < 12 and len(head) < 6:
                head.append(l)
            else:
                body_lines.append(l)
        if head:
            out.append("（卷首：序／目次／牌記　—　此數行為原件卷首材料，OCR 品質較低）")
            for l in head:
                out.append("　　" + l)
        for l in body_lines:
            out.append("　　" + l)
            for ch in l:
                if HAN.match(ch):
                    n_han += 1
                elif ch in PUNCT:
                    n_p += 1
                    pc[ch] += 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")

    rep = {"spec": a.spec, "out": a.out, "n_sections": len(secs),
           "n_lines": len(out), "n_han": n_han, "n_punct": n_p,
           "punct_dist": {k: "%d(%.2f%%)" % (v, 100.0 * v / max(1, n_p))
                          for k, v in pc.most_common()},
           "sections": [sec_title(i) for i in sorted(secs)]}
    rp = a.report or os.path.join(BASE, "logs", "jie_product_%s.json" % a.spec)
    json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("成品：%d 节 / %d 行 / %d 字 / 标点 %d" % (len(secs), len(out), n_han, n_p))
    print("标点分布：%s" % rep["punct_dist"])
    print("  -> %s\n  -> %s" % (a.out, rp))
    return 0


def CN(v):
    """整数 → 中文数字（够用即可）。"""
    d = "〇一二三四五六七八九"
    if v is None:
        return ""
    if v < 10:
        return d[v]
    if v < 20:
        return "十" + (d[v % 10] if v % 10 else "")
    if v < 100:
        return d[v // 10] + "十" + (d[v % 10] if v % 10 else "")
    return str(v)


if __name__ == "__main__":
    sys.exit(main())
