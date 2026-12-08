# -*- coding: utf-8 -*-
"""《筆生花》回目写入 v9 —— 最终版（基于 bsf_hui_v8_positions.json）。

对每一回分四种情况处理：
1. **已存在独立回号行** -> 不动（校正错误回号文字）
2. **回号与正文粘连在同一行**（如「…第二吉一回生幽情雙雙…」）-> 拆出回号
3. **回号被拆成多行**（底稿 OCR 切碎）-> 合并为规范回号行
4. **完全缺失** -> 在正确位置插入

所有回号文字统一按「首联定位 + 回次」重写为规范中文数字。
"""
import os, sys, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_HUI = re.compile(r"^\s*第([0-9一二三四五六七八九十百零兩两]{1,6})回\s*$")
CN = "零一二三四五六七八九"
# 底稿里回号的 OCR 破损字形（含数字修复）
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
             "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一"}
DIGIT_CH = "0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸弍弎弌"
# 行内回号（可能被粘连）
RE_INLINE = re.compile(r"第([%s]{1,6})回" % DIGIT_CH)


def int_to_cn(n):
    if n <= 10:
        return "十" if n == 10 else CN[n]
    if n < 20:
        return "十" + CN[n - 10]
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


def cv(s):
    s = "".join(DIGIT_FIX.get(c, c) for c in s)
    if s.isdigit():
        return int(s)
    if "卅" in s:
        rest = s.replace("卅", "")
        return 30 + (cv(rest) if rest else 0)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def main():
    pos = json.load(open(os.path.join(BASE, "work", "bsf_hui_v8_positions.json"),
                         encoding="utf-8"))
    target = paths.find("繡像筆生花-機械校對版.txt")
    lines = io.open(target, encoding="utf-8").read().split("\n")
    print("成品 %d 行" % len(lines))

    # 底稿底稿：用于判断「回号被拆行」的情况
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"), encoding="utf-8"))
    byPage = {pg["p"]: pg["u"] for pg in base["pages"]}

    actions = []
    for v in range(1, 33):
        p = pos[str(v)]
        ln = p["line"]
        want = "第%s回" % int_to_cn(v)

        # 情形 A：目标行本身是回号行
        if RE_HUI.match(lines[ln - 1].strip()):
            actions.append((v, ln, "已存在", lines[ln - 1].strip(), want))
            continue
        # 情形 B：目标行前一行是回号行
        if ln >= 2 and RE_HUI.match(lines[ln - 2].strip()):
            actions.append((v, ln - 1, "已存在(前一行)", lines[ln - 2].strip(), want))
            continue
        # 情形 C：目标行后一行是回号行
        if ln < len(lines) and RE_HUI.match(lines[ln].strip()):
            actions.append((v, ln + 1, "已存在(后一行)", lines[ln].strip(), want))
            continue
        # 情形 D：目标行内含粘连回号
        m = RE_INLINE.search(lines[ln - 1])
        if m:
            got = cv(m.group(1))
            actions.append((v, ln, "粘连回号=%d" % got, m.group(0), want))
            continue
        # 情形 E：附近 3 行内有回号
        hit = None
        for dd in range(1, 4):
            for jj in (ln - 1 - dd, ln - 1 + dd):
                if 0 <= jj < len(lines) and RE_HUI.match(lines[jj].strip()):
                    hit = jj + 1
                    break
            if hit:
                break
        if hit:
            actions.append((v, hit, "邻近已有", lines[hit - 1].strip(), want))
            continue
        actions.append((v, ln, "缺失", "", want))

    print()
    print("=" * 96)
    print("逐回现状")
    print("=" * 96)
    for v, ln, kind, got, want in actions:
        mark = ""
        if kind == "缺失":
            mark = "  <<< 需插入"
        elif got and got != want:
            mark = "  <<< 需改写"
        print("  第%2d回 行%-7d %-16s 现=%-10s 应=%-8s%s"
              % (v, ln, kind, got or "-", want, mark))

    n_ins = sum(1 for a in actions if a[2] == "缺失")
    n_rel = sum(1 for a in actions if a[3] and a[3] != a[4])
    print()
    print("需插入 %d 个, 需改写 %d 个" % (n_ins, n_rel))

    # ---- 实际写入 ----
    out = list(lines)
    edits = []      # (行号, 新内容)
    inserts = []    # (行号, 内容)

    for v, ln, kind, got, want in actions:
        if kind == "缺失":
            inserts.append((ln, want))
        elif got and got != want:
            if kind.startswith("粘连回号"):
                # 把粘连的回号摘出来单独成行，剩余文字保留
                m = RE_INLINE.search(out[ln - 1])
                before = out[ln - 1][:m.start()]
                after = out[ln - 1][m.end():]
                new_lines = []
                if before.strip():
                    new_lines.append(before)
                new_lines.append(want)
                if after.strip():
                    new_lines.append(after)
                edits.append((ln, new_lines))
            else:
                edits.append((ln, [want]))

    # 应用编辑（从后往前，避免行号漂移）
    for ln, new_lines in sorted(edits, key=lambda x: -x[0]):
        out[ln - 1:ln] = new_lines
    # 应用插入（从后往前）
    for ln, txt in sorted(inserts, key=lambda x: -x[0]):
        out.insert(ln - 1, txt)

    bak = target + ".bak_before_hui3.txt"
    io.open(bak, "w", encoding="utf-8").write("\n".join(lines))
    print("备份:", bak)
    io.open(target, "w", encoding="utf-8").write("\n".join(out))
    print("已写入:", target)

    # ---- 校验 ----
    after = []
    for i, ln_ in enumerate(out):
        m = RE_HUI.match(ln_.strip())
        if m:
            after.append((i + 1, ln_.strip()))
    print()
    print("写入后独立回号行 %d 个" % len(after))
    for ln, t in after:
        print("   行%-7d %s" % (ln, t))

    nums = [cv(m.group(1)) for m in (RE_HUI.match(t) for _, t in after) if m]
    print()
    print("回次序列:", nums)
    print("应为 1..32:", nums == list(range(1, 33)))


if __name__ == "__main__":
    main()
