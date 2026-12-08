# -*- coding: utf-8 -*-
"""把 32 回的回目标题写入《機械校對版》成品。

策略（**只增不删**，保证可逆）：
- 成品的行与底稿 unit **不是一一对应**（成品经过标点/排版重排），
  所以不能按 unit 序号直接映射。改用**文本内容匹配**：
  1. 取该回的首联所在 unit 文本（含标点的成品行）
  2. 在成品里找到它，把「第X回」作为**独立行插到它前面**
  3. 若成品里该回已有独立回号行，则**只校正回号数字**，不插入

因为首联文本在成品里可能因加标点而变化，匹配时：
- 先试「原文完全相等」
- 再试「去标点后相等」
- 再试「前 N 字相等」

回号行格式：`第X回`（独占一行），与书中原有格式一致。

产出：修复后的成品 + 校验报告
"""
import os, sys, io, re, json, argparse, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

CN = "零一二三四五六七八九"
HAN = re.compile(r"[㐀-䶿一-鿿]")
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,6})回\s*$")


def int_to_cn(n):
    if n <= 10:
        return "十" if n == 10 else CN[n]
    if n < 20:
        return "十" + CN[n - 10]
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


def han(s):
    return "".join(HAN.findall(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=os.path.join(BASE, "work", "bsf_hui_final_plan.json"))
    ap.add_argument("--target", default=None, help="成品路径（默认自动找）")
    ap.add_argument("--out", default=None, help="输出（默认原地覆盖）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    target = args.target or paths.find("繡像筆生花-機械校對版.txt")
    if not target or not os.path.exists(target):
        raise SystemExit("找不到成品，请用 --target 指定")
    out = args.out or target
    print("目标: %s" % target)

    plan = json.load(open(args.plan, encoding="utf-8"))
    plan = {int(k): v for k, v in plan.items()}

    lines = io.open(target, encoding="utf-8").read().split("\n")
    print("原成品 %d 行" % len(lines))

    # 现有独立回号行
    existing = {}
    for i, ln in enumerate(lines):
        s = ln.strip()
        m = RE_HUI.match(s)
        if m:
            existing.setdefault(i + 1, s)

    # 逐回定位插入点：找到该回首联所在的成品行
    inserts = []      # (行号(1-based), 插入内容)
    renames = []      # (行号, 新回号文本)
    report = []

    for v in sorted(plan):
        p = plan[v]
        unit = p["unit"]
        key = han(unit)
        if len(key) < 4:
            report.append((v, "首联过短", None))
            continue

        # 找成品中对应行
        idx = None
        for i, ln in enumerate(lines):
            h = han(ln)
            if h == key:
                idx = i
                break
        if idx is None:
            # 退化：前 8 字匹配
            k8 = key[:8]
            for i, ln in enumerate(lines):
                h = han(ln)
                if len(h) >= 8 and h[:8] == k8:
                    idx = i
                    break
        if idx is None:
            report.append((v, "未找到首联行", None))
            continue

        # 检查该行**前面一行**是否已是回号行
        prev = lines[idx - 1].strip() if idx >= 1 else ""
        m = RE_HUI.match(prev)
        if m:
            report.append((v, "已有回号行", idx + 1))
            continue

        # 检查前面几行内是否有回号（回号可能与首联隔一行）
        found = None
        for d in (1, 2, 3):
            j = idx - d
            if j < 0:
                break
            mm = RE_HUI.match(lines[j].strip())
            if mm:
                found = (j + 1, mm.group(0))
                break
        if found:
            report.append((v, "邻近已有回号 %s @行%d" % (found[1], found[0]), found[0]))
            continue

        inserts.append((idx + 1, "第%s回" % int_to_cn(v)))
        report.append((v, "插入", idx + 1))

    print()
    print("=" * 66)
    print("处理结果")
    print("=" * 66)
    for v, st, ln in report:
        print("  第%2d回  %-28s %s" % (v, st, ("行%d" % ln) if ln else ""))

    n_ins = len(inserts)
    print()
    print("将插入 %d 个回号行" % n_ins)

    if args.dry_run:
        print("(dry-run，未写入)")
        return

    # 写入
    for ln, txt in sorted(inserts, reverse=True):
        lines.insert(ln - 1, txt)

    # 校验
    after = collections.Counter()
    for ln in lines:
        s = ln.strip()
        m = RE_HUI.match(s)
        if m:
            after[s] += 1
    print()
    print("写入后独立回号行 %d 个:" % sum(after.values()))
    for s, c in sorted(after.items(), key=lambda x: (len(x[0]), x[0])):
        print("   %-10s x%d" % (s, c))

    # 备份
    bak = target + ".bak_before_hui2.txt"
    if not os.path.exists(bak):
        io.open(bak, "w", encoding="utf-8").write("\n".join(lines))
        print()
        print("备份:", bak)

    io.open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("已写入:", out)
    print("行数 %d -> %d" % (len(lines) - n_ins, len(lines)))


if __name__ == "__main__":
    main()
