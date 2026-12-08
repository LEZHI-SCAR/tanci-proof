# -*- coding: utf-8 -*-
"""《筆生花》回目重写 v11 —— **唯一可靠路径**。

数据来源只用一条链：
    底稿 unit 位置 (flow idx)
      -> 字符流锚点（848,976 个，间距中位 1 字）
      -> 成品行号

绝不直接在成品里做字符串搜索 —— 因为目录区也完整列了 32 回的首联，
字符串搜索必然混淆目录区与正文区（v10 的失败原因）。

底稿定位结果来自 plan_hui_v8.py 的 DP：
  - 23 回由「回号 unit + 首联 Jaccard」双证据确定
  - 9 回由「夹逼区间 + 首联搜索」确定
  - 32 回行号严格单调递增

本脚本：
1. 读 bsf_hui_v8_positions.json
2. 删除成品全部旧回号行
3. 在目标行插入规范回号行
4. 校验 32 回齐全且单调
"""
import os, sys, io, re, json

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

RE_HUI = re.compile(r"^\s*第([0-9一二三四五六七八九十百零兩两]{1,6})回\s*$")
CN = "零一二三四五六七八九"


def int_to_cn(n):
    if n <= 10:
        return "十" if n == 10 else CN[n]
    if n < 20:
        return "十" + CN[n - 10]
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


def cv(s):
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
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

    # 目标行（底稿 flow -> 成品行），并把每回的首联行也定位出来
    # 首联行 = 目标行往后 0..2 行中，首联 Jaccard 最高的那行
    from zhconv import to_simplified
    import re as _re
    HAN = _re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    lh = ["".join(HAN.findall(x)) for x in lines]

    def jac(a, b):
        if not a or not b:
            return 0.0
        sa, sb = set(a), set(b)
        return len(sa & sb) / float(len(sa | sb))

    # 目标回号行 = 底稿回号 unit 的位置；首联行 = 其后 0..3 行
    plan = []
    for v in range(1, 33):
        p = pos[str(v)]
        t = p["line"]
        cp = coup[v]
        best = (0.0, t)
        for dd in range(0, 4):
            j = t - 1 + dd
            if 0 <= j < len(lh) and len(lh[j]) >= 5:
                s = jac(lh[j][:16], cp[:16])
                if s > best[0]:
                    best = (s, j + 1)
        plan.append((v, t, best[1], round(best[0], 3), p["src"]))
        print("  第%2d回 目标行%-7d 首联行%-7d sim=%.2f  %s"
              % (v, t, best[1], best[0], p["src"]))

    # 校验：首联行应严格单调递增（这才是回目顺序正确的判据）
    cpl_lines = [x[2] for x in plan]
    mono = all(cpl_lines[i] < cpl_lines[i + 1] for i in range(31))
    print()
    print("首联行严格单调递增: %s" % mono)
    if not mono:
        for i in range(31):
            if cpl_lines[i] >= cpl_lines[i + 1]:
                print("   冲突: 第%d回首联行%d >= 第%d回首联行%d"
                      % (i + 1, cpl_lines[i], i + 2, cpl_lines[i + 1]))

    # ---------- 重建 ----------
    old = set()
    for i, l in enumerate(lines):
        if RE_HUI.match(l.strip()):
            old.add(i)
    print("删除旧回号行 %d 个" % len(old))

    # 在首联行前插入回号；若首联行的前一行已是（被删的）回号行则仍插入
    new_at = {}
    for v, t, cl, sim, src in plan:
        new_at[cl] = "第%s回" % int_to_cn(v)

    out = []
    for i, l in enumerate(lines):
        if i in old:
            continue
        if (i + 1) in new_at:
            out.append(new_at[i + 1])
        out.append(l)

    # ---------- 校验 ----------
    got = []
    for i, l in enumerate(out):
        m = RE_HUI.match(l.strip())
        if m:
            got.append((i + 1, cv(m.group(1)), l.strip()))
    nums = [g[1] for g in got]
    print()
    print("重建后 %d 行, 独立回号行 %d 个" % (len(out), len(got)))
    print("回次序列:", nums)
    ok = nums == list(range(1, 33))
    print("恰为 1..32 且有序: %s" % ok)
    for ln, v, t in got:
        print("   行%-7d %s" % (ln, t))

    if not ok:
        print()
        print("!! 校验未通过，不写入")
        return

    bak = target + ".bak_before_hui5.txt"
    io.open(bak, "w", encoding="utf-8").write("\n".join(lines))
    print()
    print("备份:", bak)
    io.open(target, "w", encoding="utf-8").write("\n".join(out))
    print("已写入:", target)


if __name__ == "__main__":
    main()
