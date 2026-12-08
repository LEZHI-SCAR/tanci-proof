# -*- coding: utf-8 -*-
"""D-⑦：从**本书自己的校记**反推「逐书字形政策」，用来判定正文里那些
**繁简同形/一对多**的歧义字（云/于/后/干/面/里/发/只/了/回/系/向/征/采/托/辟/划/准/游/占/几/台/丰/凶/岳/沈/折/群/麵/髮…）。

为什么需要它：
  opencc s2t 对这些字会**赌**一个繁体写法，而「赌错」= 改变字义
  （了→瞭、只→隻、划→劃、托→託…）。清刻本里这些字**本来就可能是那个形**。
  ⇒ 单靠 s2t 无法定案，必须看**本书的校记**：若整理本侧作 Y 且 s2t(X)==Y，
    说明本书该处刻的确实是 Y（X 是 OCR 误识或异形）⇒ 应还原；
    若整理本侧作 Y 而 s2t(X)!=Y，说明 X 是本书的俗寫/异体 ⇒ 应保留原形。

产出：
  work/ycy_glyph_policy.tsv   逐字政策（本书该怎么写）
  work/ycy_glyph_todo.tsv     仍无法判定者（须看图/人工）
"""
import os, re, csv, sys, collections, opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
BAK = os.path.join(BASE, "work", "delivered_backup_20261123_d76")
KAOJI_OLD = os.path.join(BAK, "玉钏缘-校記（雙源對校）.txt")
BODY_OLD = os.path.join(BAK, "玉釧緣-機械校對版.txt")
cc = opencc.OpenCC("s2t")

# 歧义字：s2t 会把它改成另一个字，但该字**本身也是合法繁体用法**（改了可能变义）
AMBIG = set("云于后干面里发只了回系向征采托辟划准游占几台丰凶岳沈折群麵髮准佔侷係兇劃嚮嶽幹幾後徵採摺於準瀋發瞭籲羣臺裏麪託闢隻迴")


def main():
    # 1) 从校记读出 (刻本字 X, 整理本字 Y) 的证据
    rx = re.compile(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」")
    ev = collections.defaultdict(collections.Counter)
    n = 0
    for ln in open(KAOJI_OLD, encoding="utf-8"):
        m = rx.match(ln.strip())
        if not m:
            continue
        a, b = m.group(2), m.group(3)
        if len(a) != 1 or len(b) != 1 or a == b:
            continue
        ev[a][b] += 1
        n += 1
    print("校记证据对：%d（涉及 %d 个刻本字形）" % (n, len(ev)))

    body = open(BODY_OLD, encoding="utf-8").read()
    cnt = collections.Counter(body)

    policy, todo = [], []
    for x in sorted(ev):
        if x not in AMBIG:
            continue
        c = ev[x]
        y_same = [(y, k) for y, k in c.items() if cc.convert(x) == y]
        y_other = [(y, k) for y, k in c.items() if cc.convert(x) != y]
        tot_same = sum(k for _, k in y_same)
        tot_other = sum(k for _, k in y_other)
        s2tx = cc.convert(x)
        if tot_same and not tot_other:
            policy.append((x, s2tx, tot_same, tot_other,
                           "还原为 %s（本书校记 %d/%d 条证据一致）" % (s2tx, tot_same, tot_same + tot_other)))
        elif tot_other and not tot_same:
            policy.append((x, x, tot_same, tot_other,
                           "保留原形 %s（本书校记 %d 条证据显示它是俗寫/异体，非 %s）" % (x, tot_other, s2tx)))
        else:
            if tot_same:
                policy.append((x, s2tx, tot_same, tot_other,
                               "倾向还原为 %s（%d 条支持 / %d 条反对，证据混合）" % (s2tx, tot_same, tot_other)))
            todo.append((x, s2tx, tot_same, tot_other,
                         "证据混合：%s" % "、".join("%s×%d" % (y, k) for y, k in c.most_common(6))))
        policy[-1] = policy[-1] + (cnt.get(x, 0),)

    print("\n★ 逐书字形政策（%d 字）" % len(policy))
    print("%-6s %-8s %-8s %-8s %-8s %s" % ("原字", "应写作", "支持", "反对", "正文次数", "依据"))
    for row in sorted(policy, key=lambda r: -r[5]):
        x, y, a, b, why, c = row
        print("%-6s %-8s %-8d %-8d %-8d %s" % (x, y, a, b, c, why))

    os.makedirs(os.path.join(BASE, "work"), exist_ok=True)
    p = os.path.join(BASE, "work", "ycy_glyph_policy.tsv")
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["原字形", "应写作", "证据_支持还原", "证据_支持保留", "正文出现次数", "依据"])
        for x, y, a, b, why, c in policy:
            w.writerow([x, y, a, b, c, why])
    print("\n写出", p)

    if todo:
        p2 = os.path.join(BASE, "work", "ycy_glyph_todo.tsv")
        with open(p2, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["原字形", "s2t会改成", "支持还原", "支持保留", "说明"])
            for row in todo:
                w.writerow(row)
        print("写出", p2, "（%d 字证据混合，须人工/看图）" % len(todo))


if __name__ == "__main__":
    main()
