# -*- coding: utf-8 -*-
"""《再生缘》三源对照体检。

源
--
  A. 陈端生精校本（D:\\文稿夹\\新书\\再生缘-陈端生.txt）  —— 人工精校，金标准
  B. NLC892 抄本 OCR（D:\\文稿夹\\新书\\再生緣_NLC892_抄本\\*.txt） 20 册
  C. CADAL_IA OCR（D:\\文稿夹\\新书\\再生緣全傳_CADAL_IA\\*.txt） 40 个（含重复）

要回答的问题
------------
  1. 三源是否**同一版本**（卷数 / 回数 / 回目标题能否对上）？
  2. OCR 的**字面丢字率**有多高（相对精校本）？
  3. 字形是繁是简？简繁混排程度？
  4. OCR 版能否承载「精校标点迁移」？
"""
import os, re, glob, json, collections, sys

BASE = r"D:\文稿夹\新书"
CHEN = os.path.join(BASE, "再生缘-陈端生.txt")
NLC = os.path.join(BASE, "再生緣_NLC892_抄本")
CAD = os.path.join(BASE, "再生緣全傳_CADAL_IA")

HAN = re.compile(r"[一-鿿]")
# 常见简体字（用于粗略估计简繁混排）
SIMP = set("这国对时会说过还东车马书门问间见风飞长马鸟龙凤鱼买卖贵贝页顶"
           "台风气电压广点爱众生产单双发变台叶号后向听启员军农汉艺节"
           "苏苏华严严学实宝宠审写宪宫宽宾对寻导将尔尘尧尴")
# 繁体高频字
TRAD = set("這國對時會說過還東車馬書門問間見風飛長鳥龍鳳魚買賣貴貝頁頂"
           "颱風氣電壓廣點愛眾生產單雙發變臺葉號後嚮聽啟員軍農漢藝節"
           "蘇華嚴學實寶寵審寫憲宮寬賓尋導將爾塵堯尷")


def load(p):
    return open(p, encoding="utf-8", errors="replace").read()


def han(s):
    return "".join(HAN.findall(s))


def zh_trad_ratio(s):
    h = HAN.findall(s)
    if not h:
        return 0.0, 0.0, 0
    t = sum(1 for c in h if c in TRAD)
    p = sum(1 for c in h if c in SIMP)
    return t / len(h), p / len(h), len(h)


def hui_titles(lines):
    """抽出 (回号, 标题) —— 兼容 '第一回 xxx' / '第一回　xxx' / '第一回xxx'。"""
    out = []
    for l in lines:
        s = l.strip()
        m = re.match(r"^第([0-9一二三四五六七八九十百零兩两]+)回[\s　　]*(.*)$", s)
        if m:
            out.append((m.group(1), m.group(2).strip()))
    return out


def juan_marks(lines):
    return [l.strip() for l in lines
            if re.match(r"^第[0-9一二三四五六七八九十百零兩两]+[卷卷]", l.strip())
            or re.match(r"^[卷卷][0-9一二三四五六七八九十百零兩两]+$", l.strip())]


def stats_lines(lines, tag):
    h = [HAN.findall(l) for l in lines]
    h = [x for x in h if x]
    n = sum(len(x) for x in h)
    return n, len(h)


def main():
    print("=" * 78)
    print("《再生缘》三源对照体检")
    print("=" * 78)

    # ---------- A. 陈端生精校本 ----------
    s = load(CHEN)
    lines = [l.strip() for l in s.split("\n")]
    hanA = han(s)
    tr, pr, nA = zh_trad_ratio(s)
    huiA = hui_titles(lines)
    juanA = juan_marks(lines)
    print("\n[A] 陈端生精校本")
    print("   汉字 %d   繁体字占比 %.1f%%  简体字占比 %.1f%%" % (nA, tr * 100, pr * 100))
    print("   回目行 %d 条  卷标记 %d 条" % (len(huiA), len(juanA)))
    print("   前 3 回:", huiA[:3])
    print("   后 3 回:", huiA[-3:])

    # 规范化：把「第七十八回　庆升平彩笔题成」的回号归一
    def hui_num(cn):
        D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}
        if cn.isdigit():
            return int(cn)
        if "百" in cn:
            a, b = cn.split("百")
            return (D.get(a, 1)) * 100 + (hui_num(b) if b else 0)
        if "十" in cn:
            a, b = cn.split("十")
            return (D.get(a, 1)) * 10 + (D.get(b, 0) if b else 0)
        v = 0
        for c in cn:
            if c not in D:
                return -1
            v = v * 10 + D[c]
        return v

    A_map = {}
    for cn, ti in huiA:
        v = hui_num(cn)
        if v > 0 and v not in A_map:
            A_map[v] = ti
    print("   归一回号: %d 个 (1~%d)" % (len(A_map), max(A_map) if A_map else 0))

    # ---------- B. NLC892 ----------
    print("\n[B] NLC892 抄本 OCR")
    fs = sorted(glob.glob(os.path.join(NLC, "*.txt")))
    B_han = 0
    B_hui = []
    B_all = []
    for f in fs:
        s = load(f)
        B_all.append(s)
        ls = [l.strip() for l in s.split("\n")]
        B_han += len(han(s))
        B_hui.extend(hui_titles(ls))
    sB = "\n".join(B_all)
    tr, pr, _ = zh_trad_ratio(sB)
    print("   20 册，合计汉字 %d" % B_han)
    print("   繁体字占比 %.1f%%  简体字占比 %.1f%%" % (tr * 100, pr * 100))
    print("   回目行 %d 条  前 3: %s" % (len(B_hui), B_hui[:3]))
    print("   含标点字符占比: %.3f%%"
          % (100.0 * sum(1 for c in sB if c in "，。？！；：、")
             / max(1, len(sB))))

    # ---------- C. CADAL ----------
    print("\n[C] CADAL_IA OCR")
    fs = sorted(glob.glob(os.path.join(CAD, "*.txt")))
    C_han = 0
    C_hui = []
    C_all = []
    seen = {}
    for f in fs:
        s = load(f)
        key = re.sub(r"^CADAL\d+\s*", "", os.path.basename(f))
        s2 = han(s)
        C_all.append(s)
        if key in seen:
            seen[key][1] += len(s2)
            seen[key][2] += 1
            continue
        ls = [l.strip() for l in s.split("\n")]
        C_hui.extend(hui_titles(ls))
        seen[key] = [len(s2), len(s2), 1]
    sC = "\n".join(C_all)
    tr, pr, _ = zh_trad_ratio(sC)
    print("   %d 个文件（去重后 %d 册）" % (len(fs), len(seen)))
    print("   合计汉字 %d（去重后 %d）" % (len(han(sC)), sum(v[0] for v in seen.values())))
    print("   繁体字占比 %.1f%%  简体字占比 %.1f%%" % (tr * 100, pr * 100))
    print("   回目行 %d 条  前 3: %s" % (len(C_hui), C_hui[:3]))
    print("   含标点字符占比: %.3f%%"
          % (100.0 * sum(1 for c in sC if c in "，。？！；：、")
             / max(1, len(sC))))

    # ---------- 覆盖率粗估 ----------
    print("\n[对照] 字面覆盖")
    print("   精校本 %d  vs  NLC %d (%.0f%%)  vs  CADAL %d (%.0f%%)"
          % (nA, B_han, 100.0 * B_han / nA, len(han(sC)), 100.0 * len(han(sC)) / nA))


if __name__ == "__main__":
    main()
