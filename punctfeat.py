"""标点特征构造（训练与推理共用）。

必须保证 train_punct_v5.py 与 make_final.PunctPredictor 使用**完全相同**的特征定义，
否则推理结果会失真。这里把特征抽成单一实现。

特征布局（总维度 19 + H）：
  基础特征 19 维：
    0  偏置 1.0
    1  min(句长,15)/15
    2  句长==7
    3  句长<=4
    4  句长>=10
    5  log((末字句末频次+1)/句末总数)
    6  log((末字句中频次+1)/句中总数)
    7  (末字句末频次+1)/(句末+句中+2)
    8  log(末字总频次+1)
    9  首字可起句（首字不在 nostart 集合）
    10 **前一句**标点为句号
    11 **前一句**标点为逗号
    12 **前一句**标点为问/叹
    13 有前句
    14 有后句
    15 末字是问叹号本身
    16 前句也是七言
    17 后句也是七言
    18 韵文段内奇偶位
  哈希特征 H 维：末字 / 前字末+末字 / 末字+后字首，各 +1

  关键设计：
    - 绝不能把「当前句的标点」放进特征（那是标签泄漏）。
      训练时若填入真实标点，模型会学成"直接读答案"，
      推理时该维度为 0 -> 输入分布外 -> 预测退化（曾表现为问号泛滥）。
    - 用「前一句的标点」代替：推理时第二轮迭代会用第一轮预测值填充，
      训练/推理结构一致，是合法的上下文特征。
"""
import math

BASE_DIM = 19


def hash_idx(s, H=4096):
    v = 0
    for ch in s:
        v = (v * 131 + ord(ch)) & 0x7FFFFFFF
    return v % H


def verse_parity(units, i):
    """本单元在「连续七言韵文段」中的序号（从 0 起）。

    弹词体例：韵文段内句读「，。」交替（实测《再生缘》相邻七字句
    「。→，」51.3% + 「，→。」43.8% = 95.1% 交替）。
    段内**首句**多为「。」（16266/15413 ≈ 51%），故相位由首句决定。
    非韵文段（前后都不是七言）返回 -1。
    """
    c = units[i][0]
    if len(c) != 7:
        return -1
    j = i - 1
    while j >= 0 and len(units[j][0]) == 7:
        j -= 1
    start = j + 1
    if i + 1 >= len(units) or len(units[i + 1][0]) != 7:
        return -1
    return i - start


def unit_features(units, i, stats, H=4096):
    """返回 (基础18维 list, 哈希键 list)。units = [(文本, 标点), ...]"""
    c, p = units[i]
    n = len(c)
    prev = units[i - 1][0] if i > 0 else ""
    prev_lab = units[i - 1][1] if i > 0 else ""
    nxt = units[i + 1][0] if i + 1 < len(units) else ""
    last = c[-1]
    first = c[0]

    end_c = stats["end"]; mid_c = stats["mid"]; freq_c = stats["freq"]
    nostart = stats["nostart"]
    fe = end_c.get(last, 0); fm = mid_c.get(last, 0)

    par = verse_parity(units, i)
    base = [
        1.0,
        min(n, 15) / 15.0,
        1.0 if n == 7 else 0.0,
        1.0 if n <= 4 else 0.0,
        1.0 if n >= 10 else 0.0,
        math.log((fe + 1) / stats["end_tot"]),
        math.log((fm + 1) / stats["mid_tot"]),
        (fe + 1) / (fe + fm + 2),
        math.log((freq_c.get(last, 0) + 1)),
        0.0 if (prev and first in nostart) else 1.0,
        1.0 if prev_lab == "。" else 0.0,      # 10 前一句标点（上下文，合法）
        1.0 if prev_lab == "，" else 0.0,      # 11
        1.0 if prev_lab in "？!" else 0.0,     # 12
        1.0 if prev else 0.0,
        1.0 if nxt else 0.0,
        1.0 if last in "？?！!" else 0.0,
        1.0 if (prev and len(prev) == 7) else 0.0,     # 16 前句也是七言
        1.0 if (nxt and len(nxt) == 7) else 0.0,       # 17 后句也是七言
        (par % 2) if par >= 0 else 0.0,               # 18 韵文段内奇偶位
    ]
    assert len(base) == BASE_DIM, len(base)

    keys = [last]
    if prev:
        keys.append(prev[-1] + last)
    if nxt:
        keys.append(last + nxt[0])
    return base, keys


def make_row(units, i, stats, H=4096, base_dim=BASE_DIM):
    """返回 {维度索引: 值} 的稀疏字典。"""
    base, keys = unit_features(units, i, stats, H)
    row = {}
    for j, v in enumerate(base):
        row[j] = v
    for k in keys:
        idx = base_dim + hash_idx(k, H)
        row[idx] = row.get(idx, 0.0) + 1.0
    return row
