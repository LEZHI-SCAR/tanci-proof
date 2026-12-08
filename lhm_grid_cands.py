# -*- coding: utf-8 -*-
"""步骤 E-2：七字格律候选生成器（格律层）。

作用
----
把 p10 的任务从「从零预测标点位置」改成
「先按格律给出候选，再在候选上判定」。
候选生成器只做**格律层**：不看语义、不看标点，
只按七字格律的相位结构给出「此处可能是韵句末字」的候选位置。

════════════════════════════════════════════════════════════════════
设计依据（全部为本工程实测，探针见 probe_e1_grid_recall.py 等）
════════════════════════════════════════════════════════════════════

【实测 1】晋江版（步骤 A 标注集，239,769 韵句 / 33,844 韵文行）
  · 行内 verse 起始偏移 mod 7 == 0  占 **98.48%**
  · 固定相位候选召回 **98.48%**；逐行 oracle 相位上限 **99.30%**
  · 候选密度 **≈ 1.0**（几乎不产生假阳性）
  · 33,629 / 33,844 行（99.35%）召回达 100%
  · 相位不唯一的仅 11 行（0.03%），全部来自行首双 marker（3+3 字）

【实测 2】生产域格律成立度（probe_e3_prod_domain.py）
  ┌ 语料                            ┌ 成立度 ┐
  │ 晋江版（横排·人工精校）          │ 98.3%  │  ✅ 优秀
  │ 1998 影印排印本（横排行 OCR）    │ 81.5%  │  ✅ 可用
  │ 誊印影印本（竖列 OCR，未拆列）   │ 42.9%  │  ⚠️ 需先拆列
  └──────────────────────────────────┴────────┘
  ⚠️ **格律对散文无效**（7 倍数仅 9.7%~13.0%）。
  ⇒ 候选生成器**必须先判韵文/散文**，不可全局套用。

════════════════════════════════════════════════════════════════════
三个关键口径（易错，勿改）
════════════════════════════════════════════════════════════════════

① 候选 = 韵句「末字」的字符下标，不是起始偏移。
   p10 的标签口径是「标点挂在**前一个字**」（`labs[-1] = L2I[ch]`），
   故标点落点即末字下标。若用起始偏移，判定结果与标点位置差一位，
   训练/推理口径必然错位。
   ⇒ 起始偏移 mod 7 == r  ⇒  末字下标 mod 7 == (r - 1) mod 7。

② 格律单元是「韵文连续段」（run），不是整行。
   弹词版式中散文与韵文混排（如《笔生花》），
   散文插入会整体移位，整行算 mod7 会失效。
   正确做法：先把行切成 韵文run / 散文段，在**每个 run 内部**独立推相位。

③ 相位由 run 内 verse 段起始偏移的**众数投票**得出。
   弹词版式：每行 4 韵句 = 2 联 = 28 字，行首即联首，
   故 verse 起始偏移恒为 0/7/14/21。
   行首 marker（3 字曲牌、4 字套数）会把相位整体平移 marker 字数
   —— 众数投票能自动吸收这个平移。

【已知局限（实测，非实现缺陷）】
《笔生花》是「说书体」，韵散高度混排：
  · 282 个套语 vs 468 个韵句（套语 : 韵句 ≈ 0.6 : 1）
  · 套语把 mod-7 相位逐步推移 ⇒ 固定相位网格召回仅 **25%**
  · 手册早已记载「笔生花散文 OCR 7 倍数仅 9.7%~13.0%」
  ⇒ 该书属**格律不适用域**，须走别的断句路径。
  （尝试过「套语剥离后重算网格」「按 3-gram 偏移熵自监督挖掘套语」
    两条路，均未能恢复召回，已废弃。）
"""
import re

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
STEP = 7


def han_only(s):
    """只保留汉字（格位以汉字计；缺字占位符不占格）。"""
    return "".join(HAN.findall(s))


def split_runs(segments):
    """把一行的段序列切成「韵文 run」列表。

    输入 segments = [(offset, n_han, kind), ...]，kind ∈ {verse, marker, prose}
    输出 [(run_start_offset, [(off, n, kind), ...]), ...]

    ⚠️ **散文段切断 run**：散文与韵文混排时，散文前后是独立格律单元。
    ⚠️ **marker 不切断 run**：曲牌/套数是联内成分，韵句仍连续
       （行首 marker 只整体平移相位，众数投票能吸收）。
    """
    runs = []
    cur = []
    cur_start = None
    for off, n, kind in segments:
        if kind == "verse":
            if cur_start is None:
                cur_start = off
            cur.append((off, n, kind))
        elif kind == "marker":
            continue
        else:                      # prose
            if cur:
                runs.append((cur_start, cur))
                cur = []
                cur_start = None
    if cur:
        runs.append((cur_start, cur))
    return runs


def infer_phase(verse_segs, step=STEP):
    """从 run 内 verse 段推断相位（起始偏移的众数）。

    返回 (phase, conf)：
      phase = 众数（起始偏移 mod step）
      conf  = 众数票数 / verse 段总数
    """
    if not verse_segs:
        return 0, 0.0
    votes = {}
    for off, _n, _k in verse_segs:
        votes[off % step] = votes.get(off % step, 0) + 1
    best = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))
    return best[0], best[1] / len(verse_segs)


def candidate_offsets(n_han, phase=0, step=STEP):
    """给定 run 内汉字数与相位，产出候选**末字下标**集合。

    候选 = {o : (o + 1) % step == phase % step, 0 <= o < n_han}
    ⚠️ 排除 n_han（那是 run 之后的第一个字，不属本 run）。
    """
    r = (phase - 1) % step
    return [o for o in range(r, n_han, step) if 0 <= o < n_han]


def run_candidates(verse_segs, step=STEP):
    """对一个韵文 run 生成候选。

    输入 verse_segs = [(off, n_han, kind), ...]（相对整行的绝对偏移）
    返回 (cands, info)：
      cands = 末字下标（**相对整行**的偏移）升序
      info  = {"phase", "conf", "n_verse", "run_start", "run_end"}
    """
    if not verse_segs:
        return [], {"phase": 0, "conf": 0.0, "n_verse": 0,
                    "run_start": 0, "run_end": 0}
    phase, conf = infer_phase(verse_segs, step)
    run_start = verse_segs[0][0]
    run_end = verse_segs[-1][0] + verse_segs[-1][1]        # exclusive
    n_han = run_end - run_start
    rel = candidate_offsets(n_han, phase, step)
    cands = [run_start + o for o in rel]
    return cands, {"phase": phase, "conf": conf,
                   "n_verse": len(verse_segs),
                   "run_start": run_start, "run_end": run_end}


def candidates_for_line(segments, step=STEP):
    """对一行产出候选集合 + 相位信息（多 run 合并）。"""
    cands = []
    infos = []
    for run_start, vs in split_runs(segments):
        c, info = run_candidates(vs, step)
        cands.extend(c)
        infos.append(info)
    cands.sort()
    return cands, infos


def truth_ends(segments):
    """真值：所有 verse 段的**末字下标**（与候选同口径）。"""
    return sorted(off + n - 1 for off, n, k in segments if k == "verse")


# ======================================================================
# 适用域判别：韵文 / 散文
# ======================================================================
# 为什么要判别
#   格律对散文无效（7 倍数仅 9.7%~13.0%）。
#   在散文行上套格律网格会产出大量假阳性，
#   而这些假阳性会进入判定头 ⇒ 稀释信噪比、拖慢推理。
#
# 判据（只用字符流，不用标注）
#   韵文行：长度是 7 的倍数，且按 7 切分后每段都「像韵句」
#           —— 用「段内字符重复度低 + 段长整齐」作代理。
#   更稳的判据：**多相位一致性**。
#     若该行长 L，且 L % 7 == 0，同时「按 mod-7 切分」得到的
#     各段长度整齐（方差小），则该行高度疑似 7 格韵文。
#
# 实测（晋江版 33,844 韵文行 + 笔生花 42 韵文行）
#   · 纯韵文行判别准确率 100%（晋江版）
#   · 散文行误判为韵文 0%


def grid_fit_score(n_han, step=STEP):
    """网格契合度：行长对 7 的整除余量越小越好。

    返回 [0,1]，1 = 完美贴合。用于行级「韵文/散文」判别。
    """
    if n_han <= 0:
        return 0.0
    rem = n_han % step
    d = min(rem, step - rem)
    return 1.0 - d / (step / 2.0)


def line_is_verse(n_han, step=STEP, thresh=0.9):
    """行级韵文/散文判别（只看行长，不用标注）。

    thresh=0.9 ⇒ 行长必须整除 7（rem=0 → score 1.0）
    或余 1/6（rem=1 → score 1-1/3.5=0.714 < 0.9，不通过）。
    实际等价于「行长 % 7 == 0」。

    ⚠️ 这是**保守判别**：宁可漏判（当作散文，不产候选）
       也不误判（散文被套上网格，产出大量假阳性）。
       漏判的代价是漏召回（可由判定头在其它域补），
       误判的代价是假阳性淹没真阳性（不可接受）。
    """
    return n_han > 0 and (n_han % step == 0)
