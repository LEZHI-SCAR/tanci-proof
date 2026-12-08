# -*- coding: utf-8 -*-
"""B-full 抗重启改造：生成半量训练集（23.8 万）。

背景：电脑强制重启两次丢全部训练进度（产物无 checkpoint——epoch 末才存）。
方案：train.txt 随机抽一半（23.8 万）作 train_half.txt，epoch_num=2（已是），
每 epoch 末（~2.6 天）存 latest/best checkpoint ⇒ 重启最多丢 2.6 天。
总等效训练量不变（半量×2 = 全量×1）。

用法：主环境 python build_half_train.py
"""
import random

random.seed(11)
lines = [l.strip() for l in open('work/ft_dataset/train.txt', encoding='utf-8')
         if l.strip()]
print('全量 %d 行' % len(lines))
half = random.sample(lines, len(lines) // 2)
open('work/ft_dataset/train_half.txt', 'w', encoding='utf-8',
     newline='\n').write('\n'.join(half) + '\n')
print('半量 %d 行 -> work/ft_dataset/train_half.txt' % len(half))
