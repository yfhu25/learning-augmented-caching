# 学习增强缓存：复现与消融实验

研究 [Competitive Caching with Machine Learned Advice](https://proceedings.mlr.press/v80/lykouris18a.html)（ICML 2018），比较预测缓存中的标记保护、链长阈值、回退策略，以及时间回归与顺序学习。完整算法、推导和实验分析见 [技术材料.pdf](output/技术材料.pdf)。

## 实验设计

- 数据来自 [Cache-Coliseum](https://github.com/OptiSys-ZJU/Cache-Coliseum)，固定提交 `0fa822c347ffa65da0fd072f6d6a39902c867d93`。仓库附两份实验用 CSV，SHA256 见 `results/stage1_meta.json`。
- BrightKite：100 条序列，每条 2,100 次请求，主缓存容量 10；Citi：12 条序列，每条 25,000 次请求，主容量 100。每条序列独立回放，CSV 两列分别为序列 ID 和对象 ID。
- 基线为 OPT、LRU、随机 Marker 和 Blind；PM 使用标记保护，在未标记对象中按预测淘汰。比较阈值 $k$、$H_k$、$\ln k$ 及低阈值，检查随机与 LRU 回退。
- 原文式预测采用真实下次时间加噪与 PLECO。扩展实验使用相同 8 个历史特征，分别训练线性时间回归与成对排序模型，在 miss 时动态重算候选分数。
- 每条序列按 60% / 20% / 20% 划分训练、验证、测试；跨边界与右删失训练标签被排除。测试边界清空缓存，保留历史。分别调参从 $\{10^{-4},10^{-2},1\}$ 中按各策略的验证 miss 选择正则强度；回退变体沿用 PM-k 模型。
- 随机种子先在序列内平均；以序列为单位 bootstrap。主要指标为 miss 数、miss/OPT、回退比例及预热后的 CPU 摊销时间。

## 主要结果

分别调参后的测试 miss 数如下，BrightKite / Citi 各有 42,000 / 60,000 次测试请求：

| 模型与策略 | BrightKite | Citi |
| --- | ---: | ---: |
| 回归 Blind | 7,731 | 33,845 |
| 回归 PM-k | 8,191 | 36,770 |
| 排序 Blind | 7,745 | 33,815 |
| 排序 PM-k | 8,187 | 36,784 |

- 分别调参后，Blind 比 PM-k 少约 5.4%–8.1% miss；PM 相对原共享模型仅变化 −1 到 +9 次。在当前正则网格内，原先只按 Blind 选参不足以解释结果反转。
- 回归与排序表现接近。回归 Blind 相对 LRU 少约 8.08% / 12.07% miss，但不能归纳为排序目标稳定优于回归。
- PLECO 完整序列实验中，PM 未超过 LRU；将调和阈值回退改为 LRU，BrightKite 仅少约 0.031% miss，Citi 没有触发回退。
- 减少 miss 不等于端到端加速。当前回归 Blind 的串行盈亏 miss 代价约为 16.3 / 88.4 微秒，未测生产 I/O、吞吐或尾延迟。

本项目使用后续整理版数据，未逐数复现原论文表 2。分别调参属于此前已查看测试段上的后续诊断，Citi 只有 12 个序列统计单位，探索比较未校正。预测器、训练和冻结/动态接口尚未分开消融，不能确定反转的具体原因；也未进行神经网络、DAgger 或 RL 实验。

## 数据与代码

| 路径 | 内容 |
| --- | --- |
| `results/stage1.csv`、`stage2.csv` | 原始预测器、噪声、容量、阈值与回退的逐次回放 |
| `results/learned.csv`、`learned_tuned.csv` | 原始共享选参与分别选参的学习实验 |
| `results/models*.json`、`validation_grid_tuned.csv` | 模型参数及全部 24 个验证候选 |
| `results/summary*.csv`、`summary.json`、`comparisons.csv` | 汇总及配对置信区间 |
| `results/timing.csv`、`adversarial.csv` | 重复计时与坏预测构造负载 |
| `results/correctness.json`、`order_theory_check.json`、`source_audit.json` | 算法核验、有限状态理论核验及源实现审计 |
| `vendor/Cache-Coliseum/traces/` | 固定版本的两份请求 CSV |
| `src/` | 独立模拟器、参考实现、训练、统计与核验脚本 |

## 复现

原实验环境为 Python 3.14.5，依赖见 `requirements.txt`。实验使用 CPU，无需 GPU、Office 或文档排版工具。Numba 首次编译不计入专门的计时实验。

```bash
python -m pip install -r requirements.txt
python src/experiment.py
python src/stage2.py
python src/learned.py
python src/learned_tuned.py
python src/timing.py
python src/analyze.py
python src/check_order_theory.py
```

脚本会覆盖 `results/` 中对应结果。只需从已保存原始数据重建统计时，运行 `python src/analyze.py`。`timing.py` 应单独运行，避免其他计算影响结果；它测量离线 CPU 摊销开销，不是线上延迟。`learned_tuned.csv` 的 `seconds` 包含历史前缀回放，不能替代专门的计时结果。
