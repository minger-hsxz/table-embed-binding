# table-embed-binding（初步开源）

[English README](README_en.md)

> **状态：探索性想法 + 单卡初步实验。**  
> 本包分享一个早期研究直觉，以及围绕「让表格 embedding 更在意**行列绑定**」的第一轮小规模试跑。  
> **不是**完整方法、**不是**训练路线图，也**不声称**结构绑定监督已经解决表格检索。

## 原理（简述）

两张表可以表头一样、单元格内容也差不多，但**谁和谁在同一行**不同，能回答的问题就不同。我们把这种「值归哪一列、属于哪一行」叫做**行列绑定**。

想法很简单：挑一个在表里只出现一次的值，故意改它的归属（例如和同行另一格对调，或把同列两行的值对调）。表面上看，表里还是那些词；正确关系却变了。再让 embedding 去排对：

1. 这个值现在该匹配哪一列？
2. 和它同一行的另一个字段现在是什么？
3. （若还能迁移）用自然语言问题去检索**整张预编码的表**时，归属被改乱的表应排在后面。

更细的直觉说明见 [`docs/idea.md`](docs/idea.md)；初步数字见 [`docs/pilot_notes.md`](docs/pilot_notes.md)。

相关基准：**[TCR-Bench](https://github.com/minger-hsxz/TCR-Bench-Open)**。

## 包内内容

```text
data/                     # 派生的 pilot 配对数据（见 DATA.md）
scripts/                  # 配对构造 + LoRA 训练/评测
adapters/                 # 三轮 pilot 留下的小型 joint LoRA
archived_results/         # 2026-12 跑次的清洗后指标摘要
docs/                     # 想法 + pilot 笔记（不含完整实验方案）
examples/                 # 示例启动命令
```

**不包含：**完整训练/评测*方案*、TCR-Bench / Real-TCR 语料、上游 NQ-Tables / Spider / BIRD 原始 dump。可选的自然问评测需自备基准路径（`scripts/eval_natural_retrieval.py`）；TCR-Bench 资源见上方链接。

## 环境

Python **3.9+**；LoRA pilot 需要一张 CUDA GPU。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

默认基座：`Qwen/Qwen3-Embedding-0.6B`  
可用 `--model /path/to/local/checkpoint`，必要时加 `--local-files-only`。

## 快速开始（复跑 NQ 短表 pilot）

```bash
bash examples/run_nq_pilot.sh
```

或：

```bash
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false \
python scripts/train_pilot.py \
  --data data/nq_binding_pilot.json \
  --output outputs/nq_pilot_rerun
```

用已发布适配器做 Spider/BIRD 长度面板评测：

```bash
bash examples/eval_length_with_released_adapter.sh
```

## 初步观感（勿过度解读）

在 NQ 留出短窗口上，很小的 joint LoRA 明显抬高了**局部**绑定配对正确率；**问题–整表**一侧相对纯整表对照几乎没有增量。长度对照与 TCR-Bench 自然问探针也**没有**干净的可迁移提升。详见 `docs/pilot_notes.md`。

## 许可

- 代码：MIT（`LICENSE`）
- `data/` 下派生 JSON：见 `DATA.md` / `NOTICE`（请遵守上游 NQ-Tables / Spider / BIRD 条款）

## 引用

若使用这些 pilot 产物，请在相关处引用 **[TCR-Bench](https://github.com/minger-hsxz/TCR-Bench-Open)**，并注明**本绑定训练包本身仅为初步探索**。
