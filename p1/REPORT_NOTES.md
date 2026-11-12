# P1 工作记录、运行手册与报告笔记

本文档记录当前代码改动、环境安装方法、实验配置、运行顺序以及后续报告需要收集的结果。

## 1. 当前状态

- 七个课程 TODO 已完成。
- 六组正式实验配置已创建。
- 当前工作机器没有安装项目 PyTorch 环境，因此尚未运行官方 checker、CPU smoke 或正式训练。
- 三个 `other` 学习率暂定为对应默认值的两倍；应先观察三个 default 实验，再决定是否保留。
- 正式实验计划优先在课程教师机器上运行，使用课程预装的 `/opt/dda5001/venv` 环境。

## 2. 已完成的代码改动

只修改了课程要求的七个 TODO，没有修改训练预算、评估算法、数据、scheduler 或 checkpoint 流程。

以下行号对应当前源码；后续如果在文件前部增删代码，行号可能移动，应以函数名和 TODO 名定位。

### 2.1 Causal mask：`model.py` 第 25–26 行

修改前：

```python
return torch.ones(size, size, dtype=torch.bool, device=device).tril(
    diagonal=todo("causal_mask.diagonal"))
```

修改后：

```python
return torch.ones(size, size, dtype=torch.bool, device=device).tril(
    diagonal=0)
```

作用：构造包含对角线的下三角 mask，当前位置只能看到自身及过去位置。

### 2.2 AdamW 学习率：`model.py` 第 252–253 行

修改前：

```python
optimizers = [torch.optim.AdamW(
    all_groups, lr=todo("optimizer_adamw.lr"), betas=betas, **extra_args)]
```

修改后：

```python
optimizers = [torch.optim.AdamW(
    all_groups, lr=learning_rate, betas=betas, **extra_args)]
```

作用：AdamW 使用配置传入的 `learning_rate`，不硬编码或额外缩放。

### 2.3 SGDM 学习率：`model.py` 第 259–261 行

修改前：

```python
optimizers = [torch.optim.SGD(
    all_groups, lr=todo("optimizer_sgdm.lr"),
    momentum=sgdm_momentum, nesterov=sgdm_nesterov)]
```

修改后：

```python
optimizers = [torch.optim.SGD(
    all_groups, lr=sgdm_learning_rate,
    momentum=sgdm_momentum, nesterov=sgdm_nesterov)]
```

作用：SGDM 使用配置传入的 `sgdm_learning_rate`，保留给定的 momentum 和 Nesterov 设置。

### 2.4 Muon 参数：`model.py` 第 278–282 行

修改前：

```python
auxiliary = torch.optim.AdamW(other_groups, lr=learning_rate, betas=betas, **extra_args)
muon = torch.optim.Muon(
    hidden, lr=todo("optimizer_muon.lr"), momentum=todo("optimizer_muon.momentum"),
    weight_decay=weight_decay, adjust_lr_fn='original')
optimizers = [auxiliary, muon]
```

修改后：

```python
auxiliary = torch.optim.AdamW(other_groups, lr=learning_rate, betas=betas, **extra_args)
muon = torch.optim.Muon(
    hidden, lr=muon_learning_rate, momentum=muon_momentum,
    weight_decay=weight_decay, adjust_lr_fn='original')
optimizers = [auxiliary, muon]
```

作用：Muon 使用配置传入的学习率和 momentum，同时保留原生 `torch.optim.Muon`、辅助 AdamW、`adjust_lr_fn='original'` 及 `[auxiliary, muon]` 顺序。

### 2.5 Next-token target：`train.py` 第 42–43 行

修改前：

```python
x = data[starts[:, None] + offsets]
y = data[starts[:, None] + offsets + todo("shifted_labels.offset")]
```

修改后：

```python
x = data[starts[:, None] + offsets]
y = data[starts[:, None] + offsets + 1]
```

作用：target 在原始 token 序列的位置上向后移动一格，而不是修改 token ID。

### 2.6 Optimizer step：`train.py` 第 47–55 行

修改前：

```python
for optimizer in optimizers:
    todo("optimizer_step")
```

修改后：

```python
for optimizer in optimizers:
    optimizer.step()
```

作用：梯度累积和裁剪完成后，每个提供的优化器按照列表顺序恰好更新一次。

### 2.7 Loss plotting：`plot.py` 第 15–23 行

修改前：

```python
ax.plot(todo("plots.x"), todo("plots.y"),
        label=label, marker='o', markersize=3, **line_options)
```

修改后：

```python
ax.plot(xs, ys,
        label=label, marker='o', markersize=3, **line_options)
```

作用：使用从 `metrics.csv` 提取的横纵坐标，同时保留标签、marker、线型和其他绘图参数。

静态检查结果：

- `git diff --check` 通过；
- 修改文件和六份配置均通过 Python 语法编译；
- `model.py`、`train.py` 和 `plot.py` 中不再存在可执行的 `todo(...)` 调用；
- 官方 `check_solution.py` 尚未运行，因为当前机器没有安装 PyTorch。

## 3. 教师机器环境激活与检查

教师机器已经预装课程环境，不需要运行 `uv` 或 `setup/setup-local.sh`，也不要在教师机器上重新安装 PyTorch。打开终端后先进入 `p1` 目录：

```bash
cd /home/ubt/Downloads/essay/hw/DDA5001-26Fall/p1
```

如果项目位于其他目录，请把上述路径替换为教师机器上的实际项目路径。然后激活课程预装环境：

```bash
source /opt/dda5001/venv/bin/activate
```

`source` 只是在当前终端中选择已经安装好的课程 Python 环境，不会安装或修改软件。每次打开一个新终端都需要重新激活。

激活后检查正在使用的解释器：

```bash
which python
python --version
```

`which python` 应指向：

```text
/opt/dda5001/venv/bin/python
```

检查 PyTorch、CUDA、GPU 和原生 Muon：

```bash
python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name() if torch.cuda.is_available() else None); print('native Muon:', hasattr(torch.optim, 'Muon'))"
```

预期至少满足：

- PyTorch 版本不低于 2.9；
- `cuda available: True`；
- 能输出教师机器的 GPU 名称；
- `native Muon: True`。

如有任一项不满足，不要自行覆盖教师环境，应把完整输出交给教师或课程技术支持。

### 3.1 仅供个人工作站备用的安装方式

只有改回自己的工作站且不存在课程预装环境时，才在 `p1` 目录使用：

```bash
uv --version
bash setup/setup-local.sh cuda
source .venv/bin/activate
```

该备用脚本使用 `uv` 创建 `.venv` 并安装环境；不要在教师机器上执行。

## 4. 正式实验前的检查

先运行官方 checker：

```bash
python check_solution.py
```

只有看到 `PASS` 后才运行 CPU smoke。输出目录必须是一个不存在的新目录：

```bash
python train.py config/smoke.py --device=cpu --out_dir=checks/cpu
```

如果 `checks/cpu` 已存在，换一个新名字，例如：

```bash
python train.py config/smoke.py --device=cpu --out_dir=checks/cpu-02
```

不要通过修改 checker 来绕过失败。修复实际代码或环境问题后重新检查。

## 5. 六组实验设计

所有实验使用同一个 GPT-2 Medium、Shakespeare 字符数据、初始化种子、评估种子、token budget、warmup 和 cosine scheduler。实验变量只有优化器及其对应的 peak learning rate；`out_dir` 只用于隔离结果。

| Run | 配置 | 优化器 | Peak LR | 状态 |
| --- | --- | --- | ---: | --- |
| adamw-default | `config/adamw-default.py` | AdamW | 0.0003 | 未运行 |
| adamw-other | `config/adamw-other.py` | AdamW | 暂定 0.0006 | 未运行 |
| muon-default | `config/muon-default.py` | Muon | 0.01 | 未运行 |
| muon-other | `config/muon-other.py` | Muon | 暂定 0.02 | 未运行 |
| sgdm-default | `config/sgdm-default.py` | SGDM | 0.1 | 未运行 |
| sgdm-other | `config/sgdm-other.py` | SGDM | 暂定 0.2 | 未运行 |

固定设置：

```text
model_preset = gpt2-medium
block_size = 256
batch_size = 72
gradient_accumulation_steps = 1
max_tokens = 92160000
eval_interval = 500
eval_iters = 8
warmup_iters = 100
lr_schedule = cosine
lr_decay_iters = 5000
min_lr_ratio = 0.1
dropout = 0.2
weight_decay = 0.0
grad_clip = 1.0
seed = 42
eval_seed = 1729
dtype = auto
compile = True
```

## 6. 第一阶段：先跑三个 default

三个 default 应顺序运行；一张 GPU 上不要同时启动多个正式实验。每个命令完成后确认对应目录中存在 `summary.json`，且其状态为 `completed`。

```bash
python train.py config/adamw-default.py
python train.py config/muon-default.py
python train.py config/sgdm-default.py
```

对应结果目录：

```text
runs/adamw-default
runs/muon-default
runs/sgdm-default
```

每个 `out_dir` 在启动前必须不存在，训练程序不会覆盖已有目录。

三个 default 完成后分别画图：

```bash
python plot.py --run-dir=runs/adamw-default
python plot.py --run-dir=runs/muon-default
python plot.py --run-dir=runs/sgdm-default
```

然后检查并保留以下文件：

```text
config.json
environment.json
metrics.csv
run.log
summary.json
best.pt
last.pt
loss_vs_tokens.png
loss_vs_train_seconds.png
```

把三个 default 的 `metrics.csv`、`summary.json`、`run.log` 和两张 loss 图交回分析。根据结果决定 three other 学习率：

- loss 下降平稳但较慢：可以保留或尝试两倍学习率；
- loss 明显振荡、上升或出现非有限值：应改成默认值的一半；
- 只修改当前优化器对应的学习率字段，其他参数保持不变。

## 7. 第二阶段：确认学习率后跑 three other

当前暂定命令如下。在分析三个 default 之前，不要直接开始这些正式训练：

```bash
python train.py config/adamw-other.py
python train.py config/muon-other.py
python train.py config/sgdm-other.py
```

对应结果目录：

```text
runs/adamw-other
runs/muon-other
runs/sgdm-other
```

确认最终学习率后，在本文档中把“暂定”改成最终值并记录选择理由。

## 8. 硬件设置与显存处理

教师机器应先使用课程提供的默认设置，并在第一个正式实验中观察峰值显存。最终报告中的 GPU、PyTorch、CUDA 和 dtype 信息以每个 run 自动保存的 `environment.json` 为准，不要凭个人工作站规格填写。

如果教师机器发生 OOM，先保留完整错误日志并联系课程方确认。若课程方允许使用 README 中记录的小显存适配，只使用以下统一方案：

```python
batch_size = 8
gradient_accumulation_steps = 9
eval_iters = 72
```

它保持有效训练 batch 和评估规模不变。如果使用该适配，六份配置必须全部采用相同设置；已经用默认设置完成的实验也需要重新运行。若 `torch.compile` 无法工作，可以对六组统一设置 `compile = False`。所有硬件适配都必须写入最终报告。

## 9. 待填写结果

### 9.1 原始实验结果保存在哪里

训练程序会自动把原始结果写入每组独立目录，不需要手动把数值写进训练代码：

```text
runs/adamw-default/
runs/adamw-other/
runs/muon-default/
runs/muon-other/
runs/sgdm-default/
runs/sgdm-other/
```

每个目录中用于填写报告的主要文件是：

- `summary.json`：最终指标、最佳验证 loss、训练时间、吞吐量和峰值显存；
- `metrics.csv`：step 0 到 step 5000 的 train/validation loss 轨迹和当时的学习率；
- `config.json`：该次实验最终实际使用的完整配置；
- `environment.json`：PyTorch、CUDA、GPU、dtype 和源码/数据哈希；
- `run.log`：训练过程、每次评估结果以及报错信息；
- `loss_vs_tokens.png`、`loss_vs_train_seconds.png`：单次实验曲线。

### 9.2 本文档中填写在哪里

训练完成后，在下面这张表中把相应行的 `TBD` 替换成真实结果。我收到六组结果文件后也可以自动读取并代填。

| Run | Best val loss | Endpoint val loss | Perplexity | BPC | Train time | Tokens/s | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adamw-default | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| adamw-other | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| muon-default | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| muon-other | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| sgdm-default | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| sgdm-other | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

表格各列与 `summary.json` 字段的对应关系：

| 表格列 | `summary.json` 字段 |
| --- | --- |
| Best val loss | `best_val_loss` |
| Endpoint val loss | `endpoint_scores.loss` |
| Perplexity | `endpoint_scores.perplexity` |
| BPC | `endpoint_scores.bits_per_character` |
| Train time | `train_seconds` |
| Tokens/s | `tokens_per_second` |
| Peak memory | `peak_memory_bytes`，报告中转换为 GiB |

除汇总表外，还要在三个 default 完成后记录 three other 学习率的选择依据；六组完成后再根据 `metrics.csv` 和图片填写曲线趋势、稳定性、收敛速度及 crossover 分析。这些文字结论放在最终报告中，本文档作为数据和写作底稿。

## 10. 六组完成后的绘图、采样和导出

先为三个 other 分别生成单次实验图，然后生成六组综合比较图：

```bash
python plot.py --run-dir=runs/adamw-other
python plot.py --run-dir=runs/muon-other
python plot.py --run-dir=runs/sgdm-other
python plot.py --runs-dir=runs
```

从有代表性的 checkpoint 生成一份文本样例，并记录所用 run 和 checkpoint：

```bash
python sample.py --checkpoint=runs/adamw-default/last.pt --tokens=400
```

这里的 checkpoint 路径只是示例，最终应根据六组结果选择并在报告中说明。

导出轻量结果：

```bash
python export_results.py --runs-dir=runs --output=results01.zip
```

`results01.zip` 必须尚不存在。最终将一份覆盖六组实验的报告 PDF 加入提交 ZIP，并在本地保留 checkpoints。

## 11. 最终报告清单

- 说明 causal mask、next-token labels、三种优化器构造、exactly-once step 和绘图实现。
- 记录 5090D、PyTorch/CUDA 环境和任何统一硬件适配。
- 比较每种优化器的 default 与最终 other 学习率。
- 分别按 prediction tokens 和 training seconds 比较三种优化器。
- 分析稳定性、收敛速度、训练/验证差距、endpoint 和 best checkpoint。
- crossover 只能依据实际记录的 evaluation points 判断；没有 crossover 也应如实说明。
- 加入一个代表性 Shakespeare 文本样例，并标明 run、checkpoint 和采样设置。
- 加入六组单独曲线、综合比较图、实验限制和最终结论。
