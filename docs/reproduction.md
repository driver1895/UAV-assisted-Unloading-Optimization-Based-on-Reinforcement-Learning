# AeroNav 复查指南

所有命令都从仓库根目录执行。建议使用 64 位 Python 3.11 和独立虚拟环境。安装方式为可编辑安装，实验模块用 `python -m research.v4.…` 调用，数据和测试按仓库相对路径查找。

| 目标 | 最少依赖 | 执行内容 |
|---|---|---|
| 离线查看典型轨迹 | 现代浏览器 | 打开各实验的 `index.html` |
| 检查两批原始记录 | NumPy | 核对文件、分支、汇总和配对数 |
| 跑双门仿真 | NumPy、ONNX Runtime | 读取已有模型，实时计算动作 |
| 跑一轮 PPO | NumPy、PyTorch | 从头采样、训练、写入检查点 |
| 重算区间、运行完整测试 | NumPy、PyTorch、CMake、C++17 | 载入冻结模型，检查输入、预测和配对统计 |

## 1. 复查已保存的结果

```bash
python -m pip install -e .
python scripts/check_results.py
```

脚本读取 [4.9K](../research/results49k/confirm_audit.json) 和 [4.9L](../research/results49l/confirm_audit.json) 的审计记录。先验证文件摘要、布局编号和锁标记，再用 `root_row` 找出触发首动的布局。每个策略按 `*_choice` 选取自己的分支，未触发的布局保留父轨迹。逐项核对终局、终速、时刻、通过门数、拍摄与服务占用后，脚本重算点估计和配对胜负。成功时最后一行以 `OK` 开头。

| 文件 | 内容 |
|---|---|
| `protocol.md`、`lock.json` | 事先写下的选择规则和输入摘要 |
| `confirm_raw.npz` | 布局、分支、动作、逐次飞行结果。可用 `numpy.load(..., allow_pickle=False)` 读取 |
| `confirm_summary.csv` | 各策略在所有布局上的指标，包括未触发首动的任务 |
| `confirm_pairs.csv` | 策略 `arm` 减参照 `ref` 的配对差值。通关率差乘 100 即为百分点 |
| `confirm_budgets.csv`、`confirm_matched_ci.csv` | 4.9L 离线等额比较的计数和区间 |
| `confirm_audit.json` | 样本量、分支核对、结果文件摘要与验收结论 |

原始记录中的 `status` 取 1、2、3、4，依次表示成功、碰撞、越界、超时。物理时钟为 200 Hz。成功损失记 0，超时记 1，碰撞和越界的损失为终速平方除以 9。风险代价为平均损失的 75% 加最差 20% 样本平均损失的 25%。快速检查只读取已有记录，重新计算置信区间见第 4 节。

## 2. 让模型实际飞一次

```bash
python -m pip install -e ".[replay]"
python -m research.v4.dynamic.release --engine python --seed 30007 --model tuned
python -m research.v4.dynamic.release --engine python --seed 30007 --model height
python -m research.v4.dynamic.release --engine python --suite forecast --check --workers 2
```

这是 [4.3 的深度导航模型](../research/results43/onnx/motion/)，使用 Python 物理后端和 CPU 推理。末行跨四种环境条件抽取 8 个布局和 2 种策略，共 64 次重新飞行，逐项对照训练种子 0 的 [CSV 存档](../research/results43/forecast/test_tuned_0.csv.gz)。本次校验共 10,373 个控制步。只随精选版发布了 `tuned`、`height` 所需的模型和 `forecast` 对照数据。

| 默认场景 mixed_blocks | 原始策略 tuned | 高度修正 height | 两者拍摄次数与服务占用 |
|---|---|---|---|
| 30007 | 6.290 s 碰撞 | 8.445 s 成功 | 8 帧，1.420 s |
| 30034 | 8.425 s 成功 | 6.210 s 碰撞 | 8 帧，1.785 s |

将两条单次命令的种子换成 30034 可以看到相反结果。对 [5 份评估日志](../research/results43/forecast/) 按 `variant` 分组，`base` 成功 8,674 次，`learned` 成功 8,904 次。每组分母是 2,048 个条件 × 5 个训练种子，同一场景重复评估。

## 3. 从头运行一次短训练

```bash
python -m pip install -e ".[train]"
python -m research.v4.dynamic.train runs/ppo-smoke --engine python --n 3 --warm 1 --bc-epochs 1 --updates 1 --validate-every 0
```

这条命令演示动态双门环境的模仿预热、PPO 采样和一次参数更新。查看 `runs/ppo-smoke/train.csv` 中的步数、损失和策略变化，`policy.pt` 保存策略，`state.pt` 保存训练状态。短训练只验证流程。再次运行请换一个输出目录。研究报告的实验规模、模型和数据划分见对应阶段文档。

只安装 NumPy 时，还可在静态货架环境生成自己的回放。这里的控制器是几何基线，使用独立的简化动力学。

```bash
python -m aeronav eval --config configs/warehouse.json --scenes shelves --seeds 0 --modes normal shuffle burst --output runs/demo
python -m aeronav report runs/demo
```

用浏览器打开 `runs/demo/replay.html`。三组分别表示正常交付、分散漏帧与连续漏帧。

## 4. 编译与完整核查

4.9K 和 4.9L 的核查会递归检查早期模型、训练数据和动态库接口。使用 CMake 3.15 及以上版本和支持 C++17 的编译器。在 Windows 上可使用 Visual Studio 2022 的 C++ 桌面开发工具。以下命令从源码构建本机库。

```bash
python -m pip install -e ".[train]"
cmake -S research/v4/dynamic -B build/dynamic -DCMAKE_BUILD_TYPE=Release
cmake --build build/dynamic --config Release
cmake -S research/v4/timing -B build/timing -DCMAKE_BUILD_TYPE=Release
cmake --build build/timing --config Release
cmake -S research/v4/twostep -B build/twostep -DCMAKE_BUILD_TYPE=Release
cmake --build build/twostep --config Release
```

参考环境使用 Windows、Python 3.11.0、NumPy 2.3.5、PyTorch 2.8.0 CPU 和单线程计算。若需匹配版本，可在 Python 3.11 环境执行 `python -m pip install numpy==2.3.5 torch==2.8.0`。严格检查包含逐值比较，跨平台数学库、处理器或推理版本的差异可能影响末位浮点数。不要修改冻结文件来消除差异。

在 PowerShell 中设置单线程运行环境。

```powershell
$env:PYTHONUTF8='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
```

在 Bash 中可以改用 `export PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`。

```bash
python -m unittest discover -s tests
python -m research.v4.lookback.confirm --check
python -m research.v4.calibration.confirm --check
python -m research.v4.calibration.demo --check
```

两个 `confirm --check` 均读取保存的原始记录，复核预测与选择，并重算 10,000 次配对重采样区间。4.9L 的 `demo --check` 会实际重跑七组回放并核对页面内嵌数据。两批的工程验收结果都为 `False`，这表示候选方法未达到替代几何控制的条件。核查命令通过时退出码为 0。

完整拟合与重新仿真请参照 [4.9K](../research/results49k/README.md) 与 [4.9L](../research/results49l/README.md) 末尾的独立输出目录命令。归档中的短提交号来自实验开发历史，公开快照使用文件摘要追溯对应协议和输入。

## 5. 重画首页动图

```bash
python -m pip install -e ".[figures]"
python scripts/render_flight.py
```

使用 Microsoft YaHei 或 Noto Sans CJK 字体。脚本从 [4.9K 回放](../research/results49k/index.html) 读取布局 53000121 的已记录坐标，按正视方向投影，生成 [flight.gif](flight.gif)。为了便于观察，回放放慢了速度。图中时间来自仿真时钟。
