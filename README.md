# AeroNav｜有限视觉预算下的无人机主动感知与自主导航

**一架无人机、两道移动的门、八次深度拍摄机会。** 如果等到更接近门口再拍，位置预测可能更准，但留给无人机调整速度和高度的时间也更短。AeroNav 在六自由度仿真中研究无人机何时拍摄、如何利用迟到的观测，以及何时值得改变飞行动作。

[下载双轨迹回放](https://raw.githubusercontent.com/driver1895/UAV-assisted-Unloading-Optimization-Based-on-Reinforcement-Learning/main/research/results49k/index.html) · [最新实验报告](research/results49l/README.md) · [运行与复查](docs/reproduction.md) · [在线控制器](research/v4/twostep/live.py)

![同一时刻选择等待 400 毫秒和 3.05 米每秒的目标前速。只改变第二道门接下来的运动，左侧通过，右侧碰撞。](docs/flight.gif)

上图来自开发场景 **53000121**。首个决策前，两架无人机看到的画面、位置和速度完全相同。之后只改变第二道门的加速度，原来能通过的动作就会撞门。在[交互回放](research/results49k/index.html)里切换到「几何」，两边的成败还会互换。图中只显示门的正视投影，仿真按三维位置判定碰撞。这个例子展示了决策难点，整体表现见下方配对实验。

## 先运行一个例子

### 不装环境，直接看轨迹

GitHub 文件页显示 HTML 源码。点击文件页的 **Download raw file**，把文件以 `.html` 后缀保存，再用浏览器打开。每个回放都内嵌了轨迹与交互逻辑。单独下载可以操作页面，克隆仓库后还能跳转到相邻报告和结果表。

| 想看什么 | 从哪里开始 |
|---|---|
| 换一个动作能否避开碰撞 | [双门动作矩阵](research/results49c/index.html) · 在同一场景里切换两道门前的动作，查看完整飞行结果 |
| 什么时候该按下快门 | [最后一帧](research/results49g/index.html) · 对比等待 200 ms 与 600 ms，观察预测误差和飞行结局如何变化 |
| 上一帧的耗时能预测下一帧吗 | [时间戳实验](research/results49h/index.html) · 比较跨架次持续负载与单架次视觉队列 |
| 一个动作如何改变后面的选择 | [两步决策](research/results49i/index.html) · 先选等待和前速，再看末帧与反馈能否挽回局面 |
| 为什么更多观测仍会选错 | [同一过去，两种未来](research/results49k/index.html) · 切换门的后续运动，对照九组首动 |
| 新模型在哪里做得更好 | [校准与排序](research/results49l/index.html) · 固定 20% 干预率，切换各自选状态和固定同状态，再看在线阈值 |

### 只用 NumPy，复核 268,800 次仿真飞行

建议使用 Python 3.11。在虚拟环境中运行以下命令，无需 GPU、PyTorch 或 C++ 编译器。

```bash
git clone https://github.com/driver1895/UAV-assisted-Unloading-Optimization-Based-on-Reinforcement-Learning.git AeroNav
cd AeroNav
python -m pip install -e .
python scripts/check_results.py
```

[复查脚本](scripts/check_results.py)读取两批原始记录，逐布局核对控制器所选动作与实际飞行的结果，重算通关率、碰撞率、资源开销及成败互换次数。两批分别覆盖 **19,200 个布局 × 4 种策略** 和 **38,400 个布局 × 5 种策略**。复用同一布局使策略可以配对比较。飞行次数不能当成独立布局数。

### 用 CPU 跑一次动态双门仿真

```bash
python -m pip install -e ".[replay]"
python -m research.v4.dynamic.release --engine python --model tuned --seed 30007
python -m research.v4.dynamic.release --engine python --model height --seed 30007
```

两条命令加载同一套 [ONNX 飞控](research/results43/onnx/motion/)，第二条加入[高度修正](research/v4/dynamic/height.py)。两者都拍了 8 帧，视觉服务占用均为 1.42 s。原策略在 6.290 s 撞门，修正后在 8.445 s 到达。把种子换成 `30034`，结果正好相反。

这是早期双门模型的轻量示例。若要运行 PPO、编译 C++ 后端、复查完整置信区间，见[复现实验指南](docs/reproduction.md)。

## 系统怎样决策

| 环节 | 实现 |
|---|---|
| 飞行仿真 | [Python 参考实现](research/v4/flight.py) 与 [C++17 批量动力学](research/v4/dynamic/dynamics.cpp)以 200 Hz 积分，记录碰撞、越界、超时和实际终速 |
| 主动感知 | [深度检测](research/v4/dynamic/vision.py)与[相对门序跟踪](research/v4/dynamic/passage.py)处理已经交付的观测。相机预约每 100 ms 检查一次，一次只能处理一帧 |
| 预测与控制 | [GRU 跟踪预测](research/v4/replan/forecast.py)利用带时间戳的历史。飞控每 50 ms 更新指令，执行期间仍可能收到较早拍摄的图像 |
| 策略学习 | [PPO 训练](research/v4/dynamic/train.py)学习控制策略。[两步决策](research/v4/twostep/train.py)比较 PPO 与使用未选动作结果训练的反事实方法 |
| 评估 | [独立飞行与分支核对](research/v4/calibration/confirm.py)从起飞运行各策略，再从相同决策点展开候选动作，检查直接飞行与所选分支是否一致 |

在最新的八帧实验中，单帧服务耗时为 100、200 或 300 ms。剩余两帧并满足触发条件时，控制器在 **3 档等待 × 3 档前速** 中选一次首动。下一次决策再预约末帧，拿到有效图像后调整横向和高度。没有触发早期决策的任务也计入总通关率。

在线策略只能读取已交付的传感信息、自身运动和剩余资源。仿真器掌握未来门运动、服务时间和未选动作的结局，这些信息用于离线训练或评价。详见[场景生成](research/v4/twostep/world.py)及[决策接口](research/v4/twostep/policy.py)。

## 哪些改进经得起对照

不同阶段的运动条件、样本量和训练起点各异。每一行都在同一组任务内比较。

| 问题 | 配对实验结果 | 证据 |
|---|---|---|
| 门的位置变了，还能认对门吗？ | 换位组每种方案 7,680 次飞行。改用相对门序后，错门任务从 3,440 降到 0，通关率从 61.86% 升至 76.22%。标准组通关率下降 0.21 个百分点 | [4.9B 报告](research/results49b/README.md) · [回放](research/results49b/index.html) |
| 换预测器能否适应新运动？ | 保持原运动网络和调度，四类迁移运动平均通关率从 45.21% 升至 57.30%。原运动组下降 3.50 个百分点 | [4.9D 报告](research/results49d/README.md) · [配对区间](research/results49d/test_pairs.csv) |
| 最后一帧是不是越晚越好？ | 5,850 次可调整机会中，等 600 ms 比等 200 ms 净少通过 124 次。5,846 个有效预测的均方误差却降低了 0.01381 m² | [4.9G 报告](research/results49g/README.md) · [独立复验](research/results49g/latency/replication.csv) |
| 学习策略能否超过两步几何？ | 9,600 个新布局中，几何、PPO、反事实联合策略的八帧通关率分别为 61.583%、61.523%、61.490%。联合策略相对几何的 95% 差值区间包含零 | [4.9I 报告](research/results49i/README.md) · [策略比较](research/results49i/test_summary.csv) |
| 多给三次较早的观测会怎样？ | 19,200 个新布局中，历史组相对摘要组多救回 34 次几何失败，也多破坏 144 次几何成功，净少通过 110 次 | [4.9K 报告](research/results49k/README.md) · [逐项核对](research/results49k/confirm_audit.json) |

### 最新实验 · 预测更可靠，能多通过几次？

[4.9L](research/results49l/README.md) 在 38,400 个新布局上验证了五种策略。其中 23,347 个布局触发早期决策。**救回**指几何策略失败而新策略成功，**误伤**指几何策略原本成功而新策略失败。两者相减，得到相对几何多通过的次数。

| 在线策略 | 改变首动 | 救回 | 误伤 | 净增加 | 整程通关率 |
|---|---:|---:|---:|---:|---:|
| 两步几何 | 0 | — | — | 基准 | 61.737% |
| GRU 摘要 | 8,256 | 388 | 378 | +10 | 61.763% |
| 摘要加历史观测 | 9,248 | 448 | 692 | −244 | 61.102% |
| 校准历史模型的首选动作 | 1,062 | 11 | 10 | +1 | 61.740% |
| 联合排序 | 5,841 | 181 | 172 | +9 | 61.760% |

**离线固定干预次数时**，各方法都改动 4,669 次。联合排序比历史模型少误伤 307 次，也少救回 129 次，净改善 178 次。[等额计数](research/results49l/confirm_budgets.csv) · [配对区间](research/results49l/confirm_matched_ci.csv)

**在线独立决策时**，每次只能根据当前分数和预先锁定的阈值行动。联合排序比几何多通过 9 次，通关率差为 **+0.023 个百分点**，95% 配对区间为 **[−0.073, +0.120]**。现有证据不足以确认稳定优势，当前保留两步几何控制。[在线结果](research/results49l/confirm_summary.csv) · [区间](research/results49l/confirm_pairs.csv) · [验证协议](research/results49l/protocol.md)

![4.9L 概率校准与等额干预下的配对结果](research/results49l/evidence.png)

## 代码与数据导航

- [aeronav/](aeronav/) 提供基础环境、相机、几何基线和循环 PPO。命令行 `aeronav eval` 使用静态仓库场景。
- [research/v4/](research/v4/) 包含动态双门的物理后端、视觉队列、训练与决策程序。重点可读 [twostep](research/v4/twostep/)、[lookback](research/v4/lookback/) 和 [calibration](research/v4/calibration/)。
- [research/](research/) 中的 `results*` 按实验编号组织。前期实验选留代表性统计和回放。后期保留[两步决策](research/results49i/)、[几何回退](research/results49j/)、[短时历史](research/results49k/)与[校准排序](research/results49l/)的模型、协议、结果及所需的早期依赖。
- [tests/](tests/) 覆盖运动、观测、PPO 更新、布局隔离、动作选择和统计复查。[scripts/](scripts/) 提供轻量核查与首页动画生成工具。

**适用范围**　所有数字来自程序化仿真。视觉服务耗时是仿真中的队列参数，不能代表真实机载推理速度。实验采用固定朝前的目标偏航，尚未进行真机验证。
