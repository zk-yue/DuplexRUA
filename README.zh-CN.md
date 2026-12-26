# DuplexRUA

**面向机器人智能体的实时全双工推理框架。**

[English](README.md) · [运行机制与 API](docs/runtime.md) · [Isaac Lab 配置](docs/isaac.md) · [贡献指南](CONTRIBUTING.md) · [BSD-3-Clause](LICENSE)

DuplexRUA 是一个受 Skydive 启发（**Skydive-inspired**）的 Python 框架。模型还在生成后续指令时，机器人就可以执行第一步。运动过程中，智能体能继续观察环境，用户也可以随时打断并更换目标。

[原语模式演示](https://zk-yue.github.io/DuplexRUA/?lang=zh#demo) · [增量模式演示](https://zk-yue.github.io/DuplexRUA/?mode=delta&lang=zh#demo) · [仿真录像与逐轮指令](https://zk-yue.github.io/DuplexRUA/?lang=zh#experiments) · [离线打开双语讲解页](docs/index.html)

## 同一个任务，两种控制模式

**“把红块叠到绿块上。” → “改成抓蓝块。”** 两次 Isaac Lab 实验都在夹爪闭合前切换目标，最后都把蓝块叠在绿块上。看画面下方的指令和轮次，左侧由 Agent 规划抓放，右侧由 Agent 逐步修正末端位置和姿态。

![左侧 primitive 依次执行抓取和放置，右侧 delta 根据新观测多次调整运动目标](docs/previews/modes.webp)

两段录像按仿真时间对齐，以 2 倍速回放。# 是当前目标下的快速决策轮次，换目标后重新计数。左侧先结束，画面停在最终状态。两次实验的切换时刻和推理延迟不同，轮次仅描述这两次运行。

| | `primitive` 高层动作原语 | `delta` 六自由度增量 |
| --- | --- | --- |
| Agent 决定什么 | 抓哪个物块、放在哪里。控制器展开接近、下探、夹紧、抬升等动作。 | 根据最新画面和同期位姿，决定末端下一步平移多少、旋转多少，或单独控制夹爪。 |
| 怎样边想边动 | 每轮可生成 1～4 条指令。每解析出一条完整指令就入队，动作按序执行，模型可以继续生成。 | 每轮选一条动作。上一段运动还在进行时，新的移动目标就可以替换它。 |
| 什么时候要等 | 抓取成功才执行排队的放置。运动失败会丢弃同批后续指令，重新观察。 | `grip` 和 `done` 要等最近一次运动到位。若未到位，先修正运动。 |
| 怎么选 | 已有可靠抓放动作，希望 Agent 专注于任务顺序。 | 需要反复对准、追踪移动目标或直接调整姿态。 |

### 看一次换目标后的模型输出

**原语模式**在仿真第 1.17 秒切换目标。新目标的第 1 轮就给出下面两行，第 2 轮报告 `done`。像素坐标来自这次录像。

```text
pick_pixel 423 281 plane=top
place_pixel 327 281 plane=top
```

**增量模式**在仿真第 1.77 秒切换目标。下面是新目标的第 5、6、7 轮，每行来自一次独立观测。沿 Y 轴的修正量从 11 cm 缩短到 6 cm，接着沿 Z 轴下降 6 cm。六个数依次为 XYZ 位移（米）和滚转、俯仰、偏航增量（度）。

```text
move_delta 0 +0.110 0 0 0 0
move_delta 0 +0.060 0 0 0 0
move_delta 0 0 -0.060 0 0 0
```

这次增量控制共用了 29 轮，包括 26 次移动、2 次夹爪指令和 1 次 `done`。两种控制模式都支持中途抢占，也都在 `done` 后另做了一次视觉复核。控制模式决定每条动作有多细。快慢推理决定何时生成动作、何时核验结果，两种控制模式都用得到。

## 在 CPU 上复现排队与改向

只需 Python 3.10+ 标准库，在源码根目录运行。无需 GPU、模型密钥或 Isaac Lab。

```bash
./run.sh demo --compare
./run.sh demo
```

[对照示例](examples/interrupt.py)用脚本模拟模型和单轴机械臂，调用真实的 `RuaRuntime`。两次都从 Y = 0 移到 14 cm，先朝 8 cm 运动。观察走到 4 cm 时发生了什么。

- `primitive` 已收到第二条指令，但要等到 8 cm 才下发 14 cm 的目标。
- `delta` 从观测到的 4 cm 再加 10 cm，立即把目标从 8 cm 改为 14 cm。

单独执行 `./run.sh demo` 可观察用户更换任务如何中断模型和运动。示例都在 `outputs/demo/<session>/events.jsonl` 中记录事件，省略了相机和视觉复核。

## 全双工推理如何工作

| 核心能力 | 运行方式 |
| --- | --- |
| **Streaming Inference · 流式推理** | 在动作原语模式下，解析器收到一行完整指令就交给执行器，模型可以继续生成后续动作。 |
| **Asynchronous Execution · 异步执行** | 模型推理时控制循环持续运行。增量模式下，新目标可以随时修正正在执行的轨迹。 |
| **Real-Time Preemption · 实时抢占** | 新指令中断当前模型请求并替换待执行的动作。UR5 控制器在下一个控制周期保持实测位姿，并保留夹爪指令。 |
| **Dual-Mode Reasoning · 双模式推理** | `FAST_ACTION` 快速生成动作，`LOW_THINK_REFLECT` 用新观测核验结果，返回完成判定或下一步计划。 |
| **Continuous Visual Feedback · 持续视觉反馈** | 参考实现持续采集桌前和腕部 RGB 图像，并配对同一时刻的机器人状态，供智能体在执行过程中取用。 |

[运行时](duplex_rua/runtime.py)负责管理目标、指令流和事件历史。模型与运动后端通过[两组接口](duplex_rua/interfaces.py)接入。内置提示词、位姿范围和像素投影参考平面按 UR5 实验环境配置。

## 作为 Python 包使用

```bash
python -m pip install .
```

安装包包含推理框架与 HTTP 控制台。示例、测试和机器人仿真环境随源码提供。在异步应用中接入机械臂与模型后，可以用以下方式切换任务。

```python
from duplex_rua import RuaRuntime


async def redirect(arm, model, halfway):
    runtime = RuaRuntime(arm, model)
    await runtime.start()
    try:
        await runtime.switch_command("Hover over red")
        await halfway.wait()  # 由机械臂或应用发出事件
        return await runtime.switch_command("Hover over blue", wait=True)
    finally:
        await runtime.stop_current()
        await model.aclose()
```

[运行机制与 API](docs/runtime.md)介绍了指令格式、后端接口、HTTP 端点和延迟统计口径。

## UR5 参考实现与实验

参考环境采用 Isaac Lab、PhysX、UR5 和 Robotiq 2F-85。物理仿真频率为 120 Hz，控制循环目标为 30 Hz。模型按自身速度更新，实际仿真倍率受渲染开销和机器负载影响。

| 实验 | 默认控制模式 | 观察重点 |
| --- | --- | --- |
| 方块堆叠 | `primitive` 动作原语 | 比较接近物块时、抓起物块后和指定延迟后的任务切换。 |
| 传送带抓取 | `delta` 六自由度增量 | 持续修正轨迹，抓取移动中的方块，再放入指定区域。 |

![机械臂从传送带抓取移动中的绿色方块并放入标记区](docs/previews/conveyor.webp)

[配置 Isaac Lab 和支持图像输入的模型](docs/isaac.md)后，先下载并核验机器人模型，再从三条仿真命令中任选一条。前两条在相同的固定布局下演示抓前换目标，第三条追踪传送带上的绿块。两个场景都支持这两种模式。

```bash
./run.sh assets
./run.sh check
./run.sh rua --headless --scene stack --control-mode primitive --no-randomize --auto-demo --switch-trigger on_approach
./run.sh rua --headless --scene stack --control-mode delta --no-randomize --auto-demo --switch-trigger on_approach
./run.sh rua --headless --scene conveyor --control-mode delta --belt-speed 0.03 --auto-demo --target-color green
```

去掉 `--auto-demo` 可在[本地控制台](http://127.0.0.1:8770)手动下发任务、切换目标并查看双路画面。若只想验证物理仿真，可运行 `./run.sh stack --headless --no-randomize --order red,green,blue --demo`，无需模型服务。

页面动图来自已有仿真录像。仿真器提供的方块真值用于评估和实验触发，RUA 模型接收图像与机器人状态。独立的手动控制 API 使用 8765 端口，也会返回方块位姿。

## 使用范围与许可

本项目提供研究框架和仿真参考实现。接入真机前需要另行完成硬件适配、标定与独立安全控制。HTTP 服务未配置身份验证，建议仅监听本机回环地址。使用外部模型前请了解传输的数据范围。

项目原创代码采用 [BSD-3-Clause](LICENSE) 许可证。[第三方说明](THIRD_PARTY.md)列出了台架代码和资产的来源及条款。机器人模型从 NVIDIA 单独下载。
