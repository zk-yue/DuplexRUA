# DuplexRUA

**面向机器人智能体的实时全双工推理框架。**

[English](README.md) · [运行机制与 API](docs/runtime.md) · [Isaac Lab 配置](docs/isaac.md) · [贡献指南](CONTRIBUTING.md) · [BSD-3-Clause](LICENSE)

DuplexRUA 是一个受 Skydive 启发（**Skydive-inspired**）的 Python 框架。模型还在生成后续指令时，机器人就可以执行第一步。运动过程中，智能体能继续观察环境，用户也可以随时打断并更换目标。

打开[中文交互讲解](https://zk-yue.github.io/DuplexRUA/)，拖动时间轴或点「中途换目标」，观察推理和运动怎样配合。克隆后也可以用浏览器打开 [docs/index.html](docs/index.html) 离线体验，无需安装仿真环境。

![桌前和腕部相机同步展示机械臂从抓红块切换到抓蓝块，最终把蓝块叠在绿块上](docs/previews/switch.webp)

**“把红块放到绿块上。” → “改成把蓝块放到绿块上。”** 仿真进行到 1.17 秒时，夹爪尚未闭合，机械臂从红块上方转向蓝块。左侧桌前视角可以看到路径变化，右侧腕部视角可以看到抓取过程。

## 先试一次中途换指令

在源码目录中运行以下命令。只需要 Python 3.10 或更高版本和标准库。

```bash
./run.sh demo
```

[示例](examples/interrupt.py)用脚本模拟模型输出和单轴机械臂，直接调用框架的流式解析、动作队列、抢占和事件记录。第一轮模型输出尚未结束，机械臂就开始向红色目标移动。走到一半，新指令让它从当前位置转向蓝色目标。

```text
goal.started      Hover over red
  arm             y = -0.060 m
goal.preempted    Hover over red -> Hover over blue
goal.started      Hover over blue
  arm             y = +0.140 m
goal.finished     Hover over blue completed
```

上面摘录了关键事件。打开 `outputs/demo/<session>/events.jsonl`，可以逐条查看模型分片、动作下发与执行结果的先后顺序。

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

[配置 Isaac Lab 和支持图像输入的模型](docs/isaac.md)后，先下载并核验机器人模型，再选择一个场景运行。两个场景默认使用同一个端口。

```bash
./run.sh assets
./run.sh check
./run.sh rua --headless --scene stack
./run.sh rua --headless --scene conveyor --belt-speed 0.03
```

在[本地控制台](http://127.0.0.1:8770)下发任务、切换目标并查看双路画面。若只想验证物理仿真，可运行 `./run.sh stack --headless --no-randomize --order red,green,blue --demo`，无需模型服务。

页面动图来自已有仿真录像。仿真器提供的方块真值用于评估和实验触发，RUA 模型接收图像与机器人状态。独立的手动控制 API 使用 8765 端口，也会返回方块位姿。

## 使用范围与许可

本项目提供研究框架和仿真参考实现。接入真机前需要另行完成硬件适配、标定与独立安全控制。HTTP 服务未配置身份验证，建议仅监听本机回环地址。使用外部模型前请了解传输的数据范围。

项目原创代码采用 [BSD-3-Clause](LICENSE) 许可证。[第三方说明](THIRD_PARTY.md)列出了台架代码和资产的来源及条款。机器人模型从 NVIDIA 单独下载。
