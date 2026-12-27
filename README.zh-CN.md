# DuplexRUA

**面向机器人智能体的实时全双工推理框架。**

[English](README.md) · [运行机制与 API](docs/runtime.md) · [Isaac Lab 配置](docs/isaac.md) · [贡献指南](CONTRIBUTING.md) · [BSD-3-Clause](LICENSE)

DuplexRUA 是一个受 Skydive 启发（**Skydive-inspired**）的 Python 框架。模型还在生成后续指令时，机器人就可以执行第一步。运动过程中，智能体能继续观察环境，用户也可以随时打断并更换目标。

[原语模式演示](https://zk-yue.github.io/DuplexRUA/?lang=zh#demo) · [增量模式演示](https://zk-yue.github.io/DuplexRUA/?mode=delta&lang=zh#demo) · [推理与视觉功能导览](https://zk-yue.github.io/DuplexRUA/?lang=zh#inference) · [仿真录像与逐轮指令](https://zk-yue.github.io/DuplexRUA/?lang=zh#experiments) · [离线打开双语讲解页](docs/index.html)

## 同一个任务，两种控制模式

**“把红块叠到绿块上。” → “改成抓蓝块。”** 两次 Isaac Lab 实验都在夹爪闭合前切换目标，最后都把蓝块叠在绿块上。看画面下方的指令和轮次，左侧由 Agent 规划抓放，右侧由 Agent 逐步修正末端位置和姿态。

![左侧 primitive 依次执行抓取和放置，右侧 delta 根据新观测多次调整运动目标](docs/previews/modes.webp)

这两次早期实验使用了任务专用提示词。两段录像按仿真时间对齐，以 2 倍速回放。`#` 是当前目标下的快速决策轮次，换目标后重新计数。左侧先结束，画面停在最终状态。两次实验的切换时刻和推理延迟不同，轮次仅描述这两次运行。

| | `primitive` 高层动作原语 | `delta` 六自由度增量 |
| --- | --- | --- |
| Agent 决定什么 | 抓哪个物块、放在哪里。控制器展开接近、下探、夹紧、抬升等动作。 | 根据最新画面和同期位姿，决定末端下一步平移多少、旋转多少，或单独控制夹爪。 |
| 怎样边想边动 | 每轮可生成 1～4 条指令。每解析出一条完整指令就入队，动作按序执行，模型可以继续生成。 | 每轮选一条动作。上一段运动还在进行时，新的移动目标就可以替换它。 |
| 什么时候要等 | 抓取成功才执行排队的放置。运动失败会丢弃同批后续指令，重新观察。 | `grip` 和 `done` 要等最近一次运动到位。若未到位，先修正运动。 |
| 怎么选 | 已有可靠抓放动作，希望 Agent 专注于任务顺序。 | 需要反复对准、追踪移动目标或直接调整姿态。 |

在 `delta` 模式下，模型用不同高度的夹爪中心投影核对前视图。相机已标定时，模型可用 `image_delta U V H center` 指定前视图像素和估计高度，向这个三维点移动一步。把 `center` 换成数值即可单独指定垂直位移。控制器扣除推理期间已走过的位移，再限制单步幅度，横向换向时缩小步幅。夹爪仍由模型单独控制。

在 `delta` 模式下，快层对每条慢层建议最多读取一次，跳过与当前位姿不符的建议。此时 Isaac 启动器为 DeepSeek 快慢层各保留一个短观测窗口，限制长任务重复发送的历史内容。[控制细节](docs/runtime.md#delta-control)

### 可选的空间观测

原语和增量模式都保留全局、腕部两路 RGB。默认使用 `--spatial-mode rgb`。选择 `depth` 会多给模型一张与全局 RGB 对齐的光轴深度图，选择 `cloud` 则把相机内外参和深度转换成世界坐标点云，再给模型看俯视高度图。两种空间模式下都可以在本地控制台点击全局画面，查询该像素的深度和世界坐标，下载同一帧的 16 位深度 PNG 和彩色 PLY 点云。[仿真启动示例](docs/isaac.md#front-camera-depth-and-point-clouds) · [标定与接口](docs/runtime.md#spatial-observations)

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

这次增量控制在换目标后共用了 29 轮，包括 26 次移动、2 次夹爪指令和 1 次 `done`。两种控制模式都支持中途抢占，也都在 `done` 后另做了一次视觉复核。控制模式决定每条动作有多细。当前版本在两种控制模式下都支持快慢并行推理。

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
| **Dual-Mode Reasoning · 双模式推理** | 快层根据最新画面生成动作。慢层用独立会话分析空间关系、预测运动、诊断错误，并把建议写入共享记忆。 |
| **Continuous Visual Feedback · 持续视觉反馈** | 参考实现持续采集桌前和腕部 RGB 图像，并配对同一时刻的机器人状态，供智能体在执行过程中取用。 |

[运行时](duplex_rua/runtime.py)负责管理目标、指令流和事件历史。模型与运动后端通过[两组接口](duplex_rua/interfaces.py)接入。堆叠和传送带共用[一套机器人提示词](duplex_rua/prompts.py)，控制模式决定动作格式。模型根据用户目标、双摄画面、机器人状态和动作历史判断下一步。控制器保留标定后的运动限制和动作原语默认参数。

### 快慢两层怎样协作

Isaac 启动器默认让快层和慢层同时看图。比如机械臂正在靠近目标时，慢层可以根据两次观测估计运动方向。快层无需等待，在下一轮读取最新有效建议，再用当前画面决定如何修正。慢层发现明确的紧迫危险时，可以请求立即中断运动和推理，保留夹爪指令。此后需要新指令才能继续。模型仍有推理延迟，实际设备需要独立的安全保护。

慢层默认每隔至少 3 秒发起一次请求，同时最多有一个请求。额外的图像推理会增加用量。用 `--planner-interval 5` 降低调用频率，或用 `--no-parallel-planning` 关闭慢层。`done` 后的视觉复核仍单独执行。控制台和[运行日志](docs/runtime.md#parallel-visual-planning)能看到慢层何时返回建议、快层在哪一轮读取，以及急停原因。

### 可选的任务理解阶段

启用 `--task-understanding` 后，**System 0** 用同一份提示词分析每条新指令和带时间戳的画面。它对照固定参照物，分别判断操作目标、周围物体和放置位置的运动。例如，抓起移动物块后，放到静止的底座上时就不再沿用抓取时的提前量。

- **目标静止**　按当前画面对齐，检查夹爪空间、姿态和支撑面。
- **目标稳定运动**　结合观测速度和预计接触时间，估计目标从最新一帧起会移动多远。
- **运动变化或证据不足**　保持安全间距，获取新画面重新判断。接触、遮挡或切换目标后也要重新判断。

默认的 `auto` 在每项任务开始时选择采样方式。普通工作台使用短片段。可复位的传送带仿真在带速非零时先完整观察一遍，停带等待摘要，再恢复开局执行。两种方式都只请求一次摘要，快慢层各读一次并用实时画面核对。

默认由独立的 Codex 会话（`gpt-6.3-astra`，高思考强度）分析，不设思考时限。如果快慢层使用 DeepSeek，按默认设置开启 System 0 会把图像和任务指令发给两家服务商。切换任务会取消旧观察。参见[启动命令](docs/isaac.md#test-initial-task-understanding)和[运行机制](docs/runtime.md#initial-task-understanding)。

## 作为 Python 包使用

```bash
python -m pip install .
```

安装包包含推理框架与 HTTP 控制台。示例、测试和机器人仿真环境随源码提供。在异步应用中接入机械臂与模型后，可以用以下方式切换任务。直接使用 `RuaRuntime(arm, model)` 时只运行动作生成和视觉复核。传入独立的 `RuaPlanner` 和 `RuaUnderstanding` 会话，可分别开启并行规划和 System 0。两项功能可以单独启用。

```python
from duplex_rua import RuaRuntime


async def redirect(arm, model, halfway, planner=None, understanding=None):
    runtime = RuaRuntime(arm, model, planner=planner, understanding=understanding)
    await runtime.start()
    try:
        await runtime.switch_command("Hover over red")
        await halfway.wait()  # 由机械臂或应用发出事件
        return await runtime.switch_command("Hover over blue", wait=True)
    finally:
        await runtime.aclose()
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

页面动图录制时使用了任务专用提示词。新版通用提示词及所选配置的成功率需要重新实验测量。仿真器提供的方块真值用于评估和实验触发，RUA 模型接收图像与机器人状态。独立的手动控制 API 使用 8765 端口，也会返回方块位姿。

## 使用范围与许可

本项目提供研究框架和仿真参考实现。接入真机前需要另行完成硬件适配、标定与独立安全控制。HTTP 服务未配置身份验证，建议仅监听本机回环地址。使用外部模型前请了解传输的数据范围。

项目原创代码采用 [BSD-3-Clause](LICENSE) 许可证。[第三方说明](THIRD_PARTY.md)列出了台架代码和资产的来源及条款。机器人模型从 NVIDIA 单独下载。
