# MSD 双臂与 Sharpa Wave 接口

[`robot_io.py`](robot_io.py) 在本机通过子进程标准输入输出交换关节数据。构造对象不会启动进程，进入上下文或调用 `open()` 才启动指定的可执行程序。默认只读。接口不会发现设备、打开网络端口、启动相机或把自然语言和仿真动作翻译成硬件指令。

当前随附的 [`robot_test.py`](robot_test.py) 驱动只在内存中模拟收发。实际 G1 和 Sharpa 控制器需要单独实现匹配本机 SDK、关节零位、轴向、单位及安全联锁的受信驱动。

## 启动本地监看

从仓库根目录进入已装好依赖的 Python 环境。下面的命令只启动 [MuJoCo 数字样机](twin_driver.py) 和只读监视器。

```sh
python arm_lab/g1_app.py --driver "$(python -c 'import sys; print(sys.executable)')" --driver-arg arm_lab/twin_driver.py
```

驱动每收到一次 `read` 就向前推演一个 2 ms 物理步。使用 `python arm_lab/test_dexterity.py -v` 查看两侧肩关节和食指的指令与实际响应测试。写入只针对测试启动的仿真子进程。

监看支持以下参数。打包后可用可执行文件代替 `python arm_lab/g1_app.py`，macOS 位于包内 `Contents/MacOS/MSD-WetLab`。

- `--driver` 接受可信本机驱动的绝对路径。每个参数用一个 `--driver-arg` 传入，带短横线的参数使用 `--driver-arg=--参数名`。
- `--camera 0` 选取摄像头，或传本地录像路径。可单独使用，也可追加到驱动命令。两者同时启动时，界面只接收偏差在 ±35 ms 内的观测，对过期画面和遥测作提示。
- 监看只读，在本地显示。无论是否配置了模型，相机画面和设备控制权都不会自动交给模型。

## 本机验证

从源码目录 `arm_lab` 用安装了 NumPy 的 Python 运行。示例只启动内存模拟驱动。

```sh
python robot_test.py -v
python robot_test.py --benchmark
```

```python
import sys
from pathlib import Path
from robot_io import RobotIO

driver = [sys.executable, str(Path("robot_test.py").resolve()), "--mock"]
with RobotIO(driver, startup_ms=5000) as robot:
    sample = robot.read()
    print(sample.seq, sample.stamp_ns)
    print(sample.q[1, :7], sample.q[1, 7:])
```

基准先预热 50 次，再统计 2,000 次往返。第一组只读，第二组使用测试专用限位，将零位反馈原样发回内存模拟器并等待确认。计时含序列化、管道、调度和校验，不能代表实体伺服频率或硬实时保证。

## 数据与时间

- 关节数组为只读、连续的 `float64[2,29]`。第 0 行左侧，第 1 行右侧。角度 `q` 用弧度，速度 `dq` 用弧度每秒。每行索引 0–6 为 G1 的 Q1–Q7。其余 22 项按随附 Wave 模型顺序排列。

| 每行索引 | 关节 |
|---|---|
| 7–11 | 拇指 CMC_FE、CMC_AA、MCP_FE、MCP_AA、IP |
| 12–15 | 食指 MCP_FE、MCP_AA、PIP、DIP |
| 16–19 | 中指 MCP_FE、MCP_AA、PIP、DIP |
| 20–23 | 无名指 MCP_FE、MCP_AA、PIP、DIP |
| 24–28 | 小指 CMC、MCP_FE、MCP_AA、PIP、DIP |

- `JointState(seq, stamp_ns, q, dq, estop, enabled)` 是一次测量，`as_dict()` 返回可序列化字典。`read()` 同步读取一次新测量，`latest` 无阻塞地返回最近快照或 `None`。缓存快照可能变旧，调用者需查看采样时刻。
- `JointTarget(seq, stamp_ns, q)` 表示一个完整关节位置目标。`JointLimits(lower, upper, max_velocity)` 的三个数组均为同一布局。底层不对越界指令做截断。
- 时间基准由宿主的 [`time.monotonic_ns()`](https://docs.python.org/3/library/time.html#time.monotonic_ns) 提供。所有 `*_ns` 字段都是同一台机器同一时基的纳秒整数。反馈使用传感器采样时刻，目标使用目标生成时刻，确认使用驱动实际确认时刻。设备端的专用时钟须由驱动先换算，不可用 Unix 时间戳代替。状态序号和目标序号分别从正整数开始，各自严格递增。
- `LatestFrame.publish(image, stamp_ns)` 接收 `H×W×3` 的 `uint8` RGB，并创建连续只读快照。若省略时间戳，使用进入方法时的时间。`get(max_age_ms=100, after=0)` 只返回比 `after` 更新且未过期的 `Frame(seq, stamp_ns, image)`，否则返回 `None`。只保留最新一帧，图像不进入控制管道。相机和机器人状态通过时间戳关联。

## 视觉输入与时间同步

[`vision.py`](vision.py) 支持本地摄像头、本地视频和厂商 SDK 推送的 RGB 帧。摄像头和视频解码使用 `opencv-python-headless==5.1.0.95`。单独运行 `python vision_test.py -v` 会生成并读取短视频，用内存替身检查 USB 相机异常，不枚举或打开实体相机。

| 构造参数 | 输入与行为 |
|---|---|
| `Vision(index, width=1280, height=720, fps=60)` | 非负设备编号或纯数字字符串。显式打开后请求指定采集参数，实际像素尺寸以返回帧的 `image.shape` 为准。 |
| `Vision(path)` | 受信的本地视频文件，按文件帧率播放一次。可指定 `fps` 覆盖播放节拍。读至文件末尾时 `ended=True`。 |
| `Vision(mailbox)` 或 `Vision(None)` | 复用调用者的 `LatestFrame` 或新建邮箱。厂商 SDK 将 RGB 图像和时间戳传给 `camera.latest.publish(rgb, stamp_ns)`。 |

构造对象不会启动采集。使用上下文管理器或显式调用 `open()` 和 `close()`。OpenCV 在独立线程持续读帧，转换 BGR 到 RGB。首次打开等待第一帧，超时 5 秒，建议在工作线程内打开。打开失败时抛出 `VisionError`，运行中断开时将原因写入 `camera.error`。关闭会请求停止采集，后端阻塞超过 1 秒时返回并设置错误。应监看错误信息和帧龄，确认设备已释放。

以下示例只使用模拟驱动和一张内存生成的图像。模型或控制策略无需持有驱动进程的写权限。

```python
import sys
import time
from pathlib import Path
import numpy as np
from robot_io import RobotIO
from vision import Vision

driver = [sys.executable, str(Path("robot_test.py").resolve()), "--mock"]
with RobotIO(driver, startup_ms=5000) as robot, Vision(None) as camera:
    state = robot.read()
    camera.latest.publish(np.zeros((48, 64, 3), np.uint8), time.monotonic_ns())
    sample = camera.pair(state, max_skew_ms=30, after=0)
    if sample is not None:
        print(sample.frame.seq, sample.frame.image.shape, sample.state.seq, sample.skew_ms)
```

配对只取最新一帧，不阻塞、回放旧帧或插值关节状态。`after` 是已消费的帧序号。默认 `max_age_ms=100` 同时约束图像和状态的年龄。时间偏差 `skew_ms` 为图像时刻减去关节采样时刻。缺帧、过期、来自未来或偏差绝对值超过阈值均返回 `None`。OpenCV 时间戳取主机完成读取的时刻，包含设备缓存和传输延迟。文件时间戳反映本次回放时刻。需要曝光级对齐时，SDK 应提供换算到宿主单调时钟的曝光时间。

### 深度像素换算

`Calibration(fx, fy, cx, cy, camera_to_robot)` 需要已标定的相机焦距和主点（像素）以及从相机系到机器人参考系的 4×4 齐次刚体变换，平移以米计。`calibration.to_robot(u, v, depth_m)` 使用已去畸变、已配准的 RGB 像素和实测光轴深度（米），返回机器人坐标系的 XYZ 米值，也支持广播数组。相机坐标轴向右、向下、向前。腕部相机随机器人运动时，需要使用图像采样时刻的外参。仅有彩色图像或缺少标定时，不能据此求出机器人三维位置。

## 驱动协议 v1

驱动由本地可信配置以绝对路径和独立参数启动，禁用 shell。标准输入每行一个 UTF-8 JSON 请求，标准输出每行一个响应，单行上限 16,384 字节，含换行。每行立即刷新。驱动日志不能混入标准输出。状态和目标数组以两行、每行 29 个有限数值编码。

每个请求均有 `v=1`、`id`、`op`、`stamp_ns` 和 `deadline_ns`。请求号在同一会话内递增，响应必须回显 `v` 和 `id`。驱动收到请求和实际提交前均须检查截止时间。一次只允许一个请求在途，禁用流水重试、重连重放及后台自动续期。

| 请求 op | 附加字段 | 响应 |
|---|---|---|
| `read` | 无 | `op="state"`，含 `seq, stamp_ns, q, dq, enabled, estop`，后两项为布尔值 |
| `enable` | `lease_until_ns` | 确认驱动已进入受监控的使能状态 |
| `heartbeat` | `lease_until_ns` | 确认在上一租期失效前完成续期 |
| `target` | `target_seq, target_stamp_ns, state_seq, q` | 确认中须精确回显 `target_seq` |
| `estop` | 无 | 确认收到停止请求，锁定本会话 |

除 `read` 以外的响应均为 `op="ack"`，附 `for`、`stamp_ns` 和布尔值 `accepted`。其中 `for` 等于请求的 `op`。成功时主机返回 `Ack(request_id, op, stamp_ns, target_seq)`。目标确认只表示驱动接受该目标，实际到位需读取新的测量。拒绝、错误应答、超时或断线均使会话失效，未确认目标的执行状态为未知。

## 使能、停机与职责边界

1. 默认 `allow_write=False`，只允许 `read`。写入会话要求显式传入 `allow_write=True` 和针对该设备的 `JointLimits`。驱动应默认断使能，并独立核查操作员许可和设备联锁。仿真关节范围、测试限位和模型建议均不可当作实体限位。
2. 显式使能需先读到新鲜、无急停且未使能的状态，再调用 `enable()`。等到新的 `read()` 确认设备已使能，才能提交目标。只有操作员持续授权时才显式调用 `heartbeat()`。发送目标和读取状态都不会延长租期。
3. 默认最大样本年龄 80 ms，单次交换超时 100 ms，操作员租期 100 ms。首次读取包含子进程冷启动，可单独指定 startup_ms。随后所有读写仍受 timeout_ms 约束，反馈新鲜度和操作员租期保持不变。每次写入取各项期限的最早值。`send()` 同时检查反馈、目标位置、实测速度，以及目标相对最新状态和上一确认目标的角度差除以时间差。目标时间必须晚于两者。驱动仍须独立检查位置、速度、制动、碰撞和命令新鲜度。
4. `estop()` 是写入会话的软件停止请求。正常关闭已使能会话时也会请求停止。若已有阻塞请求、租期失效、反馈过期或通信故障，主机会锁定会话并终止本地驱动，不能保证停止请求送达或设备已经停下。驱动及其下游控制器必须独立处理授权到期、进程消失、管道关闭和通信失联，执行设备定义的安全停止。不得仅靠 Python 线程或子进程存活实现安全停机。
5. `fault` 保存停止原因。已关闭或失效的对象不可重新使能。需要独立于本协议的硬件急停、安全防护和现场确认。机器人系统风险控制的背景资料见 [OSHA 工业机器人安全指南](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)。
