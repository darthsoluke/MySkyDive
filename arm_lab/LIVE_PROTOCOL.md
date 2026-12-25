# 机器人实时通道 v1

启动 `myskydive lab-live`。每个进程承载一个语音会话。标准输入和输出为 UTF-8 JSONL，一行一个对象。所有模型使用内置服务地址。禁止在消息中附带密钥、令牌、代理或服务地址。Gemini 读取本机 MSD 配置或环境。OpenAI Realtime 只读 `OPENAI_API_KEY`。

## 启动与关闭

```jsonl
{"v":1,"op":"live_providers"}
{"v":1,"op":"live_open","live_id":"demo","generation":1,"model":"gemini-4-live","audio_mode":"off"}
```

`providers.models` 列出支持的模型，不代表凭据可用。等到 `connected` 后发送首个状态。忽略握手期间的 `stats`。示例中的时间和编号由本地控制端生成。

```jsonl
{"v":1,"op":"live_event","live_id":"demo","generation":1,"epoch":2,"action_id":1,"revision":0,"context_version":1,"text":"holding bottle"}
{"v":1,"op":"live_text","live_id":"demo","generation":1,"epoch":2,"action_id":1,"revision":0,"context_version":1,"text":"请观察当前状态"}
```

后续输入须带相同的六个标识字段。会话 ID 在进程内固定。每次重连递增 generation。机器人任务、动作和技能版本分别对应 epoch、action_id 和 revision。控制权、头部、托盘或持物变化后，用递增的 context_version 发送 live_event。接到 reconnecting 时撤销未完成调用，等下一次 connected 再发布状态。禁止将旧调用改写成新版本。

| 输入 op | 附加字段和行为 |
|---|---|
| live_frame | data 为头部 JPEG 的标准 Base64，可带 camera_id=head、frame_seq、capture_ns、calibration_id。保留最新帧，每秒最多一张 |
| live_audio | pipe 模式。data 为单声道有符号 PCM16 小端 Base64。Gemini 输入 16 kHz，OpenAI 输入 24 kHz |
| live_event | 更新本地上下文。Gemini 4 Live 和 OpenAI 接收文本摘要。Duplex 通过 observe 获取状态 |
| live_text | Gemini 4 Live 和 OpenAI 的离散指令。Duplex 只接受音频，停止词在本地处理 |
| live_tool_result | 原调用的六个标识、call_id、name 和对象 result。一次消费，取消后的结果无效 |
| live_interrupt | scope 为 speech、response、action、task 或 stop。pipe 调用方可传实际播放的 played_ms |
| live_close | 结束会话、释放设备并退出。输入 EOF 也结束进程 |

音频模式每次启动默认 off。pipe 不访问设备，接收 audio_out 的 24 kHz PCM16。device 在进程 L 内打开输入和输出，使用播放回调计时。Duplex 在音频开启且缺少输入时每 200 ms 补静音。直播画面只来自仿真传感器。

## 双臂与物理原语能力协商

默认工具集合包含 11 项。客户端可以在 `live_providers` 与 `live_open` 中声明 `capabilities`（支持 `bimanual` 与 `physical_ops` 任意组合），随后检查 `providers` 与 `connected` 回传的能力和工具列表：

| 能力组合 | 工具数量 | 新增工具 |
|---|---:|---|
| 默认（空） | 11 | 基础全双工工具 |
| `["bimanual"]` | 13 | `move`, `handoff` |
| `["physical_ops"]` | 19 | `approach_contact`, `compliant_move`, `apply_wrench`, `slide`, `rotate`, `insert`, `support`, `tool_use` |
| `["bimanual", "physical_ops"]` | 21 | 全部双臂与物理原语工具 |

```jsonl
{"v":1,"op":"live_providers","capabilities":["bimanual","physical_ops"]}
{"v":1,"op":"live_open","live_id":"dual","generation":1,"model":"gemini-4-live","audio_mode":"off","capabilities":["bimanual","physical_ops"]}
```

启用 `physical_ops` 后，`observe` 与 `live_event` 附带 `mechanisms`、`mechanism_revision`、`contact_revision`、`primitive`、`contact_result`、`support` 与 `visible_objects`。抽屉未打开且未 `inspect` 前，内部被遮挡的物体（如 `marker`）不会暴露在 `visible_objects` 或 `contents` 中，直接引用隐藏目标会被本地守卫拒绝。

双臂模式增加 `move` 和 `handoff`，并允许 `reach`、`move`、`track`、`amend`、`slow`、`hold`、`cancel_action`、`request_release` 指定 `arm`。交接的参数示例为 `{"object":"bottle","from":"right","to":"left","context_version":7}`，版本必须来自当前观测。

`observe` 提供 `left_tcp_mm`、`grasp_revision` 和 `handoff`。交接摘要包含 `owners`、`phase`、`release_permitted`，以及 `left` 和 `right` 各自的 `contacts`、`support_ratio`、`slip_risk`。承载比例取重力方向上的支撑分量。更换物体、持物手或交接阶段会刷新上下文并使旧工具失效。保持后重新观察，再以新调用 ID 发起相同方向的交接。

离线可将以下请求发给 `myskydive lab` 验证规划动作。该操作仅解析和校验，不调用模型或执行运动。

```jsonl
{"id":1,"op":"validate_plan","objects":[{"id":"bottle"}],"plan":[{"op":"handoff","object":"bottle","from":"right","to":"left"}]}
```

## 工具生命周期

tool_call 携带 call_id、name、arguments 和六个标识。模型在 arguments 中回传 context_version，桥接层先校验再移除。observe 可以用版本 0 查询当前版本。其余调用须匹配公布的版本。每一代最多记录 4096 个调用 ID，最多 64 个待决请求。accepted 表示进入请求处理流程，动作结果以控制端反馈为准。Duplex 和 observe 通过工具结果返回本地反馈，其他调用先回执，再发送完成事件。

默认工具为 observe、gaze、track、reach、amend、slow、hold、cancel_action、request_plan、request_release、report。单位为毫米和度。模型无法指定优先级、资源锁或相机窗口。request_plan 交由独立的深度规划器。request_release 仍须通过 Process C 的承托和新鲜观测检查。

输出类型还包括 transcript、tool_cancelled、interrupted、local_stop、stats、error、reconnecting 和 closed。普通打断清除待播放音频并取消相关待决工具，保留连接。speech 和 response 不改变物理任务。action 和 task 发出本地受控制动并撤销过期规划。stop 和停止词触发 local_stop，退出后需人工重新开启。

## 本地停止边界

Esc、停止按钮及独立文本「停止」「停下」「紧急停止」「Stop」「Emergency stop」可直接停止。普通人声活动只参与音频处理。声学关键词检测器可由 Rust 集成方通过 LiveAudio::open_with_detector 注入。发行源码没有内置声学识别权重，默认设备模式下不能保证断网时识别口述停止词。需要立即停止时请按 Esc。

## 离线验收

先运行 `cargo build --workspace --release --locked`，随后运行 `python arm_lab/test_live_bridge.py` 和 `python arm_lab/test_live_duplex.py`。前者使用实际 CLI 和本地工具分发，后者用确定性调用和模拟规划器驱动真实仿真进程 C、D。三种 WebSocket 回环用例位于 skydive-providers 的 live/tests.rs，只在测试构建中启用。
