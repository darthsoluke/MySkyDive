# MySkyDive · 机器人控制与数字验证

[![Native robot lab](https://github.com/darthsoluke/MySkyDive/actions/workflows/portable.yml/badge.svg)](https://github.com/darthsoluke/MySkyDive/actions/workflows/portable.yml)

MSD 把模型规划、视觉采集和关节控制分开。规划器按任务进度做决策，机械臂和灵巧手在本地执行，MuJoCo 用于验证运动和接触。真机适配器通过单独的本机进程工作，默认只读。模型无法开启硬件写入。

## 双臂与交接

在 WetLab 里选择琥珀瓶，输入「右手拿起它，交给左手，再放到 C 区」。执行轨显示当前持物手和交接阶段。模型只需提出交接目标，仿真控制器根据双手接触与竖直承载决定能否松开。实时模型通过 [双臂能力协商](arm_lab/LIVE_PROTOCOL.md) 启用扩展工具。传统 ArmLab 保留原有操作方式。

## 执行中改指令

仿真工作台支持文字插话。执行期间按 Enter 替换任务，Shift+Enter 追加，Esc 停止。执行轨和规划轨分别显示物理进度、模型状态与耗时。闭环模式下可独立开启「预取」，让确定性动作与下一次模型规划重叠。操作和费用说明见 [WetLab](arm_lab/WetLab.md)。

一次 GPT-6.3-Astra 三步仿真对照中，关闭和开启预取分别耗时 29.47 s 和 19.86 s。另一轮有一个请求未赶上动作边界。任务序列、请求计数和时间口径见 [实测记录](arm_lab/HARNESS.md)。

| 要做的事 | 入口 |
| --- | --- |
| 运行交互仿真 | [实验室操作](arm_lab/WetLab.md) · [G1 物理模型](arm_lab/wet_cell.py) · [Sharpa Wave](arm_lab/sharpa_control.py) |
| 接设备、相机、深度与标定 | [驱动协议](arm_lab/ROBOT_IO.md) · [机器人 SDK](arm_lab/robot_io.py) · [只读影子孪生](arm_lab/shadow_backend.py) · [视觉与世界模型](arm_lab/world_model.py) · [仿真驱动](arm_lab/twin_driver.py) |
| 查看闭环设计与实测 | [模型评测](arm_lab/HARNESS.md) · [因果物理世界](arm_lab/PHYSICS.md) · [可插拔技能策略](arm_lab/skill_policy.py) · [观测与反馈](arm_lab/agent_session.py) · [Rust 规划器](crates/skydive-runtime/src/lab.rs) |

## 在 macOS 和 Linux 运行

从 [GitHub Actions](https://github.com/darthsoluke/MySkyDive/actions/workflows/portable.yml) 的成功构建中下载对应架构的产物。解压外层文件，再展开内层归档以保留权限。Linux x86_64 在 Ubuntu 24.04 构建，需要桌面图形会话和 OpenGL 3.3。macOS 分 Apple Silicon（macOS 26 构建）和 Intel（macOS 15 构建），使用 OpenGL 4.1，应用以 ad hoc 方式签名，未公证。

从源码运行需要 Rust stable、Python 3.12 和平台编译工具。Ubuntu 先安装 [构建任务](.github/workflows/portable.yml) 中的音频和图形依赖，macOS 使用 Xcode Command Line Tools。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r arm_lab/requirements-portable.txt
cargo build --release --workspace --locked
python arm_lab/g1_app.py
```

执行 `bash arm_lab/build-unix.sh` 在 `dist/portable` 生成独立应用和归档。应用附带 Rust 命令行和配置界面。Windows x64 使用 `powershell -File arm_lab/build.ps1 -WetLab`，依赖 Python 3.13、Visual Studio C++、Windows 10.0.26100.0 SDK 和 DXR 1.1。三个系统共享关节、动作、视觉与规划接口。Windows 使用 [DXR](arm_lab/dxr/)，Linux 和 macOS 使用 [OpenGL](arm_lab/portable_render.py)。原桌面助手的屏幕采集、悬浮条和键鼠控制限于 Windows。

## 试运行

- 启动 MSD-WetLab，点击「演示」可离线完成样品称重和透光率测量。切换「任务台」可以试衣物、五指滚转或三阶魔方。相机由操作者控制。
- 联网规划可选 DeepSeek、ChatGPT 账号、OpenAI API 或 Gemini。模型读取仿真画面和反馈。独立设备监视器只在本机显示 RGB 和双臂遥测。
- 执行 `python arm_lab/robot_test.py --benchmark` 测本地协议往返，`python arm_lab/test_dexterity.py` 验证控制器经同一协议驱动数字样机。实际设备需提供厂商 SDK 适配器、标定、关节限位和独立联锁。

资源授权分别见 [G1 模型及改编资产 CC BY-NC-SA 4.0](arm_lab/LICENSE-GenieSimAssets.txt) 和 [Sharpa Wave Apache 2.0](arm_lab/sharpa/NOTICE.txt)。G1 资产带有非商业限制，生产部署前需要单独处理资产授权。重新转换时将 G1_120s 放在 `target/genie/G1_120s`，用安装了 usd-core 的 Python 执行 `arm_lab/import_g1.py`。

## Windows 桌面助手与基础 Arm Lab

MySkyDive 使用 Rust 编写，支持 GUI、CLI、终端界面和本地 MCP 服务。Gemini Live 模式在一次任务中复用一条 WebSocket 连接。画面采集、网络收发、语音和键鼠执行分别调度。执行动作期间仍可发送画面、接收模型事件和停止请求。

[MSD Arm Lab 操作说明](arm_lab/README.md) · [MuJoCo 场景](arm_lab/workcell.xml) · [MSD 控制入口](crates/skydive-runtime/src/arm.rs)

解压 Arm Lab 完整包，双击 `MSD-ArmLab.exe`。模型按步接收仿真画面与传感器，输出末端位移目标和开合指令。桌面版的 Live 开关不影响机械臂。实验提供手动、DeepSeek 单步、自动和实测回放模式。

## 快速开始

解压 Windows 发布包，双击 `Start-DeepSeek.cmd` 进入 DeepSeek V4.1 Flash 1214，双击 `Start-Duplex.cmd` 进入 Gemini 4 Live。从源码构建时使用下面的命令。

```powershell
cargo build --workspace --release --locked
.\target\release\myskydive-gui.exe --deepseek
```

两个启动器都以 Dry-Run 打开，默认步间延时为 0 ms。在左上角切换模型，编辑后按 Save 保存。DeepSeek 的 Ping 只发送合成图，并检查流式响应中有没有有效指令。

使用 Google 官方服务时，Gemini Live 可以使用已保存在 Google AI Studio 直连配置里的密钥。新机器请填写自己的密钥或设置 `GEMINI_API_KEY`。Windows 版 GUI 保存配置时使用当前用户的 DPAPI 保护 API 密钥和 MCP 令牌。旧版配置在下次保存时转换。共享配置请使用脱敏导出。

| 模式 | 画面 | 键盘和鼠标 |
|---|---|---|
| Dry-Run | 本地合成画面 | 模拟 |
| Observe | 真实主屏 | 模拟 |
| Live | 真实主屏 | 实际操作 |

选用云端视觉模型时，Observe 和 Live 会把主屏截图发给所选服务。第一次建议选择 Observe，输入“请圈出任务栏上的开始按钮，然后停止”。切换为 Live 后，普通移动鼠标不会暂停读屏、推理或打字。如果与自动鼠标动作冲突，程序让出指针，停稳 300 毫秒后自动重新观察。点击、滚轮、按键或在程序按住鼠标时介入会暂停任务。点“继续”后重新观察，双击 Esc 或点红色按钮会停止。确认弹窗出现时可以操作批准或取消按钮。

调节图标打开参数面板。Voice 默认关闭，勾选后仅在 Gemini Live 任务期间启用麦克风上行和语音播放，建议佩戴耳机。语音被打断时会停止当前操作。眼睛图标显示最新预览，时间线列出指令与耗时。需要看小字时可选择 HD。标注窗口在独立线程处理消息，任务结束后关闭。等待新画面超过 5 秒或检查控件超时会停止本轮，避免依据旧截图执行。

## 浏览器搜索与焦点

在 Live 模式下，明确要求上网查询时，如果 Chrome 已在前台或可复用，程序会优先用快捷键定位地址栏。已有普通网页时默认在新标签页开始，避免覆盖原网页。在新标签页焦点不在地址栏时，程序会先按 Ctrl+L，再读取地址栏状态。确认可编辑后才允许输入搜索词。输入后会核对实际内容，等待下一步指令。

点击前会分别核对窗口、页面和鼠标下的控件。若目标变化，旧动作会被丢弃，再看一次当前画面。仍不稳定时会提示等待页面稳定。只有需要键盘输入却没有找到可编辑控件时，才会提示将光标放入输入框。

## 接管、窗口限制与任务结果

- 在参数面板的「目标窗口」填写标题片段，例如 `Google Chrome`。标题不匹配时会暂停，点击前还要核对指针下的窗口和控件。这个选项限制操作对象。画面仍覆盖主屏，其他窗口里有隐私内容时请先收起。MySkyDive 会遮挡自己控制栏在上传画面中的区域。
- 任务运行时点「暂停」或直接接管键鼠，程序会释放按键、丢弃当前批次并关闭这段实时连接。手动完成登录或调整焦点后，点「继续」。任务目标和已完成的步骤保留在本次进程内，程序用新截图继续。检测到同一中断指令再次出现会停止重放。双击 Esc 是终止任务。
- 模型每次观察最多下发 5 条有效指令。一次点击、输入、快捷键等改变界面的操作会结束旧批次，允许跟随的显式等待或高清观察。后续输入要依据新画面。点击后的等待从动作落地开始计时，程序也会比较前台窗口、字段与局部画面。
- 新版使用 Windows UI Automation 读取焦点与字段状态。已有内容一致时跳过填写，非空普通字段需要任务中明确要求替换。长文本和替换使用控件写入，普通短文本按键输入。密码控件、已识别的登录和验证页面会暂停。自绘控件、远程桌面和部分浏览器页面可能不提供这些属性，无法核对输入目标时请手动处理。界面没有暴露的敏感区域仍需自行保护。
- 「已核实」需要本地证据，例如真实字段回读匹配，或创建公开 GitHub 仓库时，当前页地址、标题和 Public 标志符合目标。只收到模型的完成说明会显示「模型报告完成」，遇到提交待核实、登录、无进展、中断和上限分别显示对应状态。自动检查不会重新提交未核实的建仓请求。
- 每日操作轨迹在 `%LOCALAPPDATA%\myskydive\activity\YYYY-MM-DD.jsonl`。按 task 和 step 对齐观察、派发、执行、页面反馈、暂停及结束原因。轨迹记录控件类型、坐标、字符数和时间，不写截图、输入原文或密钥。显式请求的 CLI JSON 报告仍包含原任务和模型回复，分享前需要检查。

## 命令行

在解压目录内运行。DeepSeek 官方接口使用 `https://api.deepseek.com/chat/completions` 和 `deepseek-flash`。当前版本对应 [V4.1 Flash 1214](https://api-docs.deepseek.com/zh-cn/news/news261214/)，官方模型别名可能随服务更新。每步把最新截图随任务发出，边接收 SSE 边执行完整指令，关闭思考。详见[官方图片输入格式](https://api-docs.deepseek.com/zh-cn/guides/vision/)。

Windows 的 CLI 和 GUI 可以共用本机保存的官方 DeepSeek Key。CLI 显式设置的 `DEEPSEEK_API_KEY` 优先。要把当前环境变量中的 Key 加密保存到本机并选中该模型，可在 GUI 关闭时运行 `.\myskydive.exe configure-deepseek`。在其他电脑上需要另行配置密钥。

```powershell
.\myskydive.exe self-check
.\myskydive.exe agent "向下滚动" --provider mock:demo
.\myskydive.exe agent "查看浏览器当前页" --target-window "Google Chrome" --observe-only --json
.\myskydive.exe agent "在记事本的空白文档中输入 Hello" --live --overlay
.\myskydive.exe agent "帮我找到窗口里的搜索按钮" --observe-only --voice
.\myskydive.exe ui
.\myskydive.exe mcp
.\myskydive.exe mcp --http 18766
```

`agent` 默认选用 `deepseek:deepseek-flash`，加入 `--voice` 后默认改用 `gemini-live:gemini-4-live`，需设置 `GEMINI_API_KEY`。也可用 `--provider` 明确指定。未指定 `--live` 或 `--observe-only` 时使用合成画面。通过 `--max-steps` 限制回合数，`--step-delay-ms` 设置动作后额外等待时间。交互终端会请求本地批准。使用 JSON、stdio MCP 或无交互终端时，需要批准的动作暂停执行。远端 `session_resume` 无权批准。

MCP HTTP 只在 127.0.0.1 上监听，CLI 需要设置 `MYSKYDIVE_MCP_TOKEN` 或传入 `--token`。在 GUI 的 Activity 面板启动服务时，服务沿用启动时选择的桌面模式。Live 下先调用 `desktop_observe` 获取以图片像素表示的坐标，再调用 `desktop_act`。当返回 `observe_required` 时先重新观察，人工接管后需显式恢复并重新取图。停止后重新启动服务可开始新会话。

## 快捷键和中断

`hotkey win` 和 `press win` 均可按下并释放 Windows 键。组合键可以写成 `hotkey win+r`、`hotkey ctrl l` 或 `press ctrl+l`。键名无效时整组停止，避免只触发一半的组合键。收到被截断的流式响应时，已经完成的动作会保留，未收完整的指令会丢弃。

## 性能与数据流

- Windows 采集主屏使用 GDI，采集目标约 15 fps。消费者只保留最新帧。操作结束后会等到操作之后开始采集的新帧。
- Gemini Live 的任务首帧随请求发送，动作后的新截图随工具结果回传。后台视频每秒最多发送一张变化画面。语音输入按 20 ms 调度，16 kHz 单声道 PCM 上行、24 kHz PCM 下行。
- `--json` 输出的 `first_action_ms` 在任务层包含首次采集与建连，步骤层从该步开始推理计时。`observations` 统计观察次数，`steps_completed` 统计已完成的步骤，`paused_ms` 是暂停时间。`frames_captured` 是本地采集数，`frames_sent` 统计发出的视觉附件与视频帧。两者分别反映本地采集和模型上行。
- 滚动、标签切换和缩放等明确的短指令可以在本地执行。普通 HTTP/SSE 模型逐步请求推理。Gemini Live 和 OpenAI Realtime 使用持久 WebSocket。独立的 WebRTC 模块和本地信令网关供协议开发使用。
- 自动操作涉及支付、删除或提交时请留意确认提示。当前审查使用命令和文本规则，普通点击本身无法完整表达目标控件的含义。

## 构建与测试

```powershell
cargo test --workspace --locked
cargo check -p skydive-transport --features webrtc-native --locked
cargo build --workspace --release --locked
```

## Architecture & Workspace Layout

```text
myskydive/
├── Cargo.toml
└── crates/
    ├── skydive-protocol/         # Shared contract: SkydiveEvents/1, 33 commands, 34 symbolic hotkeys,
    │                             # 9 reasoning efforts, streaming DSL parser, dual-coord math & bitrate formula
    ├── skydive-media/            # Dual-tier 32x32 TileBudgetScaler (768/2048/4096), H.264 Annex-B dual SEI
    │                             # (Timing + View + EPB escaping), 112px MultiDisplayCompositor + peek +
    │                             # DisplayFrameFence, DXGI/GDI/Synthetic capturers, pure-uplink 48kHz audio + 6-state MicFsm
    ├── skydive-transport/        # POST /realtime/sd client, 6 WebRTC Field Trials parser, 0-RTT ReservationPool,
    │                             # Windows Proxy+TUN conflict diagnostics, RTCP SR->NTP mapper, 1024-pkt RTP ring,
    │                             # pre-negotiated dcid=0 channel, axum local gateway, optional `webrtc-native` (webrtc-rs 0.12)
    ├── skydive-input/            # Cursor kinematics (2600/5200 pt/s log calibration + fast teleport + accel curve),
    │                             # Win32 SendInput (SKYDIVE_INPUT_MAGIC tag) + 4 pointer backends, 34 symbolic hotkeys,
    │                             # 3-channel interruption + selective release + NACK + stale_context + double-Esc,
    │                             # reverse virtual focus router (Secure Input fallback), dual-stream executor (LiveTyping 0.25ms, ClickPacing, elapsed_credit)
    ├── skydive-overlay/          # Click-through topmost Win32 layered overlay (WDA_EXCLUDEFROMCAPTURE),
    │                             # 12-color palette, pure-Rust RGBA rasterizer, 12 vector/canvas primitives (max 32 canvases),
    │                             # 11 tools x 10 gestures raster ink engine (4x playback), streaming begin/delta/ready/cancelled previews
    ├── skydive-safety-storage/   # Sync two-tier safety stack (Tier-1 4-domain probe + Tier-2 review, 0.2308 threshold,
    │                             # secret redaction, irreversible confirm gate), HKDF-SHA256 + AES-256-GCM + Windows DPAPI,
    │                             # `*** Begin Patch` VFS engine, SQLite WAL (8 MiB blob cap, 7 MiB snapshot cap, lazy pagination)
    ├── skydive-providers/        # Read-only ~/.codex/auth.json loader, 12-vendor router (incl. Gemini 4 Neon),
    │                             # offline MockSkydiveProvider, SSE line-streaming adapter, Realtime WS, MCP server (6 tools)
    ├── skydive-runtime/          # Shared capture, control, interruption and MCP runtime
    ├── skydive-cli/              # Unified CLI/TUI binary `myskydive.exe` (run, agent loop, doctor, bench, gateway, mcp, ui)
    └── skydive-gui/              # Portable cross-platform GPU GUI `myskydive-gui.exe` (eframe/egui, Win/macOS/Linux)
```

## License

MIT OR Apache-2.0

## M4 实时机器人控制

仿真实验室底栏的「语音」每次启动默认关闭。开启后可独立选择 Gemini Live Duplex 1、Gemini 4 Live 或 OpenAI Realtime 2.1。实时观察与纠偏使用机器人头部画面，复杂任务交给原有深度模型。详见 [实时通道和本地停止](arm_lab/LIVE_PROTOCOL.md)。
