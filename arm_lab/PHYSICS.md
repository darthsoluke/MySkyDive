# M6 真实因果物理世界、可组合接触原语与原生控制核

## 一、20 件自由刚体与 5 类被动关节机构

主物理模型由 [wet.xml](wet.xml)、[dry_station.xml](dry_station.xml) 与 [wet_physics.xml](wet_physics.xml) 组成，统一在 [physical_catalog.json](physical_catalog.json) 注册，由 [physical_world.py](physical_world.py) 按名称解析，严禁硬编码 `qpos`/`ctrl` 偏移。

- **20 件自由刚体**：中央台 3 件（`block`, `jar`, `bottle`）+ 干燥台 17 件（`marker`, `vial_0..5`, 开口容器 `cup_6`, `cup_7`, `cylinder_8`, `cylinder_9`, `dish_10`, 砝码 `mass_11`, `mass_12`, 独立盖子 `cap_13`, 工具 `rod_14`, `fork_15`）。
- **5 类纯被动关节机构**（0 机构执行器，`nu = 58` 仅包含机器人 14 臂关节 + 44 灵巧手关节）：
  1. 滑轨抽屉 `dry_bench_4_top`（`drawer_x`, 290 mm 行程，内部放置自由刚体 `marker`）
  2. 铰链烘箱门 `oven_2_door`（`door_z`, 0–91.7°）
  3. 弹簧复位按钮 `button`（`button_z`, 5 mm 触发 / 1.5 mm 迟滞复位）
  4. 阻尼旋转旋钮 `dial`（`dial_z`, ±90°）
  5. 四轮导向转运车 `trolley`（`travel` + `suspension` + `spin_0` / `spin_1`，轮轴弧长与车体位移严格一致）
- **双渲染器零偏差同步**：[physical_render.py](physical_render.py) 保持既有 `poses.shape == (123, 12)` 契约，并独立同步物理刚体与机构到 Process A（DXR/OpenGL）和 Process D（ModernGL 3 路机器人相机）。

## 二、8 种可组合接触原语与因果护栏

[primitives.py](primitives.py)、[compliant_control.py](compliant_control.py)、[contact_planner.py](contact_planner.py)、[tool_control.py](tool_control.py) 与 [mechanism_observer.py](mechanism_observer.py) 实现统一生命周期（`Acquire → Plan → Approach → EstablishContact → Execute → Verify → Retreat → Complete`，失败回退 `Hold / Reobserve / Blocked / LostContact / Fault`）：

| 原语 | 物理能力 |
|---|---|
| `approach_contact` | 受控接近，触觉/腕力达到阈值即停 |
| `compliant_move` | 任务空间导纳控制（切向速度 + 法向力柔顺） |
| `apply_wrench` | 有界力/力矩反馈施加与超力制动 |
| `slide` | 滑轨抽屉推拉、转运车推动与真实行程校验 |
| `rotate` | 铰链柜门开关、阻尼旋钮双向旋转校验 |
| `insert` | 对准、柔顺下降、底面 ≥ 95% 重力承托确认（排除侧壁摩擦）后释放 |
| `support` | 左手持续扶持租约，允许右手并发 `pick` |
| `tool_use` | 实时重估手持工具末端位姿 $T_{\text{hand},\text{tool}}$，验证手指→工具→目标接触因果链且 0 手指直触目标 |

所有 26 个物理注册实体均禁止进入 `LabWorld.bind()`、`animate()` 或虚拟扫掠，且不向机构写入 `qpos` 或 `xfrc_applied`。抽屉关闭且未调用 `inspect` 观察前，[physical_context.py](physical_context.py) 自动遮蔽内部被遮挡物体，避免向 System 1/2 泄露上帝视角真值。

## 三、500 Hz 原生 Rust 计算核（`skydive-control-fast`）

[crates/skydive-control-fast](../crates/skydive-control-fast/src/lib.rs) 为零外部依赖纯 `std` Rust C-ABI 动态库，经 [control_fast.py](control_fast.py)（`ctypes` 零拷贝步长视图）在 Process C 中原生执行触觉聚合、接触图、碰撞位移证书与 AABB 裁剪、19-DOF WBC 及移动底盘接触速度补偿。默认 `MSD_CONTROL_BACKEND=native`，可显式设为 `python` 做差分核验（纯代数误差 ≤ $3 \times 10^{-15}$）。

## 四、离线复测命令

```powershell
cargo build --release --workspace --locked
cargo test --workspace --locked
python arm_lab/test_control_fast.py
python arm_lab/test_primitives.py
python arm_lab/test_drawer_task.py
python arm_lab/test_tool_use.py
python arm_lab/test_counterfactual.py
python arm_lab/test_primitive_preemption.py
python arm_lab/test_live_primitives.py
python arm_lab/test_physical_scenarios.py
```
