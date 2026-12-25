"""Semantic 22-DoF functional hand posture library for Sharpa Wave hands.

Joint ordering matches `sharpa_control.py` and the official Sharpa Wave MJCF:
  [0..4]   thumb:  CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP
  [5..8]   index:  MCP_FE, MCP_AA, PIP, DIP
  [9..12]  middle: MCP_FE, MCP_AA, PIP, DIP
  [13..16] ring:   MCP_FE, MCP_AA, PIP, DIP
  [17..21] pinky:  CMC, MCP_FE, MCP_AA, PIP, DIP
"""

from __future__ import annotations

import numpy as np

POSTURE_DESCRIPTIONS: dict[str, str] = {
    "open": "五指自然张开，适合接近大物体或释放",
    "relaxed": "自然微屈预备态",
    "pinch": "拇指对食/中指精密对捏，适合捏取细小旋钮、试管或薄边",
    "hook": "四指弯钩、拇指收拢，适合勾拉凹槽/柜门/抽屉拉手",
    "poke": "食指笔直伸出、其余四指收拢，适合精准按压开关与按钮",
    "palm_push": "五指并拢伸直展掌，适合掌面平推柜门、推车或大器皿",
    "palm_cup": "五指微曲展掌成碗、拇指外展护边，适合翻掌朝上稳稳承托物体",
    "power_wrap": "五指包络握持，适合抓握圆柱瓶身、长柄或手柄",
    "tripod": "拇指+食指+中指三指对捏，适合搓转瓶盖与实验室旋钮",
}

# Neutral open baseline in degrees (used as interpolation anchor for `strength`).
_OPEN_DEG = np.array(
    [
        55.0, 2.0, -2.0, -4.0, 0.0,
        2.0, 1.0, 6.0, 4.0,
        2.0, 0.0, 6.0, 4.0,
        2.0, -1.0, 6.0, 4.0,
        0.0, 2.0, -2.0, 6.0, 4.0,
    ],
    dtype=np.float64,
)

POSTURES_DEG: dict[str, np.ndarray] = {
    "open": _OPEN_DEG.copy(),
    "relaxed": np.array(
        [
            78.0, 2.0, 6.0, -3.0, 8.0,
            16.0, 1.0, 28.0, 18.0,
            18.0, 0.0, 30.0, 18.0,
            20.0, -1.0, 32.0, 20.0,
            4.0, 22.0, -2.0, 32.0, 20.0,
        ],
        dtype=np.float64,
    ),
    "pinch": np.array(
        [
            95.0, 1.5, 10.0, -4.0, 12.0,
            24.0, 1.0, 64.0, 40.0,
            22.0, 2.0, 64.0, 38.0,
            12.0, 2.0, 38.0, 22.0,
            2.0, 10.0, 2.0, 32.0, 18.0,
        ],
        dtype=np.float64,
    ),
    "hook": np.array(
        [
            65.0, -2.0, 14.0, -4.0, 22.0,
            28.0, 0.0, 74.0, 56.0,
            30.0, 0.0, 76.0, 58.0,
            30.0, 0.0, 76.0, 56.0,
            6.0, 28.0, 0.0, 72.0, 52.0,
        ],
        dtype=np.float64,
    ),
    "poke": np.array(
        [
            86.0, -2.0, 22.0, -5.0, 30.0,
            2.0, 0.0, 4.0, 2.0,
            62.0, 0.0, 86.0, 62.0,
            66.0, 0.0, 88.0, 64.0,
            10.0, 66.0, 0.0, 86.0, 60.0,
        ],
        dtype=np.float64,
    ),
    "palm_push": np.array(
        [
            38.0, 0.0, 0.0, -2.0, 0.0,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0, 2.0, 2.0,
            0.0, 0.0, 0.0, 2.0, 2.0,
        ],
        dtype=np.float64,
    ),
    "palm_cup": np.array(
        [
            36.0, 18.0, 8.0, -4.0, 12.0,
            10.0, 4.0, 24.0, 20.0,
            11.0, 0.0, 26.0, 20.0,
            11.0, -2.0, 26.0, 20.0,
            6.0, 13.0, -5.0, 26.0, 20.0,
        ],
        dtype=np.float64,
    ),
    "power_wrap": np.array(
        [
            98.0, 0.0, 18.0, -5.0, 24.0,
            42.0, 1.0, 78.0, 54.0,
            44.0, 1.0, 80.0, 56.0,
            44.0, 0.0, 80.0, 56.0,
            10.0, 42.0, 0.0, 76.0, 52.0,
        ],
        dtype=np.float64,
    ),
    "tripod": np.array(
        [
            96.0, 2.5, 14.0, -4.5, 16.0,
            26.0, 2.0, 66.0, 44.0,
            28.0, -1.0, 68.0, 44.0,
            56.0, 0.0, 82.0, 54.0,
            8.0, 58.0, 0.0, 82.0, 52.0,
        ],
        dtype=np.float64,
    ),
}

POSTURE_NAMES: tuple[str, ...] = tuple(POSTURES_DEG)


def posture_angles_deg(name: str, strength: float = 1.0) -> list[float]:
    """Return 22-joint target angles in degrees for a named functional hand posture."""
    if not isinstance(name, str) or name not in POSTURES_DEG:
        raise ValueError(f"未知手型姿态: {name}，可选: {', '.join(POSTURE_NAMES)}")
    s = float(strength)
    if not np.isfinite(s) or not 0.2 <= s <= 1.5:
        raise ValueError("手型闭合强度需在 0.2..1.5 之间")
    target = POSTURES_DEG[name]
    if name in ("open", "palm_push") or abs(s - 1.0) < 1e-6:
        return target.round(2).tolist()
    blended = _OPEN_DEG + (target - _OPEN_DEG) * s
    return blended.round(2).tolist()
