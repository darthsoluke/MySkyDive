"""G1 workbench, movable samples and docking markers, in scene centimetres."""

import itertools
from math import atan2, cos, degrees, hypot, pi, sin, sqrt


def build(scene):
    box, tube, finish = scene.box, scene.cylinder, scene.finish
    white = finish(0xE6EBEE, 0.34, 0.07)
    rubber = finish(0x151B22, 0.56)
    carbon = finish(0x252934, 0.31, 0.35)
    steel = finish(0x93A2AB, 0.26, 0.84, surface="brushed")
    aluminum = finish(0xBFC5C7, 0.235, 0.87, surface="brushed")
    visor = finish(0x111720, 0.12, 0.48)
    mint = finish(0x38FFCE, 0.24, 0, 2.7)
    amber = finish(0xFF893B, 0.24, 0, 3)
    cobalt = finish(0x1457AE, 0.295, 0.03, surface="polymer")
    teal = finish(0x038689, 0.34, 0.04, surface="polymer")

    scene.tag("bench", "中央实验台", "工作面高 790 mm，网格间距 50 mm。右臂在此抓取样品。")
    deck = finish(0x35414B, 0.292, 0.38, surface="slate")
    box((52, 14, 76.4), (49, 108, 4.4), aluminum, soft=True)
    box((52, 14, 78.4), (48.5, 107, 1.1), rubber, soft=True)
    box((52, 14, 78.86), (45, 103, 0.28), deck, soft=True)
    for s in (-1, 1):
        box((52, 14 + 52.5 * s, 79), (48, 1.2, 0.15), steel)
        box((52 + 23 * s, 14, 79), (1, 104, 0.15), steel)
        box((52 + 24.45 * s, 14, 76.4), (0.2, 104, 0.75), rubber)
        for i in range(-11, 12):
            box((52 + 23 * s, 14 + 4.5 * i, 79.1), (0.44 if i % 5 else 0.86, 0.09, 0.04), white)
        for j in (-1, 1):
            x, y = 52 + 20 * s, 14 + 49 * j
            box((x, y, 38), (5, 5, 73), steel, soft=True)
            box((x + 2.5, y, 38), (0.06, 0.8, 72), carbon)
            box((x, y, 1.6), (6, 6, 3), rubber, soft=True)
            box((x, y, 71), (6, 6, 6), carbon, soft=True)
            tube((x, y, 79.04), 0.4, 0.1, visor)
    box((76.58, 49, 76.45), (0.05, 15, 0.34), mint)
    box((76.58, -28, 76.45), (0.05, 8, 0.34), amber)

    scene.tag("g1_head", "视觉模组", "G1 头部相机随末端方向转动。")
    for s in (-1, 1):
        box((9.51, s * 4.82, 4.43), (0.14, 0.55, 0.22), mint, soft=True, link=42)
        box((9.48, s * 3.17, 4.43), (0.18, 1.31, 1.31), steel, soft=True, link=42)
        box((9.52, s * 3.17, 4.43), (0.22, 1.15, 1.15), visor, soft=True, link=42)

    scene.tag("cube", "橙色校准块", "边长 46 mm，质量 80 g。用于检查抓取与放置精度。")
    box(
        (0, 0, -0.004),
        (4.6, 4.6, 4.592),
        finish(0xF46820, 0.29, 0.1, surface="enamel"),
        soft=True,
        link=43,
    )
    for s in (-1, 1):
        box((s * 2.05, 0, 2.288), (0.13, 3.8, 0.024), white, link=43)

    def cap(link, z, radius, height, color):
        tube((0, 0, z - 0.016), radius - 0.035, height - 0.032, color, link=link)
        for i in range(24):
            a = i * pi / 12
            xy = (radius - 0.035) * cos(a), (radius - 0.035) * sin(a)
            box((*xy, z), (0.065, 0.11, height * 0.76), color, rotation=(0, i * 15, 0), link=link)
        tube((0, 0, z + height / 2 - 0.025), radius * 0.72, 0.03, color, link=link)
        tube((0, 0, z + height / 2 - 0.008), radius * 0.29, 0.016, white, link=link)

    scene.tag("jar", "青色样品罐", "密封样品罐，直径 50 mm，含模拟液体。")
    tube((0, 0, -0.5), 2.5, 5, scene.glass, link=44)
    tube((0, 0, -2.86), 2.47, 0.22, teal, link=44)
    tube((0, 0, -1.16), 2.35, 3.25, scene.aqua, link=44)
    # The renderer rotates this independent node around the liquid surface.
    tube(
        (0, 0, 0), 2.32, 0.055, finish(0x0B8D93, 0.095, 0.04, alpha=0.17, surface="glass"), link=50
    )
    for i in range(9):
        box((0, 2.5, -2.25 + i * 0.45), (0.54 if i % 2 else 1.08, 0.034, 0.065), white, link=44)
    tube((0, 0, 1.84), 2.5, 0.22, white, link=44)
    cap(44, 2.5, 2.6, 1, teal)

    scene.tag("bottle", "琥珀瓶", "棕色避光瓶，直径 46 mm，高 78 mm。夹持位置在瓶身。")
    brown = finish(0x81320B, 0.117, 0.035, alpha=0.58, surface="amber")
    tube((0, 0, -1.15), 2.29, 5.5, brown, link=45)
    scene.ball((0, 0, 1.49), (4.58, 4.58, 1.75), brown, link=45)
    tube((0, 0, 2.15), 1.3, 1.1, brown, link=45)
    tube((0, 0, -1), 2.3, 2.64, white, link=45)
    tube((0, 0, 0.31), 2.31, 0.2, cobalt, link=45)
    tube((0, 0, -1.85), 2.31, 0.11, carbon, link=45)
    for i, width in enumerate((0.07, 0.14, 0.08, 0.04, 0.12, 0.055, 0.095)):
        x = (i - 3) * 0.19
        box((x, sqrt(2.3**2 - x * x), -0.87), (width, 0.05, 0.96), carbon, link=45)
    cap(45, 3.3, 1.5, 1.2, cobalt)

    # At the bench, local +X points toward image right and +Y toward the viewer.
    # Letters run along the near edge and remain visible with a sample present.
    glyphs = {
        "A": [[(-1, 1.35), (0, -1.35), (1, 1.35)], [(-0.62, 0.38), (0.62, 0.38)]],
        "B": [
            [
                (-0.85, 1.35),
                (-0.85, -1.35),
                (0.46, -1.35),
                (0.85, -0.98),
                (0.85, -0.37),
                (0.46, 0),
                (-0.85, 0),
            ],
            [(0.46, 0), (0.9, 0.38), (0.9, 0.97), (0.46, 1.35), (-0.85, 1.35)],
        ],
        "C": [
            [
                (0.92, -0.9),
                (0.46, -1.35),
                (-0.52, -1.35),
                (-0.92, -0.92),
                (-0.92, 0.92),
                (-0.52, 1.35),
                (0.46, 1.35),
                (0.92, 0.9),
            ]
        ],
    }
    slate = finish(0x1C323E, 0.44, 0.22)
    for i, (label, light) in enumerate(zip(glyphs, (mint, finish(0x58ACFF, 0.3, 0, 3), amber))):
        node = 46 + i
        scene.tag(
            "station_" + label.lower(),
            f"{label} 放置区",
            "112 × 112 mm 平面定位区，可放置一件物品。",
        )
        box((0, 0, 0.018), (11.2, 11.2, 0.024), slate, link=node)
        for s in (-1, 1):
            box((s * 5.46, 0, 0.042), (0.24, 10.92, 0.04), light, link=node)
            box((0, s * 5.46, 0.042), (10.92, 0.24, 0.04), light, link=node)
            for j in (-1, 1):
                box((s * 4.73, j * 5.3, 0.067), (1.74, 0.36, 0.04), light, link=node)
                box((s * 5.3, j * 4.73, 0.067), (0.36, 1.74, 0.04), light, link=node)
        box((0, 0, 0.05), (2.2, 0.085, 0.04), light, link=node)
        box((0, 0, 0.05), (0.085, 2.2, 0.04), light, link=node)
        box((0, 7.6, 0.025), (4.5, 3.85, 0.035), rubber, link=node)
        for path in glyphs[label]:
            for (x0, y0), (x1, y1) in itertools.pairwise(path):
                width = hypot(x1 - x0, y1 - y0) + 0.16
                angle = degrees(atan2(y1 - y0, x1 - x0))
                box(
                    ((x0 + x1) / 2, 7.6 + (y0 + y1) / 2, 0.065),
                    (width, 0.28, 0.04),
                    light,
                    rotation=(0, angle, 0),
                    link=node,
                )
    # Flush sensor ports at rest. The detector pair deploys only after the
    # arm has released the sample and cleared the pad.
    scene.tag("station_c", "C 透光检测区", "525 nm 虚拟光源及接收端。")
    green = finish(0x4BFF83, 0.17, 0, 5)
    for side in (-1, 1):
        tube((5 * side, 0, 0.06), 0.39, 0.08, steel, link=48)
        tube((5 * side, 0, 1.32), 0.32, 2.64, carbon, link=51)
        tube((5 * side, 0, 2.63), 0.35, 0.27, green, link=51)
    tube((0, 0, 2.6), 0.047, 10, green, rotation=(90, 0, 0), link=51)
    scene.tag("station_b", "B 天平", "测量法向接触力。")
    for i in range(40):
        angle = i * pi / 20
        x, y = 4.28 * cos(angle), 4.28 * sin(angle)
        box((x, y, 0.05), (0.14, 0.52, 0.03), steel, rotation=(0, degrees(angle), 0), link=47)
        box((x, y, 0.08), (0.14, 0.52, 0.03), mint, rotation=(0, degrees(angle), 0), link=52)
    scene.tag()
