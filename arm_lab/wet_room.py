"""Interactive chemistry lab set, dimensioned in centimetres from finished floor level."""

from itertools import pairwise, product
from math import cos, exp, pi, sin


def build(scene):
    tag, box, finish = scene.tag, scene.box, scene.finish
    portable, part = scene.portable, scene.part
    glass, aqua = scene.glass, scene.aqua
    ivory = finish(0xE1E3E0, 0.235, 0.12)
    carbon = finish(0x252934, 0.31, 0.35)
    steel = finish(0x7C858C, 0.26, 0.84)
    visor = finish(0x111720, 0.118, 0.48)
    signal = finish(0xFF6417, 0.28, 0.04)
    mint = finish(0x30FFCD, 0.24, 0, 4)
    graphite = finish(0x333E48, 0.28, 0.36)
    alum = finish(0xA1ABB3, 0.26, 0.80)
    rubber = finish(0x151B22, 0.53)
    panel = finish(0x536372, 0.43, 0.21)
    white = finish(0xBDDEFF, 0.23, 0, 6)
    sky = finish(0x7CAEED, 0.5, 0, 1.22)
    enamel = finish(0xB7C4C5, 0.35, 0.1, surface="enamel")
    ink = finish(0x153648, 0.29, 0.13)
    resin = finish(0x26353E, 0.23, 0.12)
    floor = finish(0x6A7677, 0.29, 0.1, surface="tile")
    blue = finish(0x0366A2, 0.32)
    teal = finish(0x087D83, 0.29, 0.13)
    gold = finish(0x9A4617, 0.12, 0.05, surface="amber")
    umber = finish(0x652704, 0.15, 0.23)
    label = finish(0xF3EEDF, 0.6)
    chrome = finish(0xE5EDEE, 0.155, 0.93, surface="brushed")
    yellow = finish(0xF6B324, 0.33)
    red = finish(0xD23721, 0.25)
    backlight = finish(0x72ABDA, 0.28, 0, 0.72)
    clock = finish(0x75F3F7, 0.27, 0, 1.45)
    satin = finish(0x134B5D, 0.55, 0.04)
    rim = finish(0xC7E6ED, 0.12, 0.09, alpha=0.31)

    # Tube and vessel sizes below are external diameters.
    def tube(center, diameter, height, material):
        scene.cylinder(center, diameter / 2, height, material)

    def pipe(a, b, diameter, material):
        scene.rod(a, b, diameter / 2, material)

    def path(points, diameter, material):
        for a, b in pairwise(points):
            pipe(a, b, diameter, material)

    def bulb(center, diameter, height, material):
        scene.ball(center, (diameter, diameter, height), material)

    def bottle(key, name, x, y, z, d, body, lid, parent):
        material = "plastic" if body == enamel else "glass"
        portable(
            key,
            name,
            "带识别条和螺纹盖的储物瓶。",
            (x, y, z),
            d,
            2.04 * d,
            0.76 * d,
            material=material,
            parent=parent,
        )
        tube((x, y, z + 0.70 * d), d, 1.40 * d, body)
        bulb((x, y, z + 1.4 * d), d, 0.58 * d, body)
        tube((x, y, z + 1.69 * d), d * 0.46, d * 0.38, body)
        part("lid", delta=(0, 0, 0.39 * d))
        tube((x, y, z + 1.91 * d), d * 0.57, d * 0.26, lid)
        part()
        tube((x, y, z + 0.73 * d), d * 1.008, d * 0.78, label)
        tube((x, y, z + 0.985 * d), d * 1.015, d * 0.11, lid)
        # Tangent strips give the paper label a product band and a shorter lot line.
        for height, width in ((0.787, 0.38), (0.664, 0.23)):
            box((x + d * 0.497, y, z + height * d), (0.024 * d, width * d, 0.045 * d), ink)

    def beaker(key, name, x, y, z, d, parent):
        portable(
            key,
            name,
            "直筒玻璃烧杯，带倒液嘴、刻度和模拟液体。",
            (x, y, z),
            d,
            1.276 * d,
            0.58 * d,
            parent=parent,
        )
        tube((x, y, z + 0.625 * d), d, 1.25 * d, glass)
        tube((x, y, z + 0.035 * d), d, 0.07 * d, rim)
        lip = z + 1.25 * d
        tube((x, y, lip), d * 1.04, d * 0.052, rim)
        path(
            [(x + u * d, y + v * d, lip) for u, v in ((-0.12, 0.49), (0, 0.59), (0.12, 0.49))],
            0.048 * d,
            rim,
        )
        part("liquid")
        tube((x, y, z + 0.34 * d), d * 0.94, d * 0.63, aqua)
        part()
        for j in range(4):
            box(
                (x + 0.50 * d, y, z + d * (0.37 + 0.21 * j)),
                (0.1, d * (0.13 if j % 2 else 0.23), 0.16),
                ivory,
            )

    def flask(key, name, x, y, z, d, parent):
        portable(
            key,
            name,
            "窄口锥形玻璃瓶，底部可见模拟液面。",
            (x, y, z),
            d,
            1.8 * d,
            0.52 * d,
            parent=parent,
        )
        scene.taper((x, y, z + 0.52 * d), d * 0.5, d * 0.155, d * 1.04, glass)
        tube((x, y, z + 1.4 * d), d * 0.31, 0.72 * d, glass)
        tube((x, y, z + 1.77 * d), d * 0.36, d * 0.06, rim)
        tube((x, y, z + 0.04 * d), d, d * 0.08, rim)
        part("liquid")
        scene.taper((x, y, z + 0.24 * d), d * 0.46, d * 0.354, d * 0.32, aqua)
        part()

    def front(x, y, z, width, h, material):
        box((x, y, z), (2.4, width - 0.6, h - 0.6), material)
        box((x + 1.3, y, z + h * 0.5 - 5), (0.8, width * 0.64, 2.4), ink)
        box((x + 2.3, y, z + h * 0.5 - 4.2), (2.6, width * 0.65, 0.9), alum, soft=True)

    def drawer(key, name, x, y, z, w, h, face):
        tag(key, name, "带金属拉手的抽屉，沿台面法线拉出。")
        part("drawer", delta=(31, 0, 0))
        front(x, y, z, w, h, face)
        # Concealed drawer box follows the front as it slides out.
        box((x - 18, y, z - h * 0.5 + 2), (34, w - 3, 1.2), enamel)
        for side in (-1, 1):
            box((x - 18, y + side * (w * 0.5 - 2), z - 1), (34, 1.2, h - 4), steel)
        box((x - 34, y, z - 1), (1.2, w - 3, h - 4), steel)

    # Clockwise from the top rail, with the centre rail last. The front fascia faces +X.
    segments = ((0, 1), (0.5, 0.5), (0.5, -0.5), (0, -1), (-0.5, -0.5), (-0.5, 0.5), (0, 0))
    masks = (0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F)

    def display(x, y, z, w, digits):
        box((x, y, z), (1.2, w, w * 0.42), visor, soft=True)
        part("screen")
        step = w * 0.115
        col = y + 0.12 * w
        for digit in digits:
            if digit == ".":
                box((x + 0.69, col + step * 0.80, z - step), (0.2, step * 0.19, step * 0.19), clock)
                continue
            for i, (u, v) in enumerate(segments):
                if masks[int(digit)] & (1 << i):
                    width, height = (0.15, 0.82) if u else (0.82, 0.15)
                    box(
                        (x + 0.69, col - u * step, z + v * step),
                        (0.2, step * width, step * height),
                        clock,
                    )
            col -= 1.57 * step
        pipe((x + 0.5, y + 0.34 * w, z), (x + 1.1, y + 0.34 * w, z), 0.09 * w, mint)
        part()

    tag("room", "湿实验室", "中央为 G1 操作岛，四周布置通风、仪器、清洗和储物区。")
    box((67.5, 0, -3.1), (750, 716, 6), panel)
    for j, k in product(range(-3, 4), repeat=2):
        box((67.5 + 105 * j, 100 * k, -0.75), (104.91, 99.91, 1.5), floor)
    box((-305, 0, 167.5), (10, 710, 335), enamel)
    box((440, 0, 167.5), (10, 710, 335), enamel)
    box((67.5, 355, 167.5), (736, 10, 335), enamel)
    box((67.5, 0, 338), (745, 714, 6), ivory)
    for side in (-1, 1):
        box((67.5, side * 349, 6), (735, 2.4, 12), graphite)
        box((67.5, side * 349, 243), (735, 2.4, 8), panel)
        box((67.5 + side * 366.5, 0, 6), (2.4, 695, 12), graphite)

    for j in range(-3, 4):
        box((67.5 + 105 * j, 0, 334), (2, 700, 2), alum)
        box((67.5, 100 * j, 334), (735, 2, 2), alum)

    tag("windows", "采光窗", "高窗带遮阳百叶，窗下为侧边工作台。")
    box((67.5, -355, 48), (735, 10, 96), enamel)
    box((67.5, -355, 309), (735, 10, 52), enamel)
    box((67.5, -361, 190), (740, 4, 192), sky)
    for j in range(8):
        box((-299 + 104.7 * j, -351, 190), (5, 13, 191), enamel)
    for z in (96, 227, 282):
        box((67.5, -348, z), (735, 14, 5), alum)
    part("blind", delta=(0, 0, 104))
    for j in range(9):
        box((67.5, -340, 184 + j * 11), (733, 7, 1.4), ivory, rotation=(0, 0, -19))

    for n, y in enumerate((-221, -52, 121, 272), 1):
        tag(f"ceiling_light_{n}", f"{n} 号吊灯", "独立开关的线性灯具。")
        box((60, y, 305), (552, 12, 7), graphite)
        part("light")
        box((60, y, 301.4), (549, 10, 1), white)
        part()
        for x in (-192, 55, 302):
            pipe((x, y, 308), (x, y, 335), 1.1, steel)

    for j, color in enumerate(("青", "银", "黄")):
        tag(f"utility_pipe_{j + 1}", f"{color}色管道", "架空公用管线。")
        x = -156 + j * 14
        pipe((x, -349, 318), (x, 349, 318), 8, (teal, alum, yellow)[j])

    tag("utilities", "顶部风管", "通风橱上方的金属风管和接缝。")
    box((-247, 0, 305), (47, 695, 34), alum)
    for j in range(-3, 4):
        box((-247, j * 96, 305), (49, 3.5, 36), steel)

    # Four counter segments leave a recess for the sink.
    tag("casework", "靠墙实验台", "树脂台面、抽屉和嵌入式拉手，台面高 92 厘米。")
    box((-257, 0, 6), (65, 647, 12), graphite)
    box((-259, -142, 50), (77, 364, 76), panel)
    box((-259, 210, 50), (77, 228, 76), panel)
    box((-259, 68, 39), (77, 56, 54), panel)
    for j in range(-4, 5):
        y = j * 72
        face = ink if j < -1 else enamel
        number = j + 5
        prefix = f"靠墙台 {number} 号"
        drawer(f"case_{number}_top", prefix + "上抽屉", -219, y, 79, 72, 18, face)
        box((-217.7, y + 28, 76), (0.32, 11, 4.4), alum, soft=True)
        box((-217.48, y + 28, 76), (0.18, 9, 3), label)
        box((-217.34, y + 30.8, 76), (0.16, 2.7, 3), yellow if j < -1 else teal)
        if j % 2 == 0:
            for s in (-1, 1):
                side = "左" if s == 1 else "右"
                tag(
                    f"case_{number}_{'left' if s == 1 else 'right'}",
                    prefix + side + "移门",
                    "带嵌入拉手的下柜移门。",
                )
                part("door", delta=(5, -s * 32, 0))
                front(-219, y + 18 * s, 41, 36, 58, face)
        else:
            drawer(f"case_{number}_mid", prefix + "中抽屉", -219, y, 58, 72, 24, face)
            drawer(f"case_{number}_low", prefix + "下抽屉", -219, y, 29, 72, 34, face)

    tag("casework", "靠墙实验台", "树脂台面、抽屉和嵌入式拉手，台面高 92 厘米。")
    box((-255, -142, 90), (90, 364, 4), resin)
    box((-255, 210, 90), (90, 228, 4), resin)
    box((-287, 68, 90), (26, 56, 4), resin)
    box((-218, 68, 90), (16, 56, 4), resin)
    box((-297, 0, 98), (6, 648, 12), resin)
    box((-209.6, 0, 89), (1.2, 648, 1.25), alum)

    tag("fume_hood", "通风橱", "带透明滑动视窗、排风管、照明和侧置控制面板。")
    box((-249, -227, 251), (47, 46, 74), steel)
    for z in (235, 277):
        box((-249, -227, z), (50, 49, 3), alum)
    box((-286, -227, 151), (7, 164, 118), backlight)
    for j in range(3):
        box((-282, -227, 103 + j * 35), (2, 142, 2.7), panel)
    for s in (-1, 1):
        y = -227 + 79 * s
        box((-247, y, 151), (80, 9, 118), enamel)
        box((-204.8, y, 151), (6, 10, 118), ivory, soft=True)
        box((-201.5, y, 116), (1.5, 8, 37), ink)
        for j in range(3):
            z = 105 + 11 * j
            pipe((-201, y, z), (-197, y, z), 5.6, steel)
            part("dial", delta=(1.4, 0, 0))
            pipe((-198, y, z), (-195, y, z), 4.6, (blue, yellow, red)[j])
            part()

    box((-247, -227, 206), (86, 168, 28), enamel)
    box((-203, -227, 206), (3, 166, 18), ink)
    for j in range(4):
        box((-201, -254, 201 + 3.2 * j), (1.2, 83, 1.2), panel)
    display(-201, -169, 206, 25, "0.50")
    # Equipment number painted on the hood's enamel fascia.
    for stroke in (
        [(0, 0), (0, 8), (4, 8), (4, 0), (0, 0)],
        [(6, 6), (8, 8), (8, 0)],
        [(6, 0), (10, 0)],
    ):
        path([(-201.4, -190 - u, 202 + v) for u, v in stroke], 0.82, ivory)
    box((-201.4, -205, 206), (0.4, 1.6, 12), signal)
    part("light")
    box((-245, -227, 191), (35, 127, 1.5), white)
    part("sash", delta=(0, 0, 39))
    box((-207, -227, 170), (1, 149, 44), glass)
    box((-205, -227, 147), (5, 149, 4), signal, soft=True)
    box((-203, -227, 146), (2, 45, 2), carbon)
    for y in (-301, -153):
        box((-203.8, y, 147), (3, 2.7, 6), graphite, soft=True)
    part()
    box((-205, -227, 92), (11, 150, 3), alum, soft=True)
    for y in (-301, -153):
        box((-206, y, 142), (2, 1.4, 98), steel)
    for j in range(6):
        box((-201.6, -148, 138 + 8 * j), (0.55, 2 if j % 2 else 4, 0.44), panel)
    box((-201.4, -148, 147), (0.55, 5, 1.2), signal)

    tag("stirrer", "磁力搅拌器", "台式设备模型，含圆形托盘、显示屏和旋钮。")
    box((-241, -228, 97), (35, 28, 10), ivory, soft=True)
    box((-223.5, -228, 97), (1.6, 25, 8), ink)
    display(-222.5, -232, 97, 13, "000")
    part("dial", delta=(0.8, 0, 0))
    pipe((-223, -220, 97), (-220, -220, 97), 5, chrome)
    part()
    tube((-241, -228, 103.2), 23, 2.5, resin)
    part("rotor")
    box((-241, -228, 104.96), (7, 1.4, 0.85), ivory, soft=True)
    part()
    pipe((-255, -243, 92), (-255, -243, 141), 1.6, chrome)
    pipe((-255, -243, 133), (-241, -228, 133), 1.3, steel)
    bulb((-255, -243, 133), 4, 5, carbon)
    pipe((-241, -228, 135), (-241, -228, 112), 0.84, chrome)
    pipe((-241, -228, 135), (-241, -228, 131), 1.86, ink)
    path(
        [
            (-241, -228, 135),
            (-243, -229, 138),
            (-250, -237, 142),
            (-256, -245, 138),
            (-260, -247, 128),
            (-263, -248, 108),
            (-260, -244, 98),
            (-253, -241, 96),
        ],
        0.68,
        rubber,
    )

    beaker("stir_beaker", "搅拌台大烧杯", -241, -228, 104.5, 16, "stirrer")
    flask("hood_flask_large", "橱内大锥形瓶", -245, -263, 92, 17, "casework")
    flask("hood_flask_small", "橱内小锥形瓶", -224, -285, 92, 12, "casework")
    bottle("hood_bottle", "橱内棕色储物瓶", -257, -179, 92, 14, umber, carbon, "casework")
    beaker("hood_beaker", "橱内小烧杯", -232, -183, 92, 11, "casework")

    tag("reagent_rack", "试剂瓶层架", "双层防落边层板，带下照灯和台面插座。")
    box((-295, -66, 169), (4, 150, 137), ink)
    for y in (-139, 8):
        box((-277, y, 163), (38, 4, 142), alum)
    for z in (136, 178, 220):
        box((-276, -65.5, z), (41, 147, 3), ivory)
        box((-256, -65.5, z + 2), (1, 147, 4), steel)
        part("light")
        box((-262, -65.5, z - 2), (8, 138, 1.1), white)
        part()

    box((-290, -65.5, 113), (7, 142, 10), alum)
    for j in range(8):
        y = -128 + j * 18
        box((-286, y, 113), (1, 8, 6), carbon, soft=True)
        pipe((-285.6, y, 113), (-285.32, y, 113), 4.7, graphite)
        for s in (-1, 1):
            box((-285.2, y + s, 113), (0.35, 0.52, 1.8), rubber)

    for j in range(10):
        y = -128 + j * 13.8
        number = 10 - j
        cap = "蓝" if j < 5 else "黑"
        bottle(
            f"stock_lower_{number}",
            f"下层 {number} 号{cap}盖瓶",
            -269,
            y,
            137.5,
            12 if j < 5 else 9,
            gold if j < 5 else umber,
            blue if j < 5 else carbon,
            "reagent_rack",
        )
        cap = "红" if j < 4 else "青"
        bottle(
            f"stock_upper_{number}",
            f"上层 {number} 号{cap}盖瓶",
            -270,
            y,
            179.5,
            9 if j < 4 else 12,
            umber if j < 4 else enamel,
            red if j < 4 else teal,
            "reagent_rack",
        )

    bottle("bench_bottle_white", "层架下蓝盖白瓶", -251, -121, 92, 12, enamel, blue, "casework")
    bottle("bench_bottle_amber", "层架下黑盖棕瓶", -250, -109, 92, 9, gold, carbon, "casework")
    beaker("bench_beaker", "层架下玻璃烧杯", -225, -123, 92, 11, "casework")
    flask("bench_flask", "层架下锥形瓶", -231, -101, 92, 14, "casework")
    for number, y in enumerate((-72, -83), 1):
        portable(
            f"bench_cylinder_{number}",
            f"层架下 {number} 号量筒",
            "带蓝色底座的高型玻璃量筒。",
            (-247, y, 92),
            5.4,
            32.8,
            17,
            parent="casework",
        )
        tube((-247, y, 93), 10, 2, blue)
        tube((-247, y, 109), 5.4, 31, glass)
        tube((-247, y, 124.5), 6, 0.6, rim)
        part("liquid")
        tube((-247, y, 102), 5, 16, aqua)

    tag("balance", "电子天平", "带透明防风罩、不锈钢秤盘和数字显示区。")
    box((-243, -28, 97), (45, 31, 10), enamel, soft=True)
    display(-220, -28, 97, 18, "0.00")
    tube((-246, -28, 103.5), 21, 3, chrome)
    box((-261, -28, 118), (3, 31, 33), ink)
    box((-245, -28, 135), (34, 31, 3), alum)
    for s in (-1, 1):
        box((-245, -28 + 14.5 * s, 118), (30, 1, 31), glass)
        box((-229, -28 + 14.5 * s, 118), (1.5, 1.5, 32), alum)

    part("slide", delta=(1.8, 26, 0))
    box((-229, -28, 118), (1, 28, 31), glass)
    box((-227, -18, 118), (2, 1.4, 11), carbon, soft=True)
    part()
    pipe((-286, -20, 113), (-280, -20, 113), 4.8, rubber)
    path(
        [
            (-280, -20, 113),
            (-277, -20, 111),
            (-275, -19, 103),
            (-274, -17, 96),
            (-269, -16, 94),
            (-264, -16, 95),
            (-261, -18, 97),
        ],
        0.9,
        rubber,
    )
    part("switch", delta=(-0.65, 0, 0))
    for s in (-1, 1):
        pipe((-221, -28 + 12 * s, 97), (-219.6, -28 + 12 * s, 97), 2.6, steel)

    tag("sink", "清洗池", "内嵌不锈钢池、排水口、弯颈水龙头和双色手轮。")
    box((-250, 68, 69), (49, 57, 3), steel)
    tube((-250, 68, 70.6), 9, 0.35, graphite)
    for s in (-1, 1):
        box((-250 + 23.5 * s, 68, 81), (1.2, 56, 22), alum)
        box((-250, 68 + 27.5 * s, 81), (48, 1.2, 22), alum)
        box((-250 + 24 * s, 68, 92.4), (4, 60, 0.9), chrome, soft=True)
        box((-250, 68 + 28 * s, 92.4), (50, 4, 0.9), chrome, soft=True)
        tube((-260, 68 + 32 * s, 95), 6, 6, steel)
        part("dial", delta=(0, 0, 1))
        tube((-260, 68 + 32 * s, 99), 7, 3, blue if s < 0 else red)
        part()

    pipe((-270, 68, 116), (-264, 68, 116), 3.5, chrome)
    for j in range(8):
        a = pi * j / 8
        b = pi * (j + 1) / 8
        pipe(
            (-254 - 10 * cos(a), 68, 116 + 10 * sin(a)),
            (-254 - 10 * cos(b), 68, 116 + 10 * sin(b)),
            3.5,
            chrome,
        )

    tube((-244, 68, 112), 3.5, 9, chrome)
    tube((-244, 68, 107), 4.8, 3, carbon)
    for j in range(5):
        box((-247, 105 + 2.3 * j, 92.18), (37, 0.95, 0.32), alum, soft=True)
    part("water")
    tube((-244, 68, 88.1), 1.35, 35.4, aqua)
    tube((-244, 68, 70.7), 10, 0.23, aqua)

    tag("drying_board", "器皿沥水架", "壁挂式斜插杆和底部集水槽。")
    box((-269, 77, 152), (7, 113, 96), teal, soft=True)
    for y in (28, 126):
        box((-286, y, 152), (28, 5, 84), steel)
    box((-258, 77, 105), (20, 113, 5), steel)
    for j, k in product(range(6), range(4)):
        y = 32 + j * 18
        z = 117 + k * 20
        if (j, k) != (2, 0):
            pipe((-266, y, z), (-252, y, z + 9), 2.4, label)
    for j, k in product(range(6), range(4)):
        if (j + k * 2) % 4 == 0:
            y, z = 32 + 18 * j, 117 + 20 * k
            portable(
                f"drying_cup_{j + 1}_{k + 1}",
                f"沥水架 {k + 1} 层 {j + 1} 号玻璃杯",
                "倒扣在沥水杆上的空玻璃杯。",
                (-253, y, z - 0.4),
                10.5,
                16.6,
                8.3,
                parent="drying_board",
            )
            pipe((-259, y, z + 4), (-247, y, z + 12), 10, glass)
            pipe((-259, y, z + 4), (-258, y, z + 4.7), 10.5, alum)

    for number, y in enumerate((15, 28, 123), 1):
        x = -237
        cap_color = red if y == 15 else blue
        portable(
            f"wash_bottle_{number}",
            f"{number} 号{'红' if y == 15 else '蓝'}盖洗瓶",
            "清洗池边的软塑料挤压瓶，带细弯嘴。",
            (x, y, 92),
            9.6,
            31.5,
            10,
            material="plastic",
            parent="casework",
        )
        tube((x, y, 101), 9.5, 18, enamel)
        tube((x, y, 103), 9.6, 1.4, cap_color)
        tube((x, y, 97), 9.6, 0.38, cap_color)
        bulb((x, y, 110), 9.5, 5, enamel)
        part("lid", delta=(0, 0, 4))
        tube((x, y, 113), 5, 4, cap_color)
        path([(x, y, 115), (x, y, 123), (x + 7, y, 118)], 1, label)

    tag("instrument", "台式光谱仪", "上盖、样品室、显示面板和散热栅格。")
    box((-248, 183, 110), (59, 69, 36), ivory, soft=True)
    box((-247, 183, 129), (57, 68, 6), ink, soft=True)
    part("lid", delta=(-26, 0, 8))
    box((-242, 171, 133), (39, 40, 5), teal, soft=True)
    part()
    display(-218, 170, 111, 31, "405")
    for j in range(7):
        box((-218, 203, 102 + j * 2.4), (1.3, 18, 1), graphite)

    tag("lab_terminal", "仪器工作站", "光谱仪旁的数据显示屏和键盘。")
    box((-258, 263, 93), (26, 32, 2), steel)
    box((-267, 263, 112), (5, 7, 39), graphite)
    box((-263, 263, 128), (5, 57, 36), carbon, soft=True)
    box((-260.4, 263, 128), (1, 54, 32), visor)
    part("screen")
    box((-260, 263, 128), (1, 54, 32), ink)
    box((-259.4, 263, 116), (0.35, 47, 0.25), enamel)
    box((-259.4, 238, 128), (0.35, 0.25, 24), enamel)
    for j in range(15):
        h = 3 + 17 * exp(-(((j - 6) / 2.3) ** 2)) + 8 * exp(-(((j - 12) / 1.5) ** 2))
        box((-259.4, 241 + 3 * j, 117 + h * 0.5), (0.45, 1.5, h), clock)

    part()
    path(
        [
            (-268, 263, 117),
            (-274, 263, 108),
            (-277, 259, 98),
            (-277, 250, 93),
            (-275, 230, 92.6),
            (-272, 220, 94),
            (-269, 216, 101),
        ],
        0.85,
        carbon,
    )
    portable(
        "lab_keyboard",
        "仪器键盘",
        "仪器工作站的键盘。",
        (-228, 262, 92),
        15,
        2.8,
        1.3,
        material="plastic",
        parent="casework",
    )
    box((-228, 262, 93.25), (15, 42, 2.5), carbon, soft=True)
    part("switch", delta=(0, 0, -0.23))
    for j in range(4):
        box((-232 + j * 2.8, 262, 94.55), (1.8, 39, 0.5), panel)
    portable(
        "lab_mouse",
        "仪器鼠标",
        "仪器工作站的无线鼠标。",
        (-227, 234, 92),
        6,
        3.2,
        1.6,
        material="plastic",
        parent="casework",
    )
    bulb((-227, 234, 93.6), 6, 3.2, carbon)

    tag("overhead", "吊柜", "仪器台上方的封闭储物空间。")
    box((-279, 230, 195), (39, 173, 82), steel)
    part("light")
    box((-270, 230, 153), (9, 168, 2), white)
    for j in range(4):
        tag(f"overhead_{4 - j}", f"吊柜 {4 - j} 号移门", "悬挂式收纳柜滑动面板。")
        part("door", delta=(5, 38 if j % 2 == 0 else -38, 0))
        front(-258, 165.5 + 43 * j, 195, 43, 81, enamel)

    tag("cart", "玻璃器皿转运车", "三层推车，带护栏和四个脚轮。")
    for x, y in product((-103, -56), (58, 126)):
        tube((x, y, 49), 2.8, 83, chrome)
        pipe((x, y - 2.5, 5), (x, y + 2.5, 5), 10, rubber)
        pipe((x, y - 3, 5), (x, y + 3, 5), 5, alum)

    for z in (15, 47, 84):
        box((-79.5, 92, z), (50, 71, 3), enamel, soft=True)
        box((-79.5, 92, z + 1.5), (47, 68, 1), teal)
        for y in (58, 126):
            pipe((-103, y, z + 6), (-56, y, z + 6), 1.9, steel)

    for x in (-103, -56):
        pipe((x, 126, 90), (x, 134, 98), 2.6, chrome)
    pipe((-103, 134, 98), (-56, 134, 98), 2.6, chrome)
    part("handle", delta=(0, 0, -0.6))
    pipe((-95, 134, 98), (-64, 134, 98), 3.8, rubber)
    portable(
        "cart_case",
        "转运车收纳箱",
        "带标签和滑盖的塑料箱。",
        (-81, 94, 17),
        38,
        25.9,
        12,
        material="plastic",
        parent="cart",
        size=(39.5, 58, 25.9),
    )
    box((-81, 94, 18), (38, 57, 2), ink, soft=True)
    for s in (-1, 1):
        box((-81 + 18 * s, 94, 29), (2, 57, 22), ink, soft=True)
        box((-81, 94 + 27.5 * s, 29), (34, 2, 22), ink, soft=True)
    box((-61.8, 94, 30), (1.2, 21, 7), label)
    box((-61.1, 99, 30), (0.3, 6, 4), teal)
    for z, width in ((31, 9), (29, 5)):
        box((-61.1, 89, z), (0.3, width, 0.53), ink)
    part("lid", delta=(28, 0, 1))
    box((-81, 94, 41.4), (39.5, 58, 3), satin, soft=True)
    for j in range(4):
        bottle(
            f"cart_bottle_{4 - j}",
            f"推车中层 {4 - j} 号棕瓶",
            -74,
            67 + j * 15,
            49,
            12,
            umber,
            teal if j % 2 else carbon,
            "cart",
        )

    portable(
        "tube_rack",
        "试管架",
        "双排十二位试管架。",
        (-68, 86, 86),
        15,
        10.8,
        6,
        material="plastic",
        parent="cart",
        size=(15, 39, 10.8),
    )
    box((-68, 86, 86.75), (15, 39, 1.5), blue, soft=True)
    for x in (-74.5, -68, -61.5):
        box((x, 86, 96), (1.2, 39, 1.6), blue, soft=True)
    for j in range(7):
        box((-68, 69.25 + 5.5 * j, 96), (13, 1.2, 1.6), blue)
    for y in (68, 104):
        box((-68, y, 91.5), (15, 1.5, 9), blue)
    for j, k in product(range(6), range(2)):
        y = 72 + j * 5.5
        x = -71 + k * 6
        portable(
            f"tube_{j + 1}_{k + 1}",
            f"推车{'青' if k else '黄'}盖试管 {j + 1} 号",
            "带色盖的玻璃试管，内含模拟液体。",
            (x, y, 87.5),
            3.1,
            16.75,
            12.6,
            parent="tube_rack",
        )
        tube((x, y, 95.5), 3.1, 16, glass)
        part("liquid")
        tube((x, y, 91.5), 2.7, 7, aqua if k else gold)
        part("lid", delta=(0, 0, 2.5))
        tube((x, y, 103.5), 3.4, 1.5, teal if k else yellow)

    bottle("cart_amber", "推车上层蓝盖棕瓶", -93, 69, 86, 12, gold, blue, "cart")
    bottle("cart_white", "推车上层橙盖白瓶", -91, 84, 86, 13, enamel, signal, "cart")
    flask("cart_flask", "推车锥形瓶", -92, 103, 86, 16, "cart")
    beaker("cart_beaker", "推车烧杯", -68, 116, 86, 13, "cart")

    for s in (-1, 1):
        table_name = "窗边台" if s < 0 else "干燥台"
        table_key = "aux_bench" if s < 0 else "dry_bench"
        tag(table_key, table_name, "带抽屉和台下设备位的侧边长台。")
        box((43, 314 * s, 5.5), (413, 58, 11), carbon)
        if table_key == "dry_bench":
            # Leave the fourth bay hollow behind its physical drawer.
            for side in (-1, 1):
                box((43 + 118 * side, 314, 49), (177, 64, 77), panel)
            box((43, 314, 35.25), (59, 64, 49.5), panel)
        else:
            box((43, 314 * s, 49), (413, 64, 77), panel)
        box((43, 312 * s, 89.5), (420, 75, 4.5), resin)
        for j in range(7):
            x = -134 + j * 59
            for z in (36, 74):
                if table_key == "dry_bench" and j == 3 and z == 74:
                    continue
                level = "上" if z > 40 else "下"
                tag(
                    f"{table_key}_{j + 1}_{'top' if z > 40 else 'base'}",
                    f"{table_name} {j + 1} 号{level}抽屉",
                    "可沿台面法线抽出。",
                )
                part("drawer", delta=(0, -29 * s, 0))
                box((x, s * 281, z), (58, 2, 49 if z < 40 else 26), teal if j == 2 else enamel)
                box((x, s * 279, 53 if z < 40 else 80), (34, 2, 1.8), steel)
                h = 23 if z > 40 else 45
                box((x, s * 298, z - h * 0.5), (56, 32, 1.3), enamel)
                for side in (-1, 1):
                    box((x + 27 * side, s * 298, z), (1.4, 32, h), steel)

    # Five-spoke stool with a chrome foot ring, tucked below the window bench.
    def radial(radius, angle, height):
        return (58 + radius * cos(angle), -231 + radius * sin(angle), height)

    tag("stool", "窗边升降凳", "可调节坐高的五脚实验凳。")
    part("lift", delta=(0, 0, 14))
    tube((58, -231, 63), 37, 4, graphite)
    bulb((58, -231, 65), 38, 6, satin)
    tube((58, -231, 40), 4.6, 43, chrome)
    part()
    tube((58, -231, 22), 7.2, 30, carbon)
    tube((58, -231, 32), 9, 3, steel)
    path([radial(19, j * pi / 10, 32) for j in range(21)], 1.75, chrome)
    for j in range(5):
        angle = 2 * pi * j / 5
        pipe(radial(0, angle, 32), radial(19, angle, 32), 1.45, steel)
        pipe(radial(0, angle, 14), radial(25, angle, 8), 4, steel)
        tube(radial(25, angle, 6), 4, 5, carbon)
        pipe(radial(22, angle, 3.5), radial(28, angle, 3.5), 7, rubber)

    for number, x in enumerate((-119, -42), 1):
        tag(
            "oven" if number == 1 else "oven_2",
            f"{number} 号台式干燥箱",
            "带观察窗、显示条和不锈钢门把手。",
        )
        box((x, 340, 127), (71, 5, 71), enamel, soft=True)
        for sign in (-1, 1):
            box((x + 33.5 * sign, 310, 127), (4, 56, 71), enamel, soft=True)
            box((x, 310, 127 + 33.5 * sign), (63, 56, 4), enamel, soft=True)
        if number == 1:
            box((x, 310, 119), (62, 48, 1.1), steel)
        box((x, 281, 102), (64, 4.2, 15), ink, soft=True)
        part("screen")
        box((x, 278, 102), (19, 1.4, 4), clock)
        if number == 2:
            continue  # Its hinged door, pull and shelf use the physics geometry.
        part("door", delta=(0, -31, 0))
        box((x, 281, 135), (64, 4.2, 50), ink, soft=True)
        box((x, 278, 130), (49, 3, 42), visor, soft=True)
        box((x, 276, 130), (48, 1, 40), glass)
        box((x, 274, 154), (48, 4, 3), chrome, soft=True)

    tag("bath", "恒温水浴箱", "带透明盖、内胆和温度显示区域。")
    box((146, -308, 106), (63, 42, 28), alum, soft=True)
    part("liquid")
    box((146, -308, 120), (59, 37, 2), aqua)
    part("lid", delta=(0, 0, 20))
    box((146, -308, 123), (61, 39, 5), glass, soft=True)
    box((146, -308, 128), (22, 4, 5), carbon, soft=True)
    part()
    box((146, -286, 105), (45, 3, 15), ink, soft=True)
    part("screen")
    box((146, -284, 105), (23, 1.5, 7), clock)

    for j in range(6):
        bottle(
            f"window_bottle_{j + 1}",
            f"窗边 {j + 1} 号{'棕' if j < 3 else '白'}瓶",
            -143 + j * 15,
            -319,
            91.75,
            12,
            gold if j < 3 else enamel,
            blue if j % 2 else carbon,
            "aux_bench",
        )
        bottle(
            f"dry_bottle_{j + 1}",
            f"干燥台 {j + 1} 号棕瓶",
            111 + j * 15,
            307,
            91.75,
            11,
            umber,
            blue,
            "dry_bench",
        )

    for j in range(4):
        flask(
            f"window_flask_{j + 1}",
            f"窗边 {j + 1} 号锥形瓶",
            -52 + j * 22,
            -296,
            91.75,
            14,
            "aux_bench",
        )

    # Pipettes hang by their grips with the tips clear of the footplate.
    portable(
        "pipette_rack",
        "移液器挂架",
        "四位立式挂架。",
        (67, -303, 91.75),
        19,
        39.25,
        17,
        material="plastic",
        parent="aux_bench",
        size=(43, 19, 39.25),
    )
    box((67, -303, 92.85), (43, 19, 2.2), ink, soft=True)
    box((67, -310, 111), (6, 3, 38), alum, soft=True)
    box((67, -307, 130), (43, 9, 2), satin, soft=True)
    for j in range(5):
        box((47 + j * 10, -300, 130), (4.6, 8, 2), satin, soft=True)
    for j, color in enumerate((blue, teal, yellow, red)):
        x = 52 + j * 10
        portable(
            f"pipette_{j + 1}",
            f"{'蓝青黄红'[j]}色移液器",
            "按压式移液器，握持位置在手柄中段。",
            (x, -298, 99.5),
            4.6,
            40.3,
            25.5,
            material="plastic",
            parent="pipette_rack",
        )
        tube((x, -298, 125), 4.6, 18, ivory)
        tube((x, -298, 131.8), 6.5, 1.6, color)
        part("switch", delta=(0, 0, -3))
        tube((x, -298, 136), 1.9, 5, steel)
        tube((x, -298, 139), 3.6, 1.6, color)
        part()
        box((x, -295.8, 126), (0.96, 0.5, 5), ink)
        tube((x, -298, 115.6), 3.6, 2.4, color)
        scene.taper((x, -298, 107), 0.61, 1.75, 15, enamel)

    tag("storage", "分类储物柜", "黄色双门立柜，带通风格栅和嵌入式把手。")
    box((429, -253, 97), (5, 125, 194), ink)
    for y in (-314, -192):
        box((387, y, 97), (85, 4, 194), ink)
    for z in (3, 65, 129, 191):
        box((387, -253, z), (85, 120, 5), ink)
    for n, y in enumerate((-283, -223), 1):
        tag(f"storage_door_{n}", f"分类柜 {n} 号移门", "黄色通风柜门。")
        part("door", delta=(-8, 55 if n == 1 else -55, 0))
        box((338, y + (23 if n == 1 else -23), 101), (4, 6, 25), carbon, soft=True)
        box((343, y, 97), (5, 59, 187), yellow, soft=True)
        box((340, y, 143), (1, 33, 14), ink)
        box((339, y, 143), (1, 24, 6), label)
        for j in range(5):
            box((340, y, 20 + j * 3.1), (2, 38, 1.25), graphite)

    tag("entry", "实验室入口", "双扇观察门，门侧设有出入面板。")
    box((433, 40, 113), (8, 187, 226), steel)
    for n, y in enumerate((-5, 85), 1):
        tag(f"entry_door_{n}", f"入口 {n} 号滑门", "带长推杆和观察窗的滑门。")
        part("door", delta=(0, -89 if n == 1 else 89, 0))
        box((428, y, 111), (5, 89, 220), ink)
        box((425, y, 155), (3, 70, 89), alum)
        box((423, y, 155), (2, 62, 81), backlight)
        box((422, y, 27), (8, 87, 33), steel)
        box((420, y, 98), (12, 72, 4), chrome, soft=True)

    tag("entry", "实验室入口", "双扇观察门，门侧设有出入面板。")
    box((429, 40, 243), (7, 48, 16), teal, soft=True)
    box((425, 40, 243), (2, 32, 4), mint)
    box((430, -72, 127), (10, 13, 24), carbon, soft=True)
    part("switch", delta=(1, 0, 0))
    box((424, -72, 127), (2, 10, 10), clock)

    tag("eyewash", "洗眼与冲淋装置", "立式冲淋头、双喷嘴洗眼盆和拉杆。")
    box((433, 253, 179), (3, 47, 46), teal, soft=True)
    box((431.3, 253, 179), (0.52, 29, 10), ivory)
    box((431.3, 253, 179), (0.52, 10, 29), ivory)
    tube((399, 253, 3), 28, 6, steel)
    tube((399, 253, 117), 6, 234, yellow)
    pipe((399, 253, 231), (360, 253, 231), 6, yellow)
    tube((360, 253, 226), 6, 12, steel)
    tube((360, 253, 220), 30, 6, yellow)
    tube((360, 253, 216), 26, 3, alum)
    for j in range(8):
        angle = j * pi / 4
        tube((360 + 9 * cos(angle), 253 + 9 * sin(angle), 214.45), 1.7, 0.6, rubber)
    part("lever", delta=(0, 0, -6))
    pipe((380, 253, 230), (380, 253, 134), 1.4, chrome)
    pipe((380, 245, 134), (380, 261, 134), 3, red)
    part()
    pipe((399, 253, 96), (372, 253, 96), 5, yellow)
    bulb((372, 253, 96), 37, 14, steel)
    tube((372, 253, 101), 38, 3, chrome)
    for s in (-1, 1):
        pipe((372, 253, 101), (372, 253 + 11 * s, 110), 2.5, chrome)
        bulb((372, 253 + 11 * s, 110), 6, 5, red)

    part("water")
    for j in range(8):
        angle = j * pi / 4
        tube((360 + 9 * cos(angle), 253 + 9 * sin(angle), 107), 0.55, 214, aqua)
    portable(
        "measuring_set",
        "量器托盘",
        "带架空中央提手的防滑盘，装有锥形瓶、烧杯和两支量筒。",
        (49, -24, 79),
        3,
        16.2,
        15,
        material="plastic",
        parent="bench",
        size=(34, 13, 16.2),
    )
    box((49, -24, 79.14), (34, 13, 0.28), ink, soft=True)
    # Offset the supports from the jaw path, leaving each vessel clear for vertical pickup.
    for y in (-30.1, -17.9):
        box((49, y, 79.65), (34, 0.8, 1), steel, soft=True)
        pipe((52, y, 79.6), (52, y, 94), 0.8, chrome)
    pipe((52, -30.1, 94), (52, -17.9, 94), 0.83, chrome)
    box((50, -24, 94), (4.3, 3, 2.4), ink, soft=True)
    box((49, -24, 95.16), (1.5, 2, 0.08), teal, soft=True)
    flask("measure_flask", "托盘锥形瓶", 36, -24, 79.28, 7.4, "measuring_set")
    beaker("measure_beaker", "托盘烧杯", 43.9, -24, 79.28, 7.2, "measuring_set")
    for n, x in enumerate((56, 62), 1):
        portable(
            f"measure_cylinder_{n}",
            f"托盘 {n} 号量筒",
            "蓝色底座，带刻度和模拟液体。",
            (x, -24, 79.28),
            2.85,
            12.935,
            6.7,
            parent="measuring_set",
        )
        tube((x, -24, 79.59), 5.2, 0.62, blue)
        tube((x, -24, 86), 2.85, 12.2, glass)
        tube((x, -24, 92.1), 3.16, 0.23, rim)
        part("liquid")
        tube((x, -24, 83), 2.64, 6.2, gold if x == 56 else aqua)
        part()
        for j in range(8):
            box((x + 1.43, -24, 82 + j * 1.25), (0.07, 0.77 if j % 2 else 1.25, 0.14), ivory)

    portable(
        "vial_stand",
        "工作台小瓶架",
        "双排十位样品瓶架。",
        (48, 57, 79),
        11,
        5.025,
        2.55,
        material="plastic",
        parent="bench",
        size=(28, 11, 5.025),
    )
    box((48, 57, 79.45), (28, 11, 0.9), ink, soft=True)
    for y in (51.9, 57, 62.1):
        box((48, y, 83.75), (28, 0.8, 0.55), enamel)
    for x in (35.5, 40.5, 45.5, 50.5, 55.5, 60.5):
        box((x, 57, 83.75), (0.8, 10, 0.55), enamel)
    for x in (34.5, 61.5):
        box((x, 57, 81.9), (0.88, 11, 4.3), teal, soft=True)
    box((62, 57, 82), (0.32, 7.2, 2.7), ivory, soft=True)
    for j, width in enumerate((0.24, 0.12, 0.37, 0.42, 0.18, 0.24, 0.31, 0.11)):
        box((62.18, 54.35 + 0.74 * j, 82), (0.08, width, 1.93), ink)
    for j, k in product(range(5), range(2)):
        x, y = 38 + j * 5, 54.5 + 5 * k
        portable(
            f"vial_{j + 1}_{k + 1}",
            f"{'青' if k else '黄'}盖 {j + 1} 号小瓶",
            "工作台瓶架上的小型玻璃样品瓶。",
            (x, y, 79.9),
            3.4,
            10.04,
            6.45,
            parent="vial_stand",
        )
        tube((x, y, 84.4), 3.4, 9, glass)
        part("liquid")
        tube((x, y, 82.3 + 0.25 * j), 3.23, 4.8 + 0.5 * j, aqua if k else gold)
        part()
        tube((x, y, 86.04), 3.45, 1.12, label)
        tube((x, y, 87.93), 3.42, 0.24, chrome)
        part("lid", delta=(0, 0, 2))
        tube((x, y, 89.25), 3.6, 1.28, teal if k else yellow)
        tube((x, y, 89.9), 2.2, 0.08, ivory)

    from tracking_tray import build_tray

    build_tray(scene)
    tag()
