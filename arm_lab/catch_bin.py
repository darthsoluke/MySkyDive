"""Open catch bin. Dimensions in centimetres match the four collision walls."""


def build(scene):
    scene.tag("bin", "回收箱", "台前的敞口回收箱，内口 420 × 310 毫米，配橡胶包边和缓冲底垫。")
    box = scene.box
    enamel = scene.finish(0x16616B, 0.32, 0.14, surface="enamel")
    metal = scene.finish(0xA3B0B3, 0.27, 0.84, surface="brushed")
    rubber = scene.finish(0x202A31, 0.62, surface="polymer")
    pad = scene.finish(0x41525A, 0.8, surface="polymer")
    amber = scene.finish(0xFFB236, 0.3, 0.05)
    white = scene.finish(0xE5F1EB, 0.36)
    light = scene.finish(0x4BEBC7, 0.24, 0, 1.7)

    # Interior limits x=82…113 and y=-1.5…40.5. The liner ends at z=5.
    cx, cy = 97.5, 19.5
    for x in (cx - 12, cx + 12):
        box((x, cy, 0.8), (6, 41, 1.6), rubber, soft=True)
    box((cx, cy, 2.8), (34, 45, 2.4), metal, soft=True)
    box((cx, cy, 4.5), (31, 42, 1), pad)

    # The rubber cap occupies the top 20 mm of each wall, clear of the opening.
    for z, height, material in ((26.75, 45.5, enamel), (50.5, 2, rubber)):
        for sign in (-1, 1):
            box((cx + sign * 16.25, cy, z), (1.5, 45, height), material, soft=True)
            box((cx, cy + sign * 21.75, z), (31, 1.5, height), material, soft=True)

    for sign in (-1, 1):
        # Shallow stiffening ribs and a moulded grip on each narrow side.
        y = cy + sign * 22.5
        for x in (cx - 12, cx + 12):
            box((x, y, 24), (1.6, 0.9, 33), enamel, soft=True)
        box((cx, y + sign * 0.35, 38), (16, 0.8, 4.6), rubber, soft=True)
        box((cx, y + sign * 0.85, 40), (17, 1.9, 1.2), metal, soft=True)
        box((cx, y + sign * 0.11, 46.5), (30, 0.25, 3.5), rubber, soft=True)
        for i in range(-3, 4):
            box((cx + i * 4, y + sign * 0.28, 46.5), (1.8, 0.12, 3.4), amber, rotation=(29, 0, 0))
        for dx in (-4, 4):
            box(
                (cx + dx / 2, y + sign * 0.06, 25),
                (5.9, 0.16, 1.3),
                white,
                rotation=(45 if dx > 0 else -45, 0, 0),
            )
        box((cx, y + sign * 0.06, 29), (1.35, 0.16, 11), white)

    # Front fascia with a slim locator light and flush fasteners.
    box((114.68, cy, 46.5), (0.52, 44, 3.6), rubber, soft=True)
    box((114.98, cy, 46.5), (0.15, 19, 0.78), light, soft=True)
    for sign in (-1, 1):
        box((114.62, cy + sign * 18, 24), (0.88, 1.8, 34), enamel, soft=True)
        for z in (9, 39):
            scene.rod((115, cy + sign * 18, z), (115.19, cy + sign * 18, z), 0.45, metal)
        for z in (21, 28):
            box((114.56, cy + sign * 3, z), (0.16, 8.8, 1.9), white, rotation=(0, 0, -45 * sign))
    scene.tag()
