"""Short-horizon, history-free predictions from the current 54 stickers."""

from functools import cache

import numpy as np
from twist_cube import NORMALS, PIECES, STICKERS, _rotation


@cache
def transitions():
    slots = [(tuple(PIECES[i]), tuple(n)) for i, _, n in STICKERS]
    index = {slot: i for i, slot in enumerate(slots)}
    moves = {}
    for face, axis in NORMALS.items():
        for turns, suffix in [(1, ""), (-1, "'"), (2, "2")]:
            rotation = np.rint(_rotation(axis, -turns * np.pi / 2)).astype(int)
            permutation = np.arange(54)
            for i, (p, n) in enumerate(slots):
                if np.dot(p, axis) == 1:
                    dest = (tuple(rotation @ p), tuple(rotation @ n))
                    permutation[index[dest]] = i
            moves[face + suffix] = permutation
    return (
        index,
        list(moves),
        np.stack(list(moves.values())),
        np.array([face for _, face, _ in STICKERS]),
    )


def forecast(cube):
    index, moves, perms, goal = transitions()
    now = goal.copy()
    for i, face, n in STICKERS:
        now[index[(tuple(cube.coords[i]), tuple(cube.rot[i] @ n))]] = face
    single = now[perms]
    one = np.sum(single != goal, axis=1)
    two = np.minimum(one, np.sum(single[:, perms] != goal, axis=2).min(axis=1))
    return {
        "misplaced": int(np.sum(now != goal)),
        "forecasts": [
            {
                "action": {
                    "op": "twist",
                    "face": name[0],
                    "turns": {"": 1, "2": 2, "'": -1}[name[1:]],
                },
                "wrong_after": int(a),
                "best_after_two": int(b),
            }
            for name, a, b in zip(moves, one, two)
        ],
        "legend": "wrong_after=下一步错色数，best_after_two=最多两步的最少错色数，越低越好。若要求还原则选择优先降低 best_after_two 再降低 wrong_after 的 action，只将其内容原样放入 plan 数组。已还原时 plan 为空。",
    }
