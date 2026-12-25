"""Offline verification run by the portable builders inside the installed application."""

import json
import subprocess
import sys
from time import monotonic_ns

import numpy as np
from PyQt6.QtWidgets import QApplication
from robot_io import JointState
from vision import Vision


def check(window, bin_dir):
    program = bin_dir / ("myskydive.exe" if sys.platform == "win32" else "myskydive")
    status = subprocess.run(
        [str(program), "lab"],
        input='{"id":1,"op":"providers"}\n',
        capture_output=True,
        encoding="utf8",
        timeout=15,
        check=True,
    )
    assert len(json.loads(status.stdout)["providers"]) == 4
    assert not window.voice.isChecked() and window.live is None
    probe = subprocess.run(
        [str(program), "lab-live"],
        input=(
            '{"v":1,"op":"live_providers"}\n'
            '{"v":1,"op":"live_providers","capabilities":["bimanual"]}\n'
            '{"v":1,"op":"live_providers","capabilities":["bimanual","physical_ops","duplex_control"]}\n'
        ),
        capture_output=True,
        encoding="utf8",
        timeout=15,
        check=True,
    )
    default, dual, full_duplex = map(json.loads, probe.stdout.splitlines())
    assert len(default["models"]) == window.live_model.count() == 4
    assert len(default["tools"]) == 11 and set(dual["tools"]) - set(default["tools"]) == {
        "move",
        "handoff",
    }
    assert len(full_duplex["tools"]) == 26
    import cv2

    sample = np.zeros((12, 24, 3), "u1")
    with Vision(None) as camera:
        camera.latest.publish(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
        state = JointState(1, monotonic_ns(), np.zeros((2, 29)), np.zeros((2, 29)))
        assert camera.pair(state) is not None
    from control_fast import ABI

    control = window.cell.control_info()
    print("Process C", control, flush=True)
    if getattr(sys, "frozen", False) or control["backend"] == "native":
        assert control["backend"] == "native" and control["abi"] == ABI and control["path"]
    worker = window.cell.process
    assert worker.poll() is None
    window.show()
    assert window.tracks.motion.text() and window.tracks.planning.text()
    assert window.look.isCheckable() and not window.prompt.isReadOnly()
    QApplication.processEvents()
    for index in (0, 1, 6, 5):
        if index == 6:
            window.prepare("puzzle")
        if index == 5:
            window.prepare("pen")
        window.views.setCurrentIndex(index)
        QApplication.processEvents()
        view = window.view
        assert view.rgba.shape == (1200, 1920, 4)
        assert np.ptp(view.rgba[::10, ::10, 1]) > 64
        assert view.renderer.pick(960, 600) is not None
    window.close()
    assert worker.poll() is not None
