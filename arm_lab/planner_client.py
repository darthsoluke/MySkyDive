"""Multiplex one lab process. Only terminal replies for live requests reach the GUI."""

import json
from dataclasses import dataclass
from itertools import count

from PyQt6.QtCore import QObject, QProcess, QTimer, pyqtSignal


@dataclass
class Pending:
    context: dict
    timer: QTimer


class PlannerClient(QObject):
    finished = pyqtSignal(dict, dict)
    progress = pyqtSignal(dict)
    action_delta = pyqtSignal(dict, dict)
    cancel_ack = pyqtSignal(dict)

    def __init__(self, program, args=("lab",), parent=None):
        super().__init__(parent)
        self.program, self.args = str(program), list(args)
        self.process = None
        self.pending = {}
        self.ids = count(1)
        self.closed = False

    def _start(self):
        proc = self.process = QProcess(self)
        proc.setStandardErrorFile(QProcess.nullDevice())
        proc.readyReadStandardOutput.connect(lambda: self._read(proc))
        proc.finished.connect(lambda *_: self._failed(proc, "规划进程已退出"))
        proc.errorOccurred.connect(lambda _: self._failed(proc, "规划进程启动或通信失败"))
        proc.start(self.program, self.args)
        return proc

    def submit(self, payload, timeout_ms=40000):
        if self.closed:
            raise RuntimeError("Planner is closed")
        request_id = next(self.ids)
        packet = self._encode(dict(payload, id=request_id))
        ctx = {
            key: payload[key]
            for key in (
                "op",
                "provider",
                "selected",
                "model",
                "kind",
                "session_id",
                "epoch",
                "observation_seq",
                "action_id",
            )
            if key in payload
        }
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: self._timeout(request_id))
        self.pending[request_id] = Pending(ctx, timer)
        timer.start(timeout_ms)
        proc = self.process or self._start()
        if self.process is proc:
            self._write(proc, packet)
        return request_id

    @staticmethod
    def _encode(message):
        return (
            json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        ).encode()

    def _write(self, proc, packet):
        if proc.write(packet) != len(packet):
            self._failed(proc, "规划请求发送失败")

    def _take(self, request_id):
        item = self.pending.pop(request_id, None)
        if item:
            item.timer.stop()
            item.timer.deleteLater()
        return item

    def cancel(self, request_id):
        if not self._take(request_id):
            return False
        self._write(
            self.process,
            self._encode({"id": next(self.ids), "op": "cancel", "target_id": request_id}),
        )
        return True

    def cancel_epoch(self, epoch):
        for request_id, item in list(self.pending.items()):
            if item.context.get("epoch") == epoch and item.context.get("op") not in (
                "models",
                "providers",
            ):
                self.cancel(request_id)

    def _timeout(self, request_id):
        item = self.pending.get(request_id)
        if item and self.cancel(request_id):
            self.finished.emit(
                item.context,
                {"id": request_id, "type": "error", "error": "模型响应超时，已取消请求。"},
            )

    def _read(self, proc):
        while self.process is proc and proc.canReadLine():
            try:
                reply = json.loads(bytes(proc.readLine()).decode("utf8"))
            except ValueError:
                self._failed(proc, "规划响应不是有效的 UTF-8 JSON")
                return
            if not isinstance(reply, dict) or type(reply.get("id")) is not int:
                self._failed(proc, "规划响应缺少请求编号")
                return
            rid = reply["id"]
            kind = reply.get("type")
            if kind == "cancel_ack":
                self.cancel_ack.emit(reply)
                continue
            item = self.pending.get(rid)
            if not item:
                continue
            if any(
                reply.get(k) != item.context[k]
                for k in ("epoch", "session_id", "observation_seq", "action_id")
                if k in item.context
            ):
                continue
            if kind in ("accepted", "waiting_model", "streaming"):
                self.progress.emit(reply)
                continue
            if kind == "action_delta":
                self.action_delta.emit(item.context, reply)
                continue
            if kind not in ("result", "error", "cancelled"):
                self._failed(proc, "规划响应类型无效")
                return
            self._take(rid)
            self.finished.emit(item.context, reply)

    def _failed(self, proc, reason):
        if self.process is not proc:
            return
        self.process = None
        failed = [(rid, self._take(rid)) for rid in list(self.pending)]
        if proc.state() != QProcess.ProcessState.NotRunning:
            proc.kill()
        proc.deleteLater()
        for rid, item in failed:
            self.finished.emit(item.context, {"id": rid, "type": "error", "error": reason})

    def close(self):
        self.closed = True
        for rid in list(self.pending):
            self._take(rid)
        proc, self.process = self.process, None
        if proc is not None:
            proc.kill()
            proc.waitForFinished(1000)
            proc.deleteLater()
