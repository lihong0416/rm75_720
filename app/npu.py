import json
import socket
import threading


class NpuQwen:
    model = "Qwen3-1.7B"

    def __init__(self):
        self.lock = threading.RLock()
        self.last = {}

    def action(self, prompt):
        self.last = {}
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(115)
            connection.connect("/ipc/qwen.sock")
            connection.sendall(
                json.dumps({"prompt": prompt}, ensure_ascii=False).encode() + b"\n"
            )
            with connection.makefile("rb") as stream:
                result = json.loads(stream.readline(16385))
        if "error" in result:
            raise RuntimeError(result["error"])
        self.last = result
        return result["choice"]
