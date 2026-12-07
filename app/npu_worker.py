"""Run Genio's compiled Qwen prefill and decode networks on the board APU."""

import json
import os
import re
import socketserver
import subprocess
import tempfile
import time
from pathlib import Path

SOCKET = Path("/ipc/qwen.sock")
MODEL = "Qwen3-1.7B"
CONFIG = "/models/qwen3-1.7b/config.yaml"
EXE = "/opt/rm75/npu/bin/llm_cmdline_tool"


def infer(prompt):
    if not isinstance(prompt, str) or not 0 < len(prompt.encode()) <= 6000:
        raise ValueError("无效的分类文本")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rm75-") as tmp:
        path = Path(tmp) / "prompt.txt"
        if "<|" in prompt or "|>" in prompt:
            raise ValueError("指令包含无效的控制标记")
        # Prefill the assistant response up to its label; the next token selects the tool.
        path.write_text(
            "<|im_start|>system\n你是机械臂指令分类器。<|im_end|>\n"
            "<|im_start|>user\n" + prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n任务编号："
        )
        proc = subprocess.run(
            [
                EXE,
                CONFIG,
                "-i",
                str(path),
                "-m",
                "1",
                "--preformatter",
                "None",
            ],
            cwd=tmp,
            env={**os.environ, "LD_LIBRARY_PATH": "/opt/rm75/npu/lib"},
            capture_output=True,
            text=True,
            errors="replace",
            timeout=100,
            check=False,
        )
    if proc.returncode:
        diagnostic = (proc.stderr or proc.stdout)[-1200:]
        print(diagnostic, flush=True)
        raise RuntimeError(f"联发科 NPU 推理进程退出 {proc.returncode}")
    match = re.search(
        r"(?ms)^\[Full Response\][ \t]*\r?\n(.*?)^\[Latency\][ \t]*\r?\n(.*)",
        proc.stdout,
    )
    if not match:
        print(proc.stdout[-1000:], flush=True)
        raise RuntimeError("NPU 没有返回完整的推理结果")
    choice = re.sub(r"\[apusys\]\[.*", "", match[1]).strip()
    latency = {
        key: float(value)
        for key, value in re.findall(
            r"(Prompt|Generative) Mode:\s*([\d.]+)\s+tok/s", match[2]
        )
    }
    result = {
        "model": MODEL,
        "backend": "MediaTek Genio 720 NPU",
        "choice": choice,
        "wall_s": round(time.monotonic() - start, 3),
        "sdk_tokens_per_s": latency,
        "apusys_log_lines": (proc.stdout + proc.stderr).count("[apusys]"),
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


class Requests(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(5)
        try:
            data = json.loads(self.rfile.readline(16385))
            reply = (
                infer(data["prompt"])
                if "prompt" in data
                else {"ready": True, "model": MODEL}
            )
        except (
            KeyError,
            ValueError,
            OSError,
            RuntimeError,
            subprocess.TimeoutExpired,
        ) as exc:
            reply = {"error": str(exc)}
        try:
            self.wfile.write(json.dumps(reply, ensure_ascii=False).encode() + b"\n")
        except BrokenPipeError:
            pass


if __name__ == "__main__":
    os.umask(0o007)
    SOCKET.unlink(missing_ok=True)
    with socketserver.UnixStreamServer(str(SOCKET), Requests) as server:
        SOCKET.chmod(0o660)
        print("Genio 720 NPU • Qwen3-1.7B", flush=True)
        server.serve_forever()
