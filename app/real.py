"""Chinese MoveIt agent for the physical RM75, RMG24 and wrist D435."""

import argparse
import json
import secrets
import signal
import sys
import threading
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path

from arm_agent import ArmAgent, classify
from controller_check import inspect_controller
from npu import NpuQwen
from scipy.spatial.transform import Rotation
from webui import handler

ref = Path("/assets")
from model import Model
from real_device import PhysicalArm
from real_motion import PhysicalPlanner
from real_vision import WristCamera


class RealAgent(ArmAgent):
    def receipt(self, row):
        if row.get("success") and row["tool"] == "inspect_blocks":
            pos = row["result"]["positions"]
            return (
                "；".join(
                    (
                        ("红块" if n == "red" else "蓝块")
                        + "顶面 "
                        + ", ".join(f"{v * 100:.1f}" for v in xyz)
                        + " cm"
                    )
                    for n, xyz in pos.items()
                )
                or "当前视野中没有完整的方块。"
            )
        return super().receipt(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18735)
    p.add_argument("--command", action="append")
    p.add_argument("--model-check", nargs="*", metavar="TEXT")
    p.add_argument("--air-check", action="store_true")
    p.add_argument("--controller-check", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--speed", choices=("demo", "slow"), default="demo")
    args = p.parse_args()
    lang = NpuQwen()
    if args.model_check is not None:
        examples = args.model_check or [
            "查看方块位置",
            "把红色方块叠到蓝色方块上",
            "把上面的红块取下来放回桌面",
        ]
        verified = True
        for word in examples:
            intent = classify(lang, word)
            print(
                json.dumps(
                    {"text": word, "intent": intent, **lang.last}, ensure_ascii=False
                ),
                flush=True,
            )
            if intent is None:
                verified = False
        return 0 if verified else 1
    model = Model(ref)
    record = json.loads((ref / "robot.json").read_text())
    out = Path("/runs")
    stopped = threading.Event()
    closing = threading.Event()
    busy = threading.Lock()
    with ExitStack() as stack:
        arm = PhysicalArm(
            record, stopped, "slow" if args.controller_check else args.speed
        )
        stack.callback(arm.close)
        if args.controller_check:
            print(
                json.dumps(inspect_controller(model, arm, out), ensure_ascii=False),
                flush=True,
            )
            return 0
        camera = WristCamera(record, out)
        stack.callback(camera.close)
        planner = PhysicalPlanner(model, arm, camera, out)
        stack.callback(planner.close)

        def stop(*_):
            closing.set()
            arm.request_stop()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        print(
            "真机已连接",
            record["robot"]["ip"],
            arm.info,
            "TCP",
            arm.read()["pose"][:3],
            "RMG24",
            arm.gripper()["pos"],
            "D435",
            camera.cal["serial"],
            "演示速度" if args.speed == "demo" else "低速",
            flush=True,
        )
        if args.check:
            blocks = planner.latest["blocks"]
            ready = all(
                c in blocks and 0.018 < blocks[c]["height"] < 0.037
                for c in ("red", "blue")
            )
            if ready:
                label = "check-pregrasp"
                goal = planner.target(blocks["red"]) + [0, 0, 0.115]
                orientation = Rotation.from_matrix(planner.ik.orientation)
            elif any(b["height"] > 0.037 for b in blocks.values()):
                top = planner.stack_top(planner.latest, "top")
                label = "check-unstack-pregrasp"
                goal = planner.target(blocks[top]) + [0, 0, 0.115]
                destination = planner.landing(
                    planner.latest, top, blocks[top]["top"][:2]
                )
                print(
                    "拆垛试算",
                    top,
                    "空桌面落点",
                    destination.round(4).tolist(),
                    flush=True,
                )
                orientation = Rotation.from_matrix(planner.ik.orientation)
            else:
                label = "check-observation"
                goal = planner.home_view.copy()
                goal[2] += 0.006
                orientation = None
            f = planner.cartesian(
                label,
                goal,
                execute=False,
                orientation=orientation,
            )
            print("真机只读检查通过", f, flush=True)
            return 0
        if args.air_check:
            start = planner.home_view.copy()
            above = start + [0, 0, 0.020]
            if not (
                arm.gripper()["pos"] >= 900 and start[2] - planner.table[2] > 0.115
            ):
                raise ValueError("空中测试要求张开的夹爪和足够的桌面净空")
            for label, target in (("air-up", above), ("air-return", start)):
                planner.cartesian(label, target)
            return 0
        agent = RealAgent(lang, planner)

        def run(text):
            if not isinstance(text, str) or not 0 < len(text.strip()) <= 500:
                raise ValueError("请输入有效中文指令")
            if not busy.acquire(blocking=False):
                raise ValueError("正在执行上一条真机指令")
            try:
                if stopped.is_set():
                    raise RuntimeError("真机任务已停止")
                start = arm.read()
                planner.observe("command-start")
                result = agent.run(text.strip())
                entry = {
                    "instruction": text,
                    "robot": arm.info,
                    "camera": camera.cal["serial"],
                    "model": lang.model,
                    "inference": lang.last,
                    "speed": args.speed,
                    "initial": start,
                    "result": result,
                    "final": arm.read(),
                    "gripper": arm.gripper(),
                    "image": planner.latest["image"],
                }
                with (out / "commands.jsonl").open("a") as fp:
                    fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
                print(result["reply"], flush=True)
                return {**result, "inference": lang.last}
            finally:
                busy.release()

        if args.command:
            for text in args.command:
                res = run(text)
                if not res["tools"] or not all(t["success"] for t in res["tools"]):
                    return 1
            return 0
        nonce = secrets.token_urlsafe(24)
        url = f"http://127.0.0.1:{args.port}"

        class Web(handler(agent, run)):
            def do_GET(self):
                if self.path == "/api/status":
                    self.send(
                        200,
                        {
                            "mode": "rm75-real",
                            "model": lang.model,
                            "backend": "Genio 720 NPU",
                            "board": "RM75 真机 · " + record["robot"]["ip"],
                            "robot": "RM75",
                            "brand": "RM75",
                            "engine": lang.model
                            + " · 720 NPU · MoveIt 2 · D435 · "
                            + ("演示速度" if args.speed == "demo" else "低速"),
                            "speed": args.speed,
                            "device": "真机",
                            "physical": True,
                            "nonce": nonce,
                        },
                    )
                    return
                if self.path.split("?")[0] == "/api/arm/image":
                    self.send(200, camera.preview() or b"", "image/jpeg")
                    return
                super().do_GET()

            def do_POST(self):
                if (
                    self.headers.get("X-RM75-Session") != nonce
                    or self.headers.get("Origin") not in (None, url)
                    or self.headers.get("Host") != f"127.0.0.1:{args.port}"
                ):
                    self.send(403, {"error": "请从本机真机指令台发送"})
                    return
                if self.path == "/api/arm/stop":
                    arm.request_stop()
                    self.send(200, {"ok": True})
                    return
                super().do_POST()

        srv = ThreadingHTTPServer(("127.0.0.1", args.port), Web)
        srv.timeout = 0.2
        stack.callback(srv.server_close)
        print(url + "/", flush=True)
        while not closing.is_set():
            srv.handle_request()
        with busy:
            pass
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
