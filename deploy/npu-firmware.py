"""Expose only the Genio compatible string to the Neuron SDK in an OCI container."""

import http.client
import json
import socket
import sys


class Engine(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost")
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(self.path)

    def json(self, method, path, body=None):
        self.request(
            method,
            path,
            body=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        res = self.getresponse()
        data = json.loads(res.read())
        if res.status >= 300:
            raise RuntimeError(data.get("message", str(res.status)))
        return data


engine = Engine(sys.argv[1])
version = engine.json("GET", "/version")["ApiVersion"]
prefix = "/v" + version + "/containers/"
template = engine.json("GET", prefix + sys.argv[2] + "/json")
config = template["Config"]
host = template["HostConfig"]
if (
    config["Image"] != "rm75-720/agent:1"
    or config["Labels"].get("rm75.project") != "rm75-720-npu"
):
    raise ValueError("unexpected NPU container")
# Docker masks /sys/firmware after applying bind mounts. Retain the other engine
# defaults and mount a directory containing this board's single identification file.
if not any(
    m.get("Target") == "/sys/firmware" and m.get("ReadOnly")
    for m in host.get("Mounts", [])
):
    raise ValueError("missing read-only firmware property mount")
host["MaskedPaths"] = [p for p in host["MaskedPaths"] if p != "/sys/firmware"]
config["HostConfig"] = host
print(engine.json("POST", prefix + "create?name=rm75-720-npu", config)["Id"])
