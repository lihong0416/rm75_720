import json
import re
import threading
import time
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def ground_colors(name, args, instruction):
    """Bind explicit Mandarin object references before dispatching a MoveIt tool."""
    colors = {"红": "red", "蓝": "blue"}
    mentions = re.findall("[红蓝]", instruction)
    if name == "pick_block":
        return {"block": colors[mentions[0]]} if len(set(mentions)) == 1 else None
    if name != "stack_blocks":
        return args
    if set(mentions) != set(colors):
        return None
    # A surface can be named first ("在蓝块上放红块") or second ("把红块放在蓝块上").
    surface = re.search(
        r"([红蓝])[^红蓝]{0,10}(?:上面|上方|上边|顶部|顶上|上)[^红蓝]{0,10}(?:放|叠|摞|摆|堆)[^红蓝]{0,8}([红蓝])",
        instruction,
    )
    if surface:
        return {"top": colors[surface[2]], "bottom": colors[surface[1]]}
    moving = re.search(
        r"([红蓝])[^红蓝]{0,12}(?:叠|摞|摆|堆|放|搭|搁)[^红蓝]{0,10}([红蓝])",
        instruction,
    )
    if moving:
        return {"top": colors[moving[1]], "bottom": colors[moving[2]]}
    # When the sentence does not specify which block is on top, ask for that relation.
    return None


def grounded_action(instruction, choice, held):
    q = instruction.translate(
        str.maketrans("紅藍塊邊側疊臺檯給擺", "红蓝块边侧叠台台给摆")
    )
    colors = {"红": "red", "蓝": "blue"}
    mentioned = list(dict.fromkeys(colors[c] for c in re.findall("[红蓝]", q)))
    moving = re.search("抓|拿|夹|取|提|放|移|摆|叠|堆|摞|搁|搬|挪|松开", q)
    if re.search(
        "不要|不准|不许|不用|不需要|请勿|先别|别[把抓拿放拆取]|禁止|不能|取消|停止", q
    ):
        return None
    if re.search("是不是|是否已经|有没有|查看.*状态", q):
        return "inspect_blocks", {}
    remove = re.search(r"(?:拿|取|抓|夹|搬|移|卸)下来?|拆垛|拆开|拆掉", q)
    upper = re.search(r"垛顶|顶层|上层|最上|上面[的那这]|顶上[的那这]", q)
    held_only = bool(upper and re.search("抓起|拿起|夹起|提起|拾起", q))
    to_table = re.search(r"(?:放|搁|摆).*?(?:桌|台面|工作台)", q)
    if remove or (upper and (held_only or to_table)):
        # A bare "拿下来" refers to the stack. Never bind a named unrelated
        # object ("把摄像头拿下来") to the visible top cube.
        unknown = re.sub(
            r"请|麻烦|帮我|帮忙|一下|现在|先|再|把|将|给|从|在|到|回|放|搁|摆|"
            r"上面|上边|上层|最上|顶层|垛顶|顶部|顶上|上|下来|下|桌子|桌面|桌上|桌|台面|工作台|"
            r"红|蓝|色|方块|木块|积木|块|小|一|两|个|那|这|它|的|叠好|堆好|拆开|拆掉|拆垛|"
            r"拿|抓|取|夹|搬|移|卸|提|拾|起|着|握住|保持抓取|[\s，。！、,.!]",
            "",
            q,
        )
        if (
            unknown
            or re.search("下面的|下方的|再(?:把|将|抓|叠|堆)", q.lstrip("再"))
            or (not to_table and re.search("放到|放在|放回", q))
        ):
            return None
        # Resolve a named support separately ("从蓝块上取下红块", "蓝块上的红块").
        source = re.search(
            r"(从|在)([红蓝])(?:色|小|方|积木|块|的)*上|([红蓝])(?:色|小|方|积木|块|的)*上(?:面)?的",
            q,
        )
        if source:
            if len(re.findall("[红蓝]", q)) > 1 and len(mentioned) == 1:
                return None
            base = colors[source[2] or source[3]]
            block = next(
                (c for c in mentioned if c != base), "blue" if base == "red" else "red"
            )
        elif len(mentioned) < 2:
            block = mentioned[0] if mentioned else "top"
        else:
            return None
        hold = bool(
            (held_only or re.search("拿着|抓着|握住|保持抓取", q)) and not to_table
        )
        return "unstack_block", {"block": block, "hold": hold}
    if not moving and (choice == "1" or re.search("位置|状态|查看|哪里|哪儿", q)):
        return "inspect_blocks", {}
    if re.search("左|右", q):
        match = re.search(
            r"([红蓝])(?:色|的|小|方块|积木|块)*(?:的)?(左|右)(?:边|侧|面|方)?", q
        )
        if (
            not moving
            or not match
            or len(set(re.findall("[左右]", q))) != 1
            or re.search("左前|左后|右前|右后", q)
        ):
            return None
        reference = colors[match[1]]
        block = next((c for c in mentioned if c != reference), held)
        if block and block != reference:
            return "place_beside", {
                "block": block,
                "reference": reference,
                "side": "left" if match[2] == "左" else "right",
            }
        return None
    if re.search(r"(?:放|摆|搁|移|搬|挪).*?(?:桌[子面上]?|工作台|台面)|放下|松开", q):
        block = (
            mentioned[0] if len(mentioned) == 1 else (held if not mentioned else None)
        )
        return ("place_on_table", {"block": block}) if block else None
    if re.search("前面|前方|后面|后方|下面|下方|旁边|里面", q):
        return None
    if re.search("叠|堆|摞|(?:放|摆|搁|搭).*?上", q):
        args = ground_colors("stack_blocks", {}, q)
        if args:
            return "stack_blocks", args
        if (
            len(mentioned) == 1
            and held
            and mentioned[0] != held
            and re.search("[红蓝].*上", q)
        ):
            return "stack_blocks", {"top": held, "bottom": mentioned[0]}
        return None
    if re.search("放|移|摆|搁|搬|挪", q):
        return None  # A placement without a destination must not turn into a pick.
    if len(mentioned) == 1 and re.search("抓|拿|夹|取|提|拾", q):
        return "pick_block", {"block": mentioned[0]}
    return None


def classify(language, question, held=None):
    prompt = (
        "根据机械臂指令选择任务编号，只输出一个数字。"
        "0=无关或不明确；1=查看状态或位置；2=抓起并拿着；"
        "3=把一个方块叠在另一个上；4=拆垛，取下叠放的上层；5=放回桌面；6=放到左边或右边。"
        "例：红块叠到蓝块上=3；把上面的红块拿下来放回桌面=4。"
        "\n指令：" + question + "\n编号："
    )
    answer = language.action(prompt)
    match = re.fullmatch(r"\s*([0-6])[。.!]?\s*", answer)
    if not match or match[1] == "0":
        return None
    code = match[1]
    bound = grounded_action(question, code, held)
    if not bound:
        return None
    allowed = {
        "inspect_blocks": {"1"},
        "pick_block": {"2"},
        "stack_blocks": {"3"},
        "unstack_block": {"4", "5"},
        "place_on_table": {"5"},
        "place_beside": {"6"},
    }
    return bound if code in allowed[bound[0]] else None


class ArmAgent:
    def __init__(self, language, planner):
        self.language = language
        self.planner = planner
        self.lock = threading.Lock()
        self.results = []

        def measured(name, fn, *args):
            try:
                res = {"success": True, "result": fn(*args)}
            except (ValueError, RuntimeError, OSError, TimeoutError) as exc:
                res = {"success": False, "error": str(exc)}
            row = {"tool": name, "args": list(args), **res}
            self.results.append(row)
            return json.dumps(row, ensure_ascii=False)

        @tool
        def stack_blocks(
            top: Literal["red", "blue"], bottom: Literal["red", "blue"]
        ) -> str:
            """Use MoveIt to physically stack the top block on the bottom block and verify release."""
            return measured("stack_blocks", self.planner.stack, top, bottom)

        @tool
        def pick_block(block: Literal["red", "blue"]) -> str:
            """Grasp the selected block and lift it. Leave the gripper holding it."""

            def lift(name):
                self.planner.pick(name)
                return self.planner.state()["blocks"][name]

            return measured("pick_block", lift, block)

        @tool
        def inspect_blocks() -> str:
            """Read measured world positions and gripper contacts of both blocks."""

            def inspect():
                s = self.planner.state()
                return {"positions": s["blocks"], "contacts": s["contacts"]}

            return measured("inspect_blocks", inspect)

        @tool
        def place_beside(
            block: Literal["red", "blue"],
            reference: Literal["red", "blue"],
            side: Literal["left", "right"],
        ) -> str:
            """Place a block beside another on the table, using the default viewer's left and right."""
            return measured("place_beside", self.planner.place, block, reference, side)

        @tool
        def place_on_table(block: Literal["red", "blue"]) -> str:
            """Release a block on a free part of the table and verify table contact."""
            return measured("place_on_table", self.planner.place, block)

        @tool
        def unstack_block(
            block: Literal["red", "blue", "top"], hold: bool = False
        ) -> str:
            """Remove the exposed top cube. Put it on free tabletop unless asked to hold it."""
            return measured("unstack_block", self.planner.unstack, block, hold)

        tools = [
            stack_blocks,
            pick_block,
            inspect_blocks,
            place_beside,
            place_on_table,
            unstack_block,
        ]

        def respond(state):
            question = state["messages"][-1].content
            action = classify(language, question, self.planner.held)
            if action:
                name, args = action
                answer = AIMessage(
                    content="",
                    tool_calls=[dict(name=name, args=args, id="rm75-action")],
                )
            else:
                answer = AIMessage(
                    content="未能确认目标。可以说“查看方块位置”“把红块叠到蓝块上”或“把上面的红块取下来放回桌面”。"
                )
            return {"messages": [answer]}

        graph = StateGraph(MessagesState)
        graph.add_node("agent", respond)
        graph.add_node("tools", ToolNode(tools))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent", tools_condition, {"tools": "tools", END: END}
        )
        graph.add_edge("tools", END)
        self.graph = graph.compile()

    def receipt(self, row):
        colors = {"red": "红块", "blue": "蓝块"}
        if not row["success"]:
            return "执行失败：" + row["error"]
        if row["tool"] == "stack_blocks":
            top, bottom = row["args"]
            return f"已确认{colors[top]}叠在{colors[bottom]}上。"
        if row["tool"] == "pick_block":
            return f"已抓住并抬起{colors[row['args'][0]]}。"
        if row["tool"] == "unstack_block":
            top = colors[row["result"]["top"]]
            bottom = colors[row["result"]["bottom"]]
            if row["args"][1]:
                return f"已从{bottom}上抓起{top}，夹爪正持有{top}。"
            return (
                f"已将{top}从{bottom}上取下，已确认两个方块分开放在桌面上，夹爪已松开。"
            )
        if row["tool"] == "place_on_table":
            return f"已确认{colors[row['args'][0]]}放在桌面上，夹爪已松开。"
        if row["tool"] == "place_beside":
            block, reference, side = row["args"]
            direction = "左侧" if side == "left" else "右侧"
            return f"已确认{colors[block]}放在{colors[reference]}{direction}的桌面上。"
        positions = row["result"]["positions"]
        return (
            "；".join(
                colors[color]
                + "位置 ("
                + ", ".join(f"{100 * v:.1f}" for v in xyz)
                + ") cm"
                for color, xyz in positions.items()
            )
            + "。"
        )

    def run(self, text):
        if not self.lock.acquire(blocking=False):
            raise ValueError("另一条指令正在执行")
        try:
            self.results = []
            self.planner.events.clear()
            start = time.monotonic()
            with self.language.lock:
                out = self.graph.invoke(
                    {"messages": [HumanMessage(content=text)]},
                    config={"recursion_limit": 8, "max_concurrency": 1},
                )
            reply = (
                self.receipt(self.results[-1])
                if self.results
                else out["messages"][-1].content
            )
            return {
                "reply": reply,
                "seconds": round(time.monotonic() - start, 2),
                "tools": self.results.copy(),
                "motion": self.planner.events.copy(),
            }
        finally:
            self.lock.release()

    def close(self):
        self.planner.close()
