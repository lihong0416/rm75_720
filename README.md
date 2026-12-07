# Genio 720 上的 RM75 真机控制台

在网页输入「把红块叠到蓝块上」，Genio 720 的 NPU 用 Qwen3-1.7B 识别指令，腕部 RealSense D435 定位方块。LangGraph 调用抓取与夹爪工具，MoveIt 2 计算路径，机械臂结合关节反馈执行动作。拆垛时，系统会重新定位顶块、寻找桌面空位，并用 RGB-D 图像复核放置结果。

## 项目入口

| 位置 | 用途 |
| --- | --- |
| [控制程序](app/) | 中文指令、NPU 推理、相机感知、轨迹规划及 RM75 真机控制。板端入口为 [real.py](app/real.py)。 |
| [机器人模型](assets/) | 七轴 RM75 的 URDF、10 个 STL 网格和工作站配置示例。 |
| [网页](web/) | 指令输入、相机画面、运行状态和停止按钮。 |
| [部署工具](deploy/) | 准备板端依赖、构建 ARM64 应用镜像并选择相机设备。 |
| [验收摘要](validation/) | 原工作站的离线路径、NPU 计时、强光复拍及真机堆叠与拆垛记录。 |

## 在已有 Genio 720 环境中构建

目标环境为 Genio 720 ARM64、Docker、ROS 2 Jazzy / MoveIt 2、RM75 三代控制器和腕部 D435。构建需要现成的 ROS / MoveIt 基础环境、板端 Python 依赖、MediaTek Neuron 运行库，以及适配本板的 Qwen3-1.7B 编译权重和分词器。模型支持信息见[联发科 Genio 720 模型文档](https://genio.mediatek.com/doc/iot-aihub/ai_hub/model_zoo/litert_gai/litert_gai_g720.html)。

先在开发板上克隆源码，并准备工作站配置。

~~~bash
git clone https://github.com/lihong0416/rm75_720.git
cd rm75_720
cp assets/robot.example.json assets/robot.json
cp app/real_calibration.example.json app/real_calibration.json
~~~

在 `assets/robot.json` 中填写机械臂地址、相机序列号和本工作站的示教点。在 `app/real_calibration.json` 中填写同一台 D435 的序列号、内参和实测手眼变换。示例中的坐标来自一套特定安装，真机使用前需要按实际工装复核工具坐标、放置点及桌面几何。可直接使用本工作站原有的这两份配置文件。

在板上准备好依赖后执行以下命令。`deploy/seed-board` 默认从 `/data/robot720` 读取已配置环境，也可用 `RM75_SEED` 指定其根目录。脚本里列有基础文件系统、Neuron 工具和模型的具体目录。`fetch-sdk.py` 从 PyPI 取固定版本的机械臂与 RealSense SDK 并校验哈希。

~~~bash
./deploy/seed-board
python3 deploy/fetch-sdk.py build/wheels
./deploy/build-board
~~~

持有完整离线安装介质时，也可将 [install-rm75](deploy/install-rm75) 与配套的源码压缩包、ARM64 镜像、模型包和校验清单放在同一目录，从开发板运行安装脚本。这些镜像和模型需另行准备。

## 启动与检查

在展示电脑上的项目目录运行 [connect720](connect720)，将 `board-user@board-host` 换成实际的 SSH 用户和开发板地址。

~~~bash
./connect720 board-user@board-host
~~~

在打开的板端终端执行以下命令，随后在电脑浏览器打开 `http://127.0.0.1:18735/`。网页示例会填入输入框，点击「发送指令」才会执行任务。

~~~bash
cd ~/rm75_720
./run-rm75
~~~

也可以在板端单独运行以下检查，依次验证意图分类、控制器与 MoveIt 的正运动学、相机采集，以及实时场景中的路径试算。

~~~bash
./run-rm75 --model-check
./run-rm75 --controller-check
./run-rm75 --camera-check
./run-rm75 --check
~~~

## 原工作站的验收记录

2026 年 12 月 1 日，首次堆叠松爪后的图像复核受强光影响，随后在静止观察位测得红块顶面比蓝块原顶面高 25.9 mm，两块中心的水平偏差为 3.5 mm。一次拆垛用时 36.27 秒，其中 NPU 分类用时 2.991 秒，结束时两块中心相距 84.6 mm。[真机记录](validation/real-run.json) · [强光复拍记录](validation/sunlight-check.json)

仓库还附有使用已记录 RGB-D 帧与关节状态得到的[离线路径摘要](validation/recorded-plan.json)，以及三条中文指令的 [NPU 计时](validation/npu-latency.json)。
