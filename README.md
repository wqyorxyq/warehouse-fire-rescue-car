# 仓库消防救援巡检小车

基于 Raspberry Pi 与 Yahboom Raspbot 的巡检与人员引导项目。将红外巡线、超声波避障、摄像头识别和语音提示组合成一个可从浏览器操作的控制系统。

**想先看看界面？** 无需连接小车，可先运行模拟硬件模式。**准备部署实车？** 按下方 Raspberry Pi 步骤安装依赖，再检查硬件状态。

## 控制台预览

![消防巡检小车 Web 控制台：运行控制、避障设置、实时状态与事件日志](docs/dashboard-mock.png)

截图为真实服务的 **mock 硬件模式**，未连接摄像头，画面区为空；展示控制台结构，不代表实车识别或救援效果。

## 主要能力

- **巡线与控制**：启动、停止、复位、紧急停止，以及正常巡线速度调节。
- **动态火焰检测**：结合颜色、局部运动、形变和闪烁特征，减少静态火焰图片误触发。
- **人脸与安全标识检测**：记录人员、安全出口、灭火器及方向标识。
- **人员引导流程**：使用最近经过的安全出口或灭火器作为目标，到达后等待人员确认。
- **超声波避障**：通过转向、侧移与恢复巡线绕过障碍，网页端可开关。
- **语音与监控**：可选离线语音板和音频报警；控制台展示视频流、识别记录和事件日志。

## 获取项目

准备 Git 与 Python 3.10 或更新版本。以下路径均以仓库根目录为基准。

```sh
git clone https://github.com/wqyorxyq/warehouse-fire-rescue-car.git
cd warehouse-fire-rescue-car
```

## 方式一：先体验模拟硬件模式

此模式适合了解页面、状态切换和演示接口。`mock` 只模拟小车硬件，不会生成真实摄像头画面，也不能验证电机、传感器或实车运动。

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python numpy pyserial
$env:PYTHONPATH = 'src'
$env:CAR_BACKEND = 'mock'
$env:CAR_VOICE_ENABLED = '0'
$env:CAR_HOST = '127.0.0.1'
.\.venv\Scripts\python.exe -B -m warehouse_car.main
```

### macOS / Linux

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install opencv-python numpy pyserial
CAR_BACKEND=mock CAR_VOICE_ENABLED=0 CAR_HOST=127.0.0.1 PYTHONDONTWRITEBYTECODE=1 bash run.sh
```

打开 **http://127.0.0.1:8000/**。初始“硬件”可能显示 `not_loaded`；点击启动巡检后，应显示 `mock`。可依次体验停止、复位，观察实时状态与日志。演示测试按钮用于触发流程，不代表摄像头已经检测到目标。结束服务按 `Ctrl+C`。

## 方式二：部署到 Raspberry Pi 小车

需要 Raspberry Pi OS、Yahboom Raspbot 底盘及其驱动库、四路红外巡线模块、超声波模块，以及 OpenCV 能访问的 USB 或 CSI 摄像头。离线语音板、扬声器为可选设备。

在树莓派上克隆仓库后，从根目录执行：

```sh
sudo bash install_dependencies.sh
python3 -B self_check.py
CAR_BACKEND=legacy PYTHONDONTWRITEBYTECODE=1 bash run.sh
```

安装脚本使用系统包管理器安装 OpenCV、NumPy、串口和音频组件；它不会安装或替代厂商的小车驱动。请先按照对应硬件的资料完成驱动和接线。`requirements.txt` 主要是依赖说明，不能代替安装脚本。

在同一网络的浏览器访问 `http://<小车IP>:8000/`，将 `<小车IP>` 替换为树莓派的实际地址。首次启动巡检会初始化硬件并可能驱动车轮，请在便于停车的测试区域操作；检查“硬件”显示 `legacy_car_core`、视频正常且距离读数合理。硬件加载失败时程序可能退回 `mock`，网页能够打开不等于已连接实车。

控制接口未实现登录鉴权，部署时应限制在可信网络。实车的巡线速度、转向时间、摄像头角度和串口需要根据实际安装标定。

## 常用配置

通过环境变量设置；完整配置见 [`config.py`](src/warehouse_car/config.py)。

| 变量 | 用途 | 默认值 |
| --- | --- | --- |
| `CAR_BACKEND` | 硬件后端：`auto` / `legacy` / `mock` | `auto` |
| `CAR_HOST` | 服务监听地址 | `0.0.0.0` |
| `CAR_HTTP_PORT` | 控制台端口 | `8000` |
| `CAR_VIDEO_SOURCE` | 摄像头编号或视频路径 | 自动扫描 |
| `CAR_PATROL_SPEED` | 正常巡线速度 | `10`，界面范围 8～12 |
| `CAR_VOICE_ENABLED` | 是否启用离线语音板 | `true` |
| `CAR_VOICE_SERIAL_PORT` | 语音板串口 | 按设备实际串口设置 |

例如改用编号为 1 的摄像头并将控制台端口设为 8001：

```sh
CAR_VIDEO_SOURCE=1 CAR_HTTP_PORT=8001 bash run.sh
```

## 代码与资源

| 目录或文件 | 内容 |
| --- | --- |
| `src/warehouse_car/` | 控制流程、识别模块、状态和 Web 服务 |
| `src/warehouse_car/static/` | 控制台 HTML、CSS、JavaScript |
| `legacy_car_core/` | 巡线、硬件、语音和底层识别适配 |
| `assets/` | 音频、标识模板和离线测试图片 |
| `models/yolo-front-face/` | 保留的 YOLO 正脸训练权重与指标 |
| `tools/` | 数据处理及训练辅助工具 |
| `self_check.py` | 语法、导入、文件和资源完整性自检 |

当前运行时的人脸检测使用 **OpenCV Haar 正脸/眼睛分类器与多帧投票**。保留 YOLO 权重并不表示主程序默认使用 YOLO 推理。Web 服务使用 Python 标准库，不依赖 Flask。

## 自检与使用边界

```sh
python3 -B self_check.py
```

自检还会扫描缓存残留，建议在干净的克隆目录、安装系统依赖后运行；仓库内的虚拟环境也可能被扫描到，影响这一项结果。该检查不替代实车测试。

- 未连接摄像头时，控制台仍可访问，但不会产生有效视频和视觉检测结果。
- “最近安全目标”按经过顺序记录，没有建立完整地图，也不提供全局路径规划。
- 模拟模式无法复现真实运动、物理避障和人员到达，不能据此判断实车性能。
- 本项目是教学与实验原型；动态火焰、人脸与标识检测的可靠性受光照、视角和设备影响。
- 训练原始数据、演示视频和报告原件未包含在仓库中。

作者：王沁扬。
