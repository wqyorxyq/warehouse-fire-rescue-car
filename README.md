# 仓库消防救援巡检小车

基于 Raspberry Pi 和 Yahboom Raspbot 的仓库消防巡检小车项目。系统通过摄像头、红外巡线、超声波测距、离线语音板和网页控制台，实现火焰识别、人员识别、安全标识记录、自动巡线、避障绕行、语音报警和人员引导。

## 功能特点

- 自动巡线巡检：沿黑线运行，支持网页启动、停止、复位和紧急停止。
- 动态火焰检测：结合火焰颜色、局部运动、形变和闪烁特征，降低静态火焰图片误触发。
- 人员与安全目标识别：识别人脸、安全出口、灭火器和方向标识，按“最近经过的安全出口或灭火器”执行引导。
- 超声波避障：前方近距离障碍触发右转、直行、左转、越障并恢复巡线；网页端可开关。
- 离线语音与音频报警：接入 Yahboom 官方语音板，设备缺失时自动降级，不中断巡检逻辑。
- Web 控制台：展示实时摄像头画面、状态、识别记录、事件日志，并提供演示测试入口。

## 目录结构

```text
.
├── assets/                 # 音频、模板图和离线自检图片
├── legacy_car_core/        # 小车底层巡线、硬件、语音和标识识别代码
├── models/yolo-front-face/ # YOLO 正脸检测训练结果与权重
├── src/warehouse_car/      # 消防巡检小车主程序
├── tools/                  # YOLO 数据处理与辅助脚本
├── install_dependencies.sh # Raspberry Pi OS 依赖安装脚本
├── run.sh                  # 主程序启动脚本
└── self_check.py           # 离线自检脚本
```

## 运行环境

建议使用 Raspberry Pi OS，并准备以下硬件或模块：

- Yahboom Raspbot / Raspberry Pi 小车底盘
- OpenCV 可访问的 USB 或 CSI 摄像头
- 四路红外巡线模块
- 超声波测距模块
- Yahboom 离线语音板（可选）
- 扬声器或音频输出设备（可选）

系统依赖优先通过 apt 安装：

```bash
sudo bash install_dependencies.sh
```

## 快速启动

```bash
git clone <your-repo-url>
cd warehouse-fire-rescue-car
python3 self_check.py
./run.sh
```

启动后在浏览器打开：

```text
http://<小车IP>:8000
```

本机调试时可以使用模拟后端：

```bash
CAR_BACKEND=mock CAR_VOICE_ENABLED=0 ./run.sh
```

## 常用配置

以下配置通过环境变量设置：

| 变量 | 作用 | 默认值 |
| --- | --- | --- |
| `CAR_HTTP_PORT` | Web 控制台端口 | `8000` |
| `CAR_BACKEND` | 硬件后端：`auto`、`legacy`、`mock` | `auto` |
| `CAR_VIDEO_SOURCE` | 摄像头编号或视频路径 | 自动扫描 |
| `CAR_PATROL_SPEED` | 正常巡线速度 | `10` |
| `CAR_VOICE_ENABLED` | 是否启用离线语音板 | `true` |
| `CAR_VOICE_SERIAL_PORT` | 语音板串口 | `/dev/myspeech` |

## 自检

仓库整理后保留了离线自检入口：

```bash
python3 self_check.py
```

自检会检查 Python 语法、主程序导入、运行脚本、必要资源、音频文件、YOLO 权重和缓存残留。真实车辆的摄像头角度、巡线速度、避障时间、掉头角度和语音板串口仍需在实车上标定。

## 大文件说明

仓库只保留源码、必要资源和较小的模型权重。训练原图、演示视频、答辩材料和报告原件不纳入 Git 历史，避免仓库体积过大，也避免公开无关文件。

## 作者

王沁扬
