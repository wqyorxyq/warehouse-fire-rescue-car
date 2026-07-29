# YOLO 正脸检测模型

本目录保留最终训练输出中的轻量权重和训练指标：

- `weights/best.pt`：验证效果最好的权重。
- `weights/last.pt`：最后一轮训练权重。
- `results.csv`：训练过程指标。

训练原图未纳入仓库。如需重新训练，可将本地数据集放到项目根目录的 `yolo数据集/`，再按 `tools/yolo_front_face_pipeline.py` 中的路径约定运行。
