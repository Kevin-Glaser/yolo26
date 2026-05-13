# YOLO26 目标检测微调项目

基于 YOLO26-M (yolo26m.pt) 的自定义目标检测模型微调，实现对手机、眼镜、人等物品的实时识别。

**当前识别效果良好的类别**: cellphone (手机), glasses (眼镜), human (人)

## 项目结构

```
.
├── best.pt              # 微调后的模型权重
├── gen_imgs.py          # 摄像头图像采集脚本
├── yolo26-detect.py     # 微调模型实时推理脚本
├── yolo26-infer.py      # 预训练模型推理脚本
├── yolo26m.pt           # YOLO26m 预训练权重
├── yolo26n.pt           # YOLO26n 预训练权重
└── README.md
```

## 环境搭建

```bash
# 安装核心依赖
uv pip install supervision labelme labelme2yolo huggingface_hub google_cloud_audit_log

# 安装 PyTorch (CUDA 13.0)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 安装 YOLO26
uv pip install ultralytics
```

提供了 requirements.txt 文件，但分开搭建环境是更好的选择。

## 数据采集

使用 OpenCV 通过摄像头采集图像，按 `S` 保存当前帧，按 `ESC` 退出：

```bash
python gen_imgs.py
```

图像保存至 `output_images/` 目录。

## 数据标注

1. 将采集的图像上传至 [Roboflow](https://roboflow.com/)
2. 使用 Bounding Box 工具标注物体（类别：`cellphone`、`glasses`、`human`、`screwdriver`、`sword`、`tv`）
3. 导出 YOLO 格式数据集

导出的数据集放置于 `yolo26-test/` 目录，配置示例 `data.yaml`：

```yaml
train: /path/to/yolo26-test/train
val: /path/to/yolo26-test/train
nc: 6
names: ['cellphone', 'glasses', 'human', 'screwdriver', 'sword', 'tv']
```

## 模型训练

```bash
uv run yolo detect train data=yolo26-test/data.yaml model=yolo26m.pt epochs=50 batch=8 imgsz=640 device=0
```

训练完成后模型保存为 `best.pt`。

### 训练结果

#### 最新训练 (YOLO26m, 50 epochs, 64张图像)

| 类别 | 样本数 | Box(P) | R | mAP50 | mAP50-95 |
|------|--------|--------|-----|-------|----------|
| **all** | - | **0.933** | **0.892** | **0.962** | **0.867** |
| cellphone | 29 | 0.961 | 0.844 | 0.964 | 0.944 |
| glasses | 21 | 0.83 | 0.714 | 0.862 | 0.773 |
| human | 53 | 0.955 | 0.962 | 0.992 | 0.911 |
| screwdriver | 24 | 0.873 | 0.86 | 0.969 | 0.909 |
| sword | 28 | 0.98 | 1 | 0.995 | 0.677 |
| tv | 44 | 1 | 0.972 | 0.993 | 0.988 |

#### 历史训练记录

![训练结果](image.png)

**识别效果良好的类别**: cellphone, glasses, human, screwdriver (未测), sword (未测), tv (未测)

## 实时推理

### 微调模型（Webcam）

```bash
python yolo26-detect.py
```

- 按 `S` 保存当前帧截图
- 按 `ESC` 退出

### 预训练模型（Webcam）

```bash
python yolo26-infer.py
```

使用 YOLO26 官方预训练权重进行推理，无需训练即可识别 COCO 数据集的 80 类目标。

## 依赖

- Python 3.9+
- PyTorch 2.11+ (CUDA 13.0)
- OpenCV
- supervision 0.28+
- ultralytics

完整依赖见 `requirements.txt`。

## 参考

- [YOLO开源](https://github.com/ultralytics/ultralytics)
- [YOLO 论文](https://arxiv.org/abs/2405.14458)
- [Roboflow](https://roboflow.com/)
