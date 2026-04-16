# Face Attendance System | 人脸考勤系统

基于 **YOLOv11** 人脸检测 + **face_recognition** 人脸识别的智能签到系统。

## Features | 功能特点

- **YOLOv11 人脸检测** — 实时检测画面中的所有人脸区域
- **face_recognition 识别** — 将检测到的人脸与注册人脸库比对匹配
- **去重签到计数** — 同一人多次出现只记录一次
- **实时显示** — 边界框、姓名、置信度、签到人数实时overlay
- **签到记录导出** — 退出后自动导出 CSV 文件
- **图片/视频流双模式** — 支持摄像头实时签到，也支持图片批量检测

## Pipeline | 技术流程

```
摄像头/图片
    ↓
YOLOv11 检测人脸区域
    ↓
裁剪人脸 → face_recognition 编码
    ↓
与人脸特征库比对 → 匹配姓名
    ↓
去重记录 → 导出 CSV
```

## Quick Start | 快速开始

### 1. 安装依赖

```bash
conda create -n face-attend python=3.10 -y
conda activate face-attend

# GPU 版 PyTorch（需要 CUDA 12.1）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

> **Windows 安装 dlib**：`pip install cmake` 后再 `pip install dlib`，或使用 `conda install -c conda-forge dlib`

### 2. 准备人脸库

在 `face_db/` 下为每个人创建以姓名命名的文件夹，放入 3~5 张清晰正面照：

```
face_db/
├── 张三/
│   ├── 01.jpg
│   └── 02.jpg
└── 李四/
    └── 01.jpg
```

构建特征库：
```bash
python scripts/build_face_db.py
```

### 3. 准备训练数据（YOLO 人脸检测模型）

**方式一**：生成合成测试数据（快速验证）
```bash
python scripts/prepare_dataset.py --generate 200
```

**方式二**：使用 OpenCV 自动标注你自己的照片
```bash
python scripts/prepare_dataset.py --auto-label path/to/photos/
```

**方式三**：转换 WIDER FACE 真实数据集
```bash
# 1. 下载 WIDER FACE：http://shuoyang1213.me/WIDERFACE/
# 2. 解压后运行：
python scripts/convert_wider_face.py --input wider_face/ --output dataset/
```

### 4. 训练 YOLOv11 人脸检测模型

```bash
python scripts/train_yolo.py
```

训练完成后模型保存在 `runs/detect/runs/face/exp*/weights/best.pt`。

### 5. 运行签到系统

```bash
# 摄像头实时签到
python scripts/attendance_system.py

# 图片批量检测
python scripts/detect_image.py --image test.jpg
python scripts/detect_image.py --dir test_images/
```

签到系统操作：
- 按 **q** — 退出，自动导出签到记录 CSV
- 按 **s** — 手动截图保存

## Project Structure | 项目结构

```
.
├── dataset/                    # YOLO 训练数据集
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── face_data.yaml
├── face_db/                    # 人脸识别特征库
│   ├── 张三/
│   ├── 李四/
│   └── encodings.pkl           # 自动生成
├── scripts/
│   ├── prepare_dataset.py      # 数据集准备（合成数据 / 自动标注）
│   ├── convert_wider_face.py    # WIDER FACE → YOLO 格式转换
│   ├── train_yolo.py           # 训练 YOLOv11 人脸检测模型
│   ├── build_face_db.py        # 构建人脸特征库
│   ├── attendance_system.py    # 核心签到系统（摄像头模式）
│   └── detect_image.py         # 图片批量检测模式
├── runs/                       # YOLO 训练输出
├── attendance_log/             # 签到记录 CSV 输出
├── yolo11n.pt                  # YOLOv11 预训练模型
├── requirements.txt
└── README.md
```

## Scripts Reference | 脚本说明

| Script | Description |
|--------|-------------|
| `prepare_dataset.py` | 生成合成人脸数据，或用 OpenCV 自动标注真实图片 |
| `convert_wider_face.py` | 将 WIDER FACE 数据集转换为 YOLO TXT 格式 |
| `train_yolo.py` | 训练 YOLOv11 人脸检测模型 |
| `build_face_db.py` | 读取 `face_db/` 下的照片，生成 `encodings.pkl` 特征库 |
| `attendance_system.py` | 摄像头实时签到，去重计数，导出 CSV |
| `detect_image.py` | 对单张/多张图片进行人脸检测与识别 |

## Configuration | 配置参数

在 `attendance_system.py` 顶部可调整：

```python
YOLO_MODEL_PATH = "runs/detect/runs/face/exp12/weights/best.pt"
FACE_DB_PATH = "face_db/encodings.pkl"
CAMERA_ID = 0                          # 摄像头编号
CONFIDENCE_THRESHOLD = 0.5             # YOLO 检测置信度
RECOGNITION_TOLERANCE = 0.5            # 人脸识别容忍度（越小越严格）
SKIP_FRAMES = 2                        # 跳帧数（提升FPS）
```

## Dependencies | 依赖

- `ultralytics >= 8.0.0` — YOLOv11
- `face_recognition >= 1.3.0` — 人脸识别
- `dlib >= 19.24` — face_recognition 底层依赖
- `opencv-python >= 4.8.0` — 图像处理
- `numpy >= 1.24`
- `pandas >= 2.0` — CSV 导出

## References | 参考资源

- [Ultralytics YOLOv11](https://docs.ultralytics.com)
- [face_recognition](https://github.com/ageitgey/face_recognition)
- [WIDER FACE Dataset](http://shuoyang1213.me/WIDERFACE/)
