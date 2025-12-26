桥梁钢缆缺陷目标检测数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f41a304cb5074e71a583b0b8e614a754.png)

1100张
//**3种检测目标：
'Slippage'：滑移
'corrosion'：腐蚀
'crack'：裂纹
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/36aa762272f64a57acd7d5b621d36d3f.png)

带标注 -YOLO格式 直接用于训练![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ef0439588493496db443a6b36bc9ccaf.png)
***

## 以下所有代码仅供参考：

***

理解和使用桥梁钢缆缺陷目标检测数据集（YOLO格式），我们将完成以下几个步骤：

1. **数据集概述**：了解数据集的结构和内容。
2. **加载和可视化数据**：编写代码来加载和可视化数据集中的样本。
3. **模型训练**：使用YOLOv5进行训练。
4. **评估模型**：评估训练后的模型性能。
5. **预测和结果展示**：对新数据进行预测并展示结果。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e9546ca6081d4def9d6553dffd893417.png)

### 1. 数据集概述

假设你的数据集已经准备好，并且是以YOLO格式存储的。YOLO格式的数据集通常包括以下文件：
- 图像文件夹（例如 `images/`）
- 标签文件夹（例如 `labels/`）
- 类别文件（例如 `classes.txt`）

类别文件 `classes.txt` 内容如下：
```
Slippage
corrosion
crack
```

每个图像对应的标签文件是一个文本文件，每行表示一个边界框，格式为：
```
<class_id> <x_center> <y_center> <width> <height>
```
其中 `<class_id>` 是类别的索引（从0开始），`<x_center>`、`<y_center>`、`<width>` 和 `<height>` 是归一化的值（范围在0到1之间）。

### 2. 加载和可视化数据

我们将编写代码来加载和可视化数据集中的样本。

#### 可视化代码 `visualize_data.py`

```python
[<title="Visualizing YOLO Dataset">]
import os
import cv2
import numpy as np
from matplotlib import pyplot as plt

# Path to dataset
data_dir = 'path/to/dataset'
image_dir = os.path.join(data_dir, 'images')
label_dir = os.path.join(data_dir, 'labels')
classes_file = os.path.join(data_dir, 'classes.txt')

# Read classes
with open(classes_file, 'r') as f:
    classes = [line.strip() for line in f.readlines()]

def plot_one_box(x, img, color=None, label=None, line_thickness=None):
    tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
    color = color or [random.randint(0, 255) for _ in range(3)]
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
    if label:
        tf = max(tl - 1, 1)  # font thickness
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
        cv2.putText(img, label, (c1[0], c1[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf, lineType=cv2.LINE_AA)

def load_image_and_labels(image_path, label_path, image_shape=(640, 640)):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    
    labels = []
    with open(label_path, 'r') as f:
        for line in f.readlines():
            class_id, x_center, y_center, width, height = map(float, line.split())
            x_min = int((x_center - width / 2) * w)
            y_min = int((y_center - height / 2) * h)
            x_max = int((x_center + width / 2) * w)
            y_max = int((y_center + height / 2) * h)
            labels.append([x_min, y_min, x_max, y_max, int(class_id)])
    
    return image, labels

def visualize_sample(image_path, label_path):
    image, labels = load_image_and_labels(image_path, label_path)
    for label in labels:
        x_min, y_min, x_max, y_max, class_id = label
        plot_one_box([x_min, y_min, x_max, y_max], image, label=f'{classes[class_id]} {conf:.2f}' if conf else f'{classes[class_id]}')
    plt.imshow(image)
    plt.axis('off')
    plt.show()

# Visualize a random sample
import random
image_files = os.listdir(image_dir)
random_image_file = random.choice(image_files)
image_path = os.path.join(image_dir, random_image_file)
label_path = os.path.join(label_dir, random_image_file.replace('.jpg', '.txt'))
visualize_sample(image_path, label_path)
```

请将 `path/to/dataset` 替换为实际的数据集路径。

### 3. 模型训练

我们将使用YOLOv5进行训练。首先，确保你已经安装了YOLOv5所需的库。

#### 安装YOLOv5依赖

```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

#### 训练脚本 `train_yolov5.py`

```python
[<title="Training YOLOv5 on Bridge Cable Defect Dataset">]
import os
import torch
from pathlib import Path

# Set paths
dataset_root = Path('path/to/dataset')
images_folder = dataset_root / 'images'
labels_folder = dataset_root / 'labels'
classes_file = dataset_root / 'classes.txt'

# Create YOLOv5 required structure
os.makedirs(dataset_root / 'train/images', exist_ok=True)
os.makedirs(dataset_root / 'train/labels', exist_ok=True)
os.makedirs(dataset_root / 'val/images', exist_ok=True)
os.makedirs(dataset_root / 'val/labels', exist_ok=True)

# Split dataset into train and val sets (80% train, 20% val)
all_images = list(images_folder.glob('*.jpg'))
num_train = int(len(all_images) * 0.8)

for idx, img_path in enumerate(all_images):
    lbl_path = labels_folder / (img_path.stem + '.txt')
    if idx < num_train:
        dst_img_path = dataset_root / 'train/images' / img_path.name
        dst_lbl_path = dataset_root / 'train/labels' / lbl_path.name
    else:
        dst_img_path = dataset_root / 'val/images' / img_path.name
        dst_lbl_path = dataset_root / 'val/labels' / lbl_path.name
    
    img_path.rename(dst_img_path)
    lbl_path.rename(dst_lbl_path)

# Create dataset.yaml
yaml_content = f"""
train: ./train/images
val: ./val/images

nc: 3
names: ['Slippage', 'corrosion', 'crack']
"""

with open(dataset_root / 'dataset.yaml', 'w') as f:
    f.write(yaml_content)

# Train YOLOv5
!python train.py --img 640 --batch 16 --epochs 50 --data dataset.yaml --cfg yolov5s.yaml --weights yolov5s.pt
```

请将 `path/to/dataset` 替换为实际的数据集路径。

### 4. 评估模型

训练完成后，我们可以评估模型的性能。

#### 评估脚本 `evaluate_yolov5.py`

```python
[<title="Evaluating Trained YOLOv5 Model">]
import os
import torch
from pathlib import Path

# Set paths
dataset_root = Path('path/to/dataset')
weights_path = 'runs/train/exp/weights/best.pt'  # Update this path based on your training results

# Evaluate YOLOv5
!python val.py --data {dataset_root}/dataset.yaml --weights {weights_path} --img 640
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fbc2bd8f6747449f981bfff3a369098b.png)

### 5. 预测和结果展示

最后，我们将使用训练好的模型对新数据进行预测并展示结果。

#### 预测和结果展示代码 `predict_yolov5.py`

```python
[<title="Predicting with Trained YOLOv5 Model">]
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from matplotlib import pyplot as plt
from utils.general import non_max_suppression, scale_coords, set_logging
from models.experimental import attempt_load

# Set paths
dataset_root = Path('path/to/dataset')
weights_path = 'runs/train/exp/weights/best.pt'  # Update this path based on your training results
test_image_path = 'path/to/test/image.jpg'  # Path to test image

# Load model
model = attempt_load(weights_path, map_location='cpu')  # load FP32 model
stride = int(model.stride.max())  # model stride
imgsz = 640

# Prepare input image
set_logging()
img0 = cv2.imread(test_image_path)  # BGR
assert img0 is not None, f'Image Not Found {test_image_path}'
img = letterbox(img0, new_shape=imgsz, stride=stride)[0]

# Convert
img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
img = np.ascontiguousarray(img)

img = torch.from_numpy(img).to('cpu')
img = img.float()  # uint8 to fp32
img /= 255.0  # 0 - 255 to 0.0 - 1.0
if img.ndimension() == 3:
    img = img.unsqueeze(0)

# Inference
pred = model(img, augment=False)[0]

# Apply NMS
pred = non_max_suppression(pred, 0.25, 0.45, classes=None, agnostic=False)

# Process detections
for i, det in enumerate(pred):  # detections per image
    p, s, im0, frame = test_image_path, '', img0.copy(), getattr(detected, 'frame', 0)

    gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
    if len(det):
        # Rescale boxes from img_size to im0 size
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

        # Print results
        for c in det[:, -1].unique():
            n = (det[:, -1] == c).sum()  # detections per class
            s += f"{n} {classes[int(c)]}{'s' * (n > 1)}, "  # add to string

        # Write results
        for *xyxy, conf, cls in reversed(det):
            label = f'{classes[int(cls)]} {conf:.2f}'
            plot_one_box(xyxy, im0, label=label, color=[random.randint(0, 255) for _ in range(3)], line_thickness=3)

# Display the result
plt.imshow(cv2.cvtColor(im0, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()
```

请将 `path/to/dataset` 和 `path/to/test/image.jpg` 替换为实际的数据集路径和测试图像路径。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/51c5b1f8c053455c8b9624b0baecbca4.png)

### 总结

通过以上步骤，你可以从头开始构建一个完整的流程来处理桥梁钢缆缺陷目标检测数据集，并使用YOLOv5进行训练、评估和预测。以下是所有相关的代码文件：

1. **可视化数据集** (`visualize_data.py`)
2. **训练YOLOv5模型** (`train_yolov5.py`)
3. **评估模型性能** (`evaluate_yolov5.py`)
4. **预测和结果展示** (`predict_yolov5.py`)


