# Custom CNN — 手写反向传播与梯度下降

一个完全从底层实现的卷积神经网络图像识别项目。**不使用任何自动微分库**，所有反向传播、梯度下降（GD）和随机梯度下降（SGD）均基于 NumPy 手写实现。PyTorch 仅用于 MNIST 数据集的加载。

## ✨ 特性

- **手写自动微分引擎** — 基于计算图 + 拓扑排序的反向传播，支持矩阵乘法、加法、ReLU 等算子的梯度计算
- **底层卷积实现** — Conv2d 使用 im2col 方法将卷积转换为矩阵乘法，前向/反向均手写
- **MaxPool2d 向量化** — 使用 `as_strided` 提取滑动窗口，`np.add.at` 散射梯度
- **两种优化器** — GD（全量梯度下降）和 SGD（带动量的随机梯度下降）
- **条件计算图构建** — 推理时 (`requires_grad=False`) 不构建反向图，节省内存

## 🏗️ 项目结构

```
custom-cnn/
├── core/                    # 底层手写模块
│   ├── tensor.py            # Tensor 类 + 自动微分引擎
│   ├── layers.py            # Conv2d, MaxPool2d, ReLU, Flatten, Linear
│   ├── loss.py              # CrossEntropyLoss
│   ├── optim.py             # GD, SGD（动量）
│   ├── model.py             # Sequential 模型容器
│   └── __init__.py          # 模块导出
├── cnn_model.py             # CNN 模型定义
├── train.py                 # 训练脚本
├── requirements.txt         # 依赖
└── README.md
```

## 🔧 核心设计与实现

### Tensor 自动微分引擎 ([tensor.py](core/tensor.py))

每个 Tensor 操作（`@`、`+`、`*`、`sum` 等）在 `requires_grad=True` 时自动构建计算图：

```
x @ W + b
  │
  ├── t1 = x @ W    → _backward_fn = _backward_matmul, _prev = [x, W]
  └── t2 = t1 + b   → _backward_fn = _backward_add,     _prev = [t1, b]
```

`backward()` 方法对所有节点进行拓扑排序，从 loss 反向遍历，依次执行每个节点的 `_backward_fn`，将梯度累积到叶子节点。反向传播完成后自动清理中间节点的计算图，防止内存泄漏。

### Conv2d 前向/反向 ([layers.py](core/layers.py))

```python
# 前向：im2col 将滑动窗口转为列矩阵 → 矩阵乘法
cols = im2col(x_padded, kh, kw)      # (N*H*W, C*kh*kw)
out = cols @ W_flat.T                 # (N*H*W, out_channels)

# 反向：
dW = grad_flat.T @ cols               # 卷积核梯度
dx = col2im(grad_flat @ W_flat, ...)  # 输入梯度
```

### Conv2d → MaxPool2d → Linear 完整反向传播链

```
loss
 └── CrossEntropy.backward
      └── Linear.backward (matmul / add)
           └── ReLU.backward
                └── Linear.backward
                     └── Flatten.backward
                          └── MaxPool2d.backward
                               └── ReLU.backward
                                    └── Conv2d.backward (im2col / col2im)
                                         └── ReLU.backward
                                              └── Conv2d.backward
```

## 🧠 CNN 模型结构

```
Conv2d(1→8, 3×3, pad=1)   → ReLU  → MaxPool2d(2×2)     # 28×28 → 8×14×14
Conv2d(8→16, 3×3, pad=1)  → ReLU  → MaxPool2d(2×2)     # 8×14×14 → 16×7×7
Flatten                                                   # 16×7×7 → 784
Linear(784→128)            → ReLU
Linear(128→10)                                            # 输出 10 类 logits
```

总参数量：**103,018**

## 📊 训练结果

在 MNIST 5000 张训练 / 1000 张测试样本上，使用 SGD (lr=0.01, momentum=0.9)，batch_size=64，训练 5 个 epoch：

```
Epoch 1 | Train Loss: 0.9783 | Train Acc: 70.53% | Test Acc: 85.16%
Epoch 2 | Train Loss: 0.2600 | Train Acc: 92.05% | Test Acc: 91.23%
Epoch 3 | Train Loss: 0.1541 | Train Acc: 95.02% | Test Acc: 93.13%
Epoch 4 | Train Loss: 0.1141 | Train Acc: 96.60% | Test Acc: 95.98%
Epoch 5 | Train Loss: 0.0754 | Train Acc: 97.65% | Test Acc: 96.23%
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- NumPy
- PyTorch + torchvision（仅用于数据加载）

### 安装

```bash
git clone https://github.com/zikang888/custom-cnn.git
cd custom-cnn
pip install -r requirements.txt
```

### 训练

```bash
python train.py
```

默认使用 5000 张训练图像和 1000 张测试图像。如需在全量 MNIST（60000 / 10000）上训练，修改 [train.py](train.py) 中的配置：

```python
TRAIN_SUBSET = 60000
TEST_SUBSET = 10000
```

### 切换优化器

在 [train.py](train.py) 中将 `SGD` 替换为 `GD` 即可使用全量梯度下降：

```python
from core import GD
optimizer = GD(model.parameters(), lr=0.01)
```

## 📖 学习价值

本项目适合深入理解以下概念：

1. **计算图与拓扑排序** — 自动微分的核心数据结构
2. **im2col 卷积实现** — 理解 Conv2d 的矩阵乘法本质
3. **梯度下降的数学推导** — 从链式法则到参数更新
4. **动量 SGD** — 理解指数加权移动平均在优化中的作用
5. **Softmax + CrossEntropy** — 数值稳定的 log-sum-exp 技巧

## 📄 License

MIT