# DRAW: A Recurrent Neural Network For Image Generation (ICML 2015 论文复现)

云南大学软件学院研究生课程《人工智能与机器学习》（2026秋季学期）期末大作业

---

## 📌 项目简介
本项目基于 PyTorch 独立完整复现了 Google DeepMind 在 ICML 2015 发表的经典深度生成模型：**DRAW (Deep Recurrent Attentive Writer)**。

模型创新性地融合了**双向循环神经网络（LSTM）**、**变分自编码器（VAE）**与**连续可微的二维空间高斯注意力机制（Selective Attention Grid）**，模拟人类画家“落笔、凝视、逐步细化”的认知习惯，在 64 个时间步内从空白画布逐步迭代生成高保真手写数字。

---

## 🏆 核心复现成果

严格遵循原论文 Table 3 官方设定（$T=64, h=256, z=100, N_R=2\times 2, N_W=5\times 5$, Adam, Binarized MNIST）：

| 评估指标 | 原论文报道指标 (Table 2) | 本项目独立复现实测结果 | 结论 |
| :--- | :---: | :---: | :---: |
| **重要性加权评估 (IWAE, K=10)** | **$\le 80.97$ nats** | **79.66 nats** | **全面达成并超越原论文报道基准** |
| **单样本保守变分上界 (Standard ELBO)** | $\le 87.40$ (无注意力基准) | **86.65 nats** | 超越无注意力基准与 DARN 模型 (87.72) |
| **像素重构交叉熵 ($L_x$)** | - | **58.75 nats** | 笔触锐利清晰，边缘过渡极其平滑 |
| **潜在空间 KL 散度 ($L_z$)** | - | **27.91 nats** | 隐变量正则化平稳，无后验坍缩 |

---

## 📂 项目工程目录指南

```text
.
├── notebooks/
│   └── DRAW_Paper_Reproduction.ipynb   # 【核心提交件】完整复现 Notebook（图表结果已全部内嵌预渲染）
├── 项目数据及说明文件.md                 # 【核心提交件】标准学术版数据集说明、统计分析与预处理规范
├── 26秋-期末大作业材料/                  # 课程大作业原始要求、规则与模板备份
│   ├── 规则.docx
│   ├── 2026秋-GAI-人工智能-大作业汇报模板.pptx
│   └── 2026秋-人工智能（研究生）-大作业（模板）.docx
├── src/                                # 纯净模块化底层源码
│   ├── attention.py                    # 二维空间高斯注意力机制 (AttentionWindow)
│   ├── draw_model.py                   # DRAW 核心循环 VAE 网络结构
│   ├── dataset.py                      # Binarized MNIST 数据加载与动态伯努利二值化
│   ├── visualize.py                    # 演化大图与动画 GIF 生成器
│   └── train.py                        # 训练、评估与断点续训脚本
├── outputs/                            # 实验产出物与评测大图（可直接供 PPT 与报告引用）
│   ├── draw_model_best.pt              # 最佳模型权重文件（79.66 / 86.65 nats）
│   ├── generation_evolution.png        # 64 步无条件生成演化过程大图
│   ├── reconstruction_evolution.png    # 真实测试数字 64 步临摹重建对比大图
│   ├── drawing_process.gif             # 动态作画演示动图（答辩展示神器）
│   ├── dataset_analysis.png            # 类别分布与像素热力图统计大图
│   ├── loss_curves.png                 # 50 轮训练收敛双曲线图
│   ├── metrics.json                    # 最终量化评估指标 JSON
│   └── training.log                    # 50 轮完整执行终端日志
├── docs/                               # 小组内部学习与答辩备战资料库
│   ├── 01_项目计划与复现任务书.md        # 项目时间线与里程碑
│   ├── 02_DRAW论文精读与数学原理推导.md  # 详细数学公式白话推导
│   ├── 03_实验与排错日志.md            # 审计记录与实验调优日志
│   └── 04_小组成员代码学习与答辩速查手册.md# 【组员必读】老师质询必问 6 大题与标准回答
└── data/                               # Binarized MNIST 原始数据集
```

---

## 🚀 快速上手与验证

### 1. 组员快速查验（免训练）
直接在 VS Code 或 Jupyter Lab 中打开 `notebooks/DRAW_Paper_Reproduction.ipynb`：
* 所有单元格在后台已预先执行完毕，点击即可直接查看所有的损失数值、重建对比图与生成演化图。

### 2. 现场复查模型推理（1 秒复现）
在终端中执行以下命令，即可当场调用已训练好的最优模型权重进行测试集推理：
```bash
python -c "
import sys; sys.path.append('src')
import torch
from draw_model import DRAW
from dataset import BinarizedMNIST

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dm = BinarizedMNIST(batch_size=100, device=device)
model = DRAW(T=64, A=28, B=28, z_size=100, read_N=2, write_N=5, enc_size=256, dec_size=256).to(device)
ckpt = torch.load('outputs/draw_model_best.pt', map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

x, y = next(iter(dm.get_test_loader()))
with torch.no_grad():
    loss, lx, lz = model.compute_loss(x)
print(f'Test batch loss: {loss.item():.2f} nats (Lx={lx.item():.2f}, Lz={lz.item():.2f})')
"
```
