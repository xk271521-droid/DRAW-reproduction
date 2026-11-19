# DRAW: Deep Recurrent Attentive Writer 论文精读与数学原理推导

## 一、 论文基本背景与核心思想

### 1.1 背景与痛点
传统的变分自编码器（VAE）通常采用前馈全连接网络或卷积神经网络，在单次前向传递中“一步到位”生成整幅图像：
$$\text{Input } x \xrightarrow{\text{Encoder}} z \xrightarrow{\text{Decoder}} \hat{x}$$
这种方式存在以下核心缺陷：
1. **违背人类作画认知**：人类画画或观察物体是一个**序列化、由浅入深、局部聚焦**的过程，绝非一瞬间平铺全景；
2. **全局生成的模糊性**：一步生成往往导致重构和采样图像边缘模糊，难以捕捉精细局部结构；
3. **计算冗余**：整张图全局计算缺乏“注意力（Attention）”机制，无法动态决定“先画哪、再画哪、局部放大还是缩小”。

### 1.2 DRAW 的核心突破
DRAW (Deep Recurrent Attentive Writer) 首次将 **双向循环神经网络（RNN/LSTM）** 与 **连续可微分的二维空间高斯注意力机制（2D Spatial Gaussian Attention）** 深度整合到变分自编码器架构中：
- 采用**时间步序列迭代**（$t = 1 \dots T$），由一个持续存在的“累加画布（Canvas）”逐步累加笔触；
- 编码器能够看到当前真实图片与当前画布的**残差（Error Image）**，动态决定下一次往哪看；
- 解码器在每一步输出画笔更新补丁，并自主控制画笔的**中心坐标 $(g_X, g_Y)$、步长/缩放尺度 $\delta$、方差/模糊度 $\sigma^2$ 以及下笔强度 $\gamma$**；
- 整个流程在数学上完全连续、可微分，可以直接端到端使用反向传播与 Adam 优化器训练。

---

## 二、 完整数学公式与数据流推导

### 2.1 整体时序循环与画布累加架构
在每一个时间步 $t \in \{1, 2, \dots, T\}$：
1. **画布初始化**：$c_0 = 0$（初始为空白画布）；
2. **残差图像计算（Error Vector）**：
   $$\hat{x}_t = x - \sigma(c_{t-1})$$
   其中 $\sigma$ 为 Sigmoid 函数，$\sigma(c_{t-1})$ 表示前一步画布解码出的概率图像。
3. **读取操作（Read with Attention）**：
   $$r_t = \text{read}(x, \hat{x}_t, h_{t-1}^{dec}) = \gamma \cdot [F_Y x F_X^T, \; F_Y \hat{x}_t F_X^T]$$
   通过前一步解码器隐状态 $h_{t-1}^{dec}$ 预测当前观察区域，提取尺寸为 $N_R \times N_R$ 的局部注视块（Glimpse）。
4. **编码器更新**：
   $$h_t^{enc} = \text{LSTM}^{enc}(h_{t-1}^{enc}, [r_t, h_{t-1}^{dec}])$$
5. **隐空间高斯重参数化采样（Q 分布）**：
   $$\mu_t = W_{\mu} h_t^{enc} + b_{\mu}$$
   $$\log \sigma_t = W_{\sigma} h_t^{enc} + b_{\sigma}, \quad \sigma_t = \exp(\log \sigma_t)$$
   $$z_t = \mu_t + \sigma_t \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
6. **解码器更新**：
   $$h_t^{dec} = \text{LSTM}^{dec}(h_{t-1}^{dec}, z_t)$$
7. **写入操作（Write with Attention）**：
   $$w_t = W_{write}(h_t^{dec}) \quad (N_W \times N_W \text{ 尺寸画笔补丁})$$
   $$\text{write}(h_t^{dec}) = \frac{1}{\hat{\gamma}} \hat{F}_Y^T w_t \hat{F}_X$$
8. **画布累加更新**：
   $$c_t = c_{t-1} + \text{write}(h_t^{dec})$$

---

### 2.2 二维连续高斯注意力机制（Selective Attention Grid）

如何让神经网络自主“看”和“写”且保持**梯度处处可导**？DRAW 的灵魂在于设计了连续可微的**高斯滤波器矩阵（Filter Bank）**。

#### (1) 参数动态生成
由解码器隐状态 $h^{dec}$ 经全连接层预测 5 个标量：
$$(\tilde{g}_X, \tilde{g}_Y, \log \sigma^2, \log \tilde{\delta}, \log \gamma) = W_{attn}(h^{dec})$$
通过特定尺度映射为实际几何参数：
- **网格中心坐标**：
  $$g_X = \frac{A + 1}{2} (\tilde{g}_X + 1), \quad g_Y = \frac{B + 1}{2} (\tilde{g}_Y + 1)$$
  将输出限制在图像尺寸 $A \times B$ 范围内，初态居中。
- **网格步长（控制 Zoom 缩放级别）**：
  $$\delta = \frac{\max(A, B) - 1}{N - 1} \exp(\log \tilde{\delta})$$
- **高斯核方差（模糊度）**：$\sigma^2 = \exp(\log \sigma^2)$
- **强度因子**：$\gamma = \exp(\log \gamma)$

#### (2) 高斯滤波器中心分布
对于 $N \times N$ 的网格，第 $i$ 行、第 $j$ 列滤波器的中心位置为：
$$\mu_X^i = g_X + \left(i - \frac{N}{2} - 0.5\right) \delta, \quad \forall i \in \{0, 1, \dots, N-1\}$$
$$\mu_Y^j = g_Y + \left(j - \frac{N}{2} - 0.5\right) \delta, \quad \forall j \in \{0, 1, \dots, N-1\}$$

#### (3) 滤波器组矩阵 $F_X, F_Y$
矩阵 $F_X \in \mathbb{R}^{N \times A}$ 与 $F_Y \in \mathbb{R}^{N \times B}$ 定义为未归一化的一维高斯响应后行归一化：
$$F_X[i, a] = \frac{1}{Z_X^i} \exp\left( - \frac{(a - \mu_X^i)^2}{2\sigma^2} \right), \quad Z_X^i = \sum_{a=0}^{A-1} \exp\left( - \frac{(a - \mu_X^i)^2}{2\sigma^2} \right)$$
$$F_Y[j, b] = \frac{1}{Z_Y^j} \exp\left( - \frac{(b - \mu_Y^j)^2}{2\sigma^2} \right), \quad Z_Y^j = \sum_{b=0}^{B-1} \exp\left( - \frac{(b - \mu_Y^j)^2}{2\sigma^2} \right)$$

#### (4) 矩阵乘法实现的 Read 与 Write
- **读取（从 $A \times B$ 投影到 $N \times N$）**：
  $$\text{patch} = \gamma \cdot (F_Y \cdot \text{Image} \cdot F_X^T)$$
- **写入（从 $N \times N$ 逆投影还原到 $A \times B$）**：
  $$\text{canvas\_update} = \frac{1}{\hat{\gamma}} \cdot (\hat{F}_Y^T \cdot w_t \cdot \hat{F}_X)$$
所有运算完全是标准的矩阵乘法（Batch Matrix Multiplication, `torch.bmm`），GPU 上执行极快且梯度流畅。

---

### 2.3 损失函数推导（变分下界 ELBO）

模型的优化目标是最大化对数似然 $\log p(x)$，对应最小化负对数似然的变分上界：
$$\mathcal{L} = \mathcal{L}_x + \mathcal{L}_z$$

#### (1) 重构损失 $\mathcal{L}_x$
最终画布 $c_T$ 经过 Sigmoid 激活得到每个像素为 1 的伯努利概率分布 $\hat{x} = \sigma(c_T)$：
$$\mathcal{L}_x = - \sum_{i=1}^{A \times B} \left[ x_i \log \hat{x}_i + (1 - x_i) \log(1 - \hat{x}_i) \right]$$
即标准的二元交叉熵损失（Binary Cross Entropy, BCE）。

#### (2) 潜在损失（KL 散度累加） $\mathcal{L}_z$
每一时间步 $t$，后验分布 $q(z_t | h_t^{enc}) = \mathcal{N}(\mu_t, \text{diag}(\sigma_t^2))$ 与标准正态先验 $p(z_t) = \mathcal{N}(0, I)$ 之间的 KL 散度：
$$D_{KL}(q(z_t) || p(z_t)) = \frac{1}{2} \sum_{j=1}^Z \left( \mu_{t,j}^2 + \sigma_{t,j}^2 - \log(\sigma_{t,j}^2) - 1 \right)$$
将所有 $T$ 步的 KL 散度累加求和：
$$\mathcal{L}_z = \sum_{t=1}^T D_{KL}(q(z_t) || p(z_t))$$
