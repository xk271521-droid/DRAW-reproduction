import torch
import torch.nn as nn

class AttentionWindow(nn.Module):
    """
    DRAW 二维可微空间高斯注意力机制（Selective Attention Model）
    对应原论文 Section 3.2 & Section 3.3，公式 (19) - (29)
    """
    def __init__(self, img_height, img_width, patch_size):
        super(AttentionWindow, self).__init__()
        self.A = img_height    # 图像高度 A (如 28)
        self.B = img_width     # 图像宽度 B (如 28)
        self.N = patch_size    # 注意力补丁大小 N (如 5)

        # 预注册坐标网格缓冲张量，避免在 T=64 循环内重复分配显存（数学完全等价）
        self.register_buffer("grid", torch.arange(self.N, dtype=torch.float32).view(1, -1), persistent=False)
        self.register_buffer("a_coords", torch.arange(self.A, dtype=torch.float32).view(1, 1, -1), persistent=False)
        self.register_buffer("b_coords", torch.arange(self.B, dtype=torch.float32).view(1, 1, -1), persistent=False)

    def forward(self, h_dec, param_linear):
        """
        根据解码器隐状态 h_dec 计算 5 个几何注意力参数，并生成高斯滤波器矩阵 F_X, F_Y 以及强度 gamma
        """
        # 线性映射预测 5 个标量：(g_X_raw, g_Y_raw, log_sigma2, log_delta, log_gamma)
        params = param_linear(h_dec)
        gx_raw, gy_raw, log_sigma2, log_delta, log_gamma = params.split(1, dim=1)

        # 公式 (22), (23): 计算网格中心坐标 (g_X, g_Y)
        gx = (self.A + 1) / 2.0 * (gx_raw + 1.0)
        gy = (self.B + 1) / 2.0 * (gy_raw + 1.0)

        # 公式 (24): 计算相邻滤波器步长 (delta)，控制缩放级别
        delta = (max(self.A, self.B) - 1.0) / (self.N - 1.0) * torch.exp(log_delta)

        # 方差与强度因子
        sigma2 = torch.exp(log_sigma2)
        gamma = torch.exp(log_gamma)

        # 公式 (19), (20): 计算 N 个高斯核在 X 和 Y 方向的中心坐标 mu_x, mu_y
        mu_x = gx + (self.grid - self.N / 2.0 + 0.5) * delta   # [batch, N]
        mu_y = gy + (self.grid - self.N / 2.0 + 0.5) * delta   # [batch, N]

        mu_x = mu_x.unsqueeze(2)        # [batch, N, 1]
        mu_y = mu_y.unsqueeze(2)        # [batch, N, 1]
        sigma2_u = sigma2.unsqueeze(2)  # [batch, 1, 1]
        denom = 2.0 * sigma2_u + 1e-8

        # 公式 (25), (26): 计算一维高斯滤波核响应并进行行归一化
        Fx = torch.exp(- (self.a_coords - mu_x) ** 2 / denom)  # [batch, N, A]
        Fx = Fx / (Fx.sum(dim=2, keepdim=True) + 1e-8)

        Fy = torch.exp(- (self.b_coords - mu_y) ** 2 / denom)  # [batch, N, B]
        Fy = Fy / (Fy.sum(dim=2, keepdim=True) + 1e-8)

        return Fx, Fy, gamma, gx, gy, delta
