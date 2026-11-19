import torch
import torch.nn as nn
import torch.nn.functional as F
from attention import AttentionWindow

class DRAW(nn.Module):
    """
    DRAW: A Recurrent Neural Network For Image Generation (ICML 2015, Google DeepMind)
    严格遵循原论文 Table 3 官方实验超参数与数学定义
    """
    def __init__(self, 
                 T=64, 
                 A=28, 
                 B=28, 
                 z_size=100, 
                 read_N=2, 
                 write_N=5, 
                 enc_size=256, 
                 dec_size=256, 
                 use_attention=True):
        super(DRAW, self).__init__()
        self.T = T                    # 原论文 Table 3 官方设定: T = 64
        self.A = A                    # 图像高度 (MNIST: 28)
        self.B = B                    # 图像宽度 (MNIST: 28)
        self.z_size = z_size          # 潜在隐变量维度: 100
        self.read_N = read_N          # 读取注意力窗口大小: 2 (2x2)
        self.write_N = write_N        # 写入注意力窗口大小: 5 (5x5)
        self.enc_size = enc_size      # 编码器 LSTM 隐层大小: 256
        self.dec_size = dec_size      # 解码器 LSTM 隐层大小: 256
        self.use_attention = use_attention

        # 注意力窗口算子 (Section 3.2 & 3.3)
        if self.use_attention:
            self.read_attn = AttentionWindow(self.A, self.B, self.read_N)
            self.write_attn = AttentionWindow(self.A, self.B, self.write_N)
            self.read_param_linear = nn.Linear(self.dec_size, 5)
            self.write_param_linear = nn.Linear(self.dec_size, 5)
            read_dim = 2 * self.read_N * self.read_N
            write_patch_dim = self.write_N * self.write_N
        else:
            read_dim = 2 * self.A * self.B
            write_patch_dim = self.A * self.B

        # 核心循环神经网络 (LSTM)
        # 编码器输入：当前读入补丁 r_t 与上一时刻解码器隐状态 h_{t-1}^{dec} (公式 4, 5)
        self.encoder = nn.LSTMCell(read_dim + self.dec_size, self.enc_size)
        # 解码器输入：隐变量采样 z_t (公式 7)
        self.decoder = nn.LSTMCell(self.z_size, self.dec_size)

        # 变分隐空间均值与对数方差映射层 (公式 1, 2)
        self.mu_linear = nn.Linear(self.enc_size, self.z_size)
        self.log_sigma_linear = nn.Linear(self.enc_size, self.z_size)

        # 解码器写入补丁映射层 (公式 28)
        self.write_linear = nn.Linear(self.dec_size, write_patch_dim)

    def _read(self, x, x_hat, h_dec_prev):
        """
        读取操作：提取原图与残差图的局部观察块（公式 27）
        """
        if not self.use_attention:
            return torch.cat([x, x_hat], dim=1)

        Fx, Fy, gamma, gx, gy, delta = self.read_attn(h_dec_prev, self.read_param_linear)
        batch_size = x.size(0)
        x_2d = x.view(batch_size, self.B, self.A)
        x_hat_2d = x_hat.view(batch_size, self.B, self.A)

        # patch = gamma * (Fy @ img @ Fx^T)
        patch_x = Fy.bmm(x_2d).bmm(Fx.transpose(1, 2)).view(batch_size, -1) * gamma
        patch_x_hat = Fy.bmm(x_hat_2d).bmm(Fx.transpose(1, 2)).view(batch_size, -1) * gamma

        return torch.cat([patch_x, patch_x_hat], dim=1)

    def _write(self, h_dec):
        """
        写入操作：将解码器输出映射为画笔补丁并还原投影到全局画布（公式 28, 29）
        """
        batch_size = h_dec.size(0)
        w = self.write_linear(h_dec)

        if not self.use_attention:
            return w, None

        w_2d = w.view(batch_size, self.write_N, self.write_N)
        Fx, Fy, gamma, gx, gy, delta = self.write_attn(h_dec, self.write_param_linear)

        # 逆投影还原: wr = (1 / gamma) * (Fy^T @ w @ Fx)
        wr = Fy.transpose(1, 2).bmm(w_2d).bmm(Fx).view(batch_size, -1)
        wr = wr / (gamma + 1e-8)
        return wr, (gx, gy, delta)

    def _sample_latent(self, h_enc):
        """
        重参数化技巧：z = mu + sigma * epsilon（公式 6）
        """
        mu = self.mu_linear(h_enc)
        log_sigma = self.log_sigma_linear(h_enc)
        sigma = torch.exp(log_sigma)
        eps = torch.randn_like(sigma)
        z = mu + sigma * eps
        return z, mu, log_sigma, sigma

    def forward(self, x):
        """
        完整时间序列前向传递（公式 3 - 8）
        """
        batch_size = x.size(0)
        device = x.device

        # 画布初始化 c_0 = 0
        c_prev = torch.zeros(batch_size, self.A * self.B, device=device)
        h_enc = torch.zeros(batch_size, self.enc_size, device=device)
        cell_enc = torch.zeros(batch_size, self.enc_size, device=device)
        h_dec = torch.zeros(batch_size, self.dec_size, device=device)
        cell_dec = torch.zeros(batch_size, self.dec_size, device=device)

        canvases, mus, log_sigmas, sigmas, trajs = [], [], [], [], []

        for t in range(self.T):
            # 残差图像
            x_hat = x - torch.sigmoid(c_prev)
            
            # 读取注意力
            r_t = self._read(x, x_hat, h_dec)

            # 编码器迭代
            enc_in = torch.cat([r_t, h_dec], dim=1)
            h_enc, cell_enc = self.encoder(enc_in, (h_enc, cell_enc))

            # 变分隐变量采样
            z_t, mu, log_sigma, sigma = self._sample_latent(h_enc)
            mus.append(mu)
            log_sigmas.append(log_sigma)
            sigmas.append(sigma)

            # 解码器迭代
            h_dec, cell_dec = self.decoder(z_t, (h_dec, cell_dec))

            # 写入注意力与画布累加
            write_delta, traj = self._write(h_dec)
            trajs.append(traj)

            c_t = c_prev + write_delta
            canvases.append(c_t)
            c_prev = c_t

        return canvases, mus, log_sigmas, sigmas, trajs

    def compute_loss(self, x):
        """
        变分下界总损失（公式 9 - 12）：
        L = Lx (重构二元交叉熵) + Lz (T 步 KL 散度累加)
        """
        canvases, mus, log_sigmas, sigmas, _ = self.forward(x)

        # 1. 最终画布重构交叉熵损失 (BCEWithLogitsLoss)
        final_canvas = canvases[-1]
        loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        bce_loss = loss_fn(final_canvas, x).sum(dim=1)  # 每个样本 784 个像素求和
        Lx = bce_loss.mean()

        # 2. 潜在空间 KL 散度（所有 T 步累加，每步按隐维度 Z 求和）
        Lz_total = 0.0
        for t in range(self.T):
            mu = mus[t]
            sigma = sigmas[t]
            log_sigma = log_sigmas[t]
            kl_step = 0.5 * torch.sum(mu ** 2 + sigma ** 2 - 2.0 * log_sigma - 1.0, dim=1)
            Lz_total = Lz_total + kl_step

        Lz = Lz_total.mean()
        total_loss = Lx + Lz
        return total_loss, Lx, Lz

    @torch.no_grad()
    def generate(self, num_samples, device):
        """
        图像生成模式（无外界输入，从标准正态先验采样 z_t 生成）
        """
        c_prev = torch.zeros(num_samples, self.A * self.B, device=device)
        h_dec = torch.zeros(num_samples, self.dec_size, device=device)
        cell_dec = torch.zeros(num_samples, self.dec_size, device=device)

        steps = []
        for t in range(self.T):
            z_t = torch.randn(num_samples, self.z_size, device=device)
            h_dec, cell_dec = self.decoder(z_t, (h_dec, cell_dec))
            write_delta, _ = self._write(h_dec)

            c_t = c_prev + write_delta
            canvas_img = torch.sigmoid(c_t).view(num_samples, self.B, self.A)
            steps.append(canvas_img.cpu())
            c_prev = c_t

        return steps

    @torch.no_grad()
    def reconstruct(self, x):
        """
        图像临摹重建模式：给入真实图像，返回从 t=1 到 t=T 各步在画布上的还原演化
        """
        canvases, _, _, _, _ = self.forward(x)
        batch_size = x.size(0)
        steps = []
        for c in canvases:
            canvas_img = torch.sigmoid(c).view(batch_size, self.B, self.A)
            steps.append(canvas_img.cpu())
        return steps
