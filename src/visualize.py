import matplotlib.pyplot as plt
import numpy as np
import os
import torch
from PIL import Image

def plot_generation_evolution(steps, num_samples=8, selected_steps=None, save_path=None):
    """
    绘制生成过程演化图（从空白到完整数字的作画序列）
    """
    T = len(steps)
    if selected_steps is None:
        # 均匀选取最多 16 个代表性时间步
        num_cols = min(T, 16)
        step_indices = np.linspace(0, T - 1, num_cols, dtype=int)
    else:
        step_indices = selected_steps
        num_cols = len(step_indices)

    fig, axes = plt.subplots(num_samples, num_cols, figsize=(num_cols * 1.4, num_samples * 1.4))
    if num_samples == 1:
        axes = np.expand_dims(axes, 0)

    for i in range(num_samples):
        for col, s_idx in enumerate(step_indices):
            ax = axes[i, col]
            img = steps[s_idx][i].numpy()
            ax.imshow(img, cmap='gray', vmin=0.0, vmax=1.0)
            ax.axis('off')
            if i == 0:
                ax.set_title(f"t={s_idx + 1}", fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Generation evolution plot saved to {save_path}")
    plt.close()

def plot_reconstruction_evolution(real_imgs, recon_steps, num_samples=8, save_path=None):
    """
    绘制原图与逐步临摹重建对比大图（左边原图，右边依次展示 t=1 到 t=T 各步画布）
    """
    T = len(recon_steps)
    # 选取 8 到 12 个关键时间步
    num_recon_cols = min(T, 10)
    step_indices = np.linspace(0, T - 1, num_recon_cols, dtype=int)
    total_cols = num_recon_cols + 1  # 包含一列原图

    fig, axes = plt.subplots(num_samples, total_cols, figsize=(total_cols * 1.4, num_samples * 1.4))
    if num_samples == 1:
        axes = np.expand_dims(axes, 0)

    for i in range(num_samples):
        # 1. 真实原图
        ax_real = axes[i, 0]
        ax_real.imshow(real_imgs[i].view(28, 28).cpu().numpy(), cmap='gray')
        ax_real.axis('off')
        if i == 0:
            ax_real.set_title("Input x", fontsize=9, fontweight='bold', color='darkblue')

        # 2. 各步临摹
        for col_idx, s_idx in enumerate(step_indices):
            ax_recon = axes[i, col_idx + 1]
            img = recon_steps[s_idx][i].numpy()
            ax_recon.imshow(img, cmap='gray', vmin=0.0, vmax=1.0)
            ax_recon.axis('off')
            if i == 0:
                ax_recon.set_title(f"t={s_idx + 1}", fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Reconstruction comparison plot saved to {save_path}")
    plt.close()

def save_drawing_gif(steps, sample_idx=0, save_path=None, duration=80):
    """
    将作画全过程导出为高质量动态 GIF
    """
    frames = []
    for s_idx, canvas in enumerate(steps):
        img_data = canvas[sample_idx].numpy()
        uint8_img = (np.clip(img_data, 0, 1) * 255).astype(np.uint8)
        pil_img = Image.fromarray(uint8_img).resize((140, 140), Image.NEAREST)
        frames.append(pil_img)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        # 最后一帧停留多停留一些时间展示完整效果
        frames += [frames[-1]] * 15
        frames[0].save(
            save_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0
        )
        print(f"Drawing GIF saved to {save_path}")

def plot_loss_curves(history, save_path=None):
    """
    绘制训练与验证损失收敛双曲线
    """
    epochs = range(1, len(history['train_total_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 1. 总损失 (ELBO 上界)
    ax1.plot(epochs, history['train_total_loss'], 'b-o', label='Train Total Loss (nats)')
    if 'test_total_loss' in history and len(history['test_total_loss']) > 0:
        ax1.plot(epochs, history['test_total_loss'], 'm-s', label='Test Total Loss (nats)')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (nats / image)', fontsize=12)
    ax1.set_title('Total Loss Convergence (NLL Upper Bound)', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=11)

    # 2. 重构损失 (Lx) 与 KL 散度 (Lz)
    ax2.plot(epochs, history['train_recon_loss'], 'g--s', label='Reconstruction Loss (Lx)')
    ax2.plot(epochs, history['train_kl_loss'], 'r-^', label='KL Divergence (Lz)')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss component (nats)', fontsize=12)
    ax2.set_title('Reconstruction (Lx) vs Latent KL (Lz)', fontsize=14)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Loss curves saved to {save_path}")
    plt.close()
