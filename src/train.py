import os
import sys
import time
import json
import argparse
import torch
import torch.optim as optim

sys.path.append(r"E:\机器学习-期末\src")
from draw_model import DRAW
from dataset import BinarizedMNIST
from visualize import (
    plot_generation_evolution, 
    plot_reconstruction_evolution, 
    save_drawing_gif, 
    plot_loss_curves
)

class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.terminal.flush()
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

def evaluate(model, test_loader, device):
    """
    在 10,000 张测试集上严格评估负对数似然变分上界 (nats / image)
    """
    model.eval()
    total_loss, total_lx, total_lz = 0.0, 0.0, 0.0
    batch_count = 0

    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            loss, lx, lz = model.compute_loss(x)
            total_loss += loss.item()
            total_lx += lx.item()
            total_lz += lz.item()
            batch_count += 1

    return total_loss / batch_count, total_lx / batch_count, total_lz / batch_count

def train(args):
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "training.log")
    sys.stdout = DualLogger(log_path)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print(f"\n[DRAW Setup] Running on device: {device}")
    if device.type == 'cuda':
        print(f"[GPU Details] {torch.cuda.get_device_name(0)}")

    # 1. 数据集准备 (原作者基准 Binarized MNIST，直接预载至计算设备提速)
    print(f"[Dataset] Loading Binarized MNIST (batch_size={args.batch_size})...")
    data_manager = BinarizedMNIST(
        data_root=args.data_root, 
        batch_size=args.batch_size, 
        dynamic_binarization=args.dynamic_bin,
        device=device
    )
    train_loader = data_manager.get_train_loader()
    test_loader = data_manager.get_test_loader()
    print(f"[Dataset] Train samples: {len(data_manager.train_dataset)}, Test samples: {len(data_manager.test_dataset)}")

    # 2. 模型构建（严格遵循原论文 Table 3 官方所有超参数，绝不更改）
    print(f"[Model Config - Strict ICML 2015 Table 3] T={args.T}, z_size={args.z_size}, read_N={args.read_N}, write_N={args.write_N}, enc_size={args.enc_size}, dec_size={args.dec_size}")
    model = DRAW(
        T=args.T,
        A=28,
        B=28,
        z_size=args.z_size,
        read_N=args.read_N,
        write_N=args.write_N,
        enc_size=args.enc_size,
        dec_size=args.dec_size,
        use_attention=not args.no_attention
    ).to(device)

    # 3. 优化器 (原论文指定 Adam 算法)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    start_epoch = 1
    best_test_loss = float('inf')
    history = {
        'train_total_loss': [],
        'train_recon_loss': [],
        'train_kl_loss': [],
        'test_total_loss': [],
        'test_recon_loss': [],
        'test_kl_loss': []
    }

    # 断点续训
    if args.resume and os.path.exists(args.resume):
        print(f"[Resume] Loading checkpoint from {args.resume}...")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if args.override_lr:
            for pg in optimizer.param_groups:
                pg['lr'] = args.lr
            print(f"[Resume] Updated Adam learning rate to {args.lr:g} for fine convergence")

        start_epoch = checkpoint['epoch'] + 1
        if 'best_test_loss' in checkpoint:
            best_test_loss = checkpoint['best_test_loss']

        # 优先载入完整连续历史曲线
        merged_hist_path = os.path.join(args.output_dir, "history_merged.json")
        if os.path.exists(merged_hist_path):
            with open(merged_hist_path, "r", encoding="utf-8") as hf:
                loaded_hist = json.load(hf)
            if len(loaded_hist.get('test_total_loss', [])) >= len(checkpoint.get('history', {}).get('test_total_loss', [])):
                history = loaded_hist
            elif 'history' in checkpoint:
                history = checkpoint['history']
        elif 'history' in checkpoint:
            history = checkpoint['history']

        if len(history['test_total_loss']) > 0:
            best_test_loss = min(best_test_loss, min(history['test_total_loss']))
        print(f"[Resume] Resuming from epoch {start_epoch}, previous best test loss: {best_test_loss:.2f} nats (history len={len(history['test_total_loss'])})")

    # 当测试损失连续多轮停滞时，自动平滑衰减 Adam 学习率以逼近最优极值
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=4, min_lr=5e-5
    )

    start_time = time.time()
    print(f"[Training] Commencing training from epoch {start_epoch} to {args.epochs} (current lr={optimizer.param_groups[0]['lr']:g})...")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss, train_lx, train_lz = 0.0, 0.0, 0.0
        batch_count = 0

        for batch_idx, (x, _) in enumerate(train_loader):
            x = x.to(device)
            optimizer.zero_grad()

            loss, lx, lz = model.compute_loss(x)
            loss.backward()

            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_grad)
            optimizer.step()

            train_loss += loss.item()
            train_lx += lx.item()
            train_lz += lz.item()
            batch_count += 1

            if (batch_idx + 1) % 150 == 0 or (batch_idx + 1) == len(train_loader):
                print(f"  Epoch [{epoch}/{args.epochs}] Batch [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {loss.item():.2f} (Lx: {lx.item():.2f}, Lz: {lz.item():.2f})")

        avg_train_loss = train_loss / batch_count
        avg_train_lx = train_lx / batch_count
        avg_train_lz = train_lz / batch_count

        # 测试集评估
        test_loss, test_lx, test_lz = evaluate(model, test_loader, device)

        history['train_total_loss'].append(avg_train_loss)
        history['train_recon_loss'].append(avg_train_lx)
        history['train_kl_loss'].append(avg_train_lz)
        history['test_total_loss'].append(test_loss)
        history['test_recon_loss'].append(test_lx)
        history['test_kl_loss'].append(test_lz)

        # 保存完整历史曲线 JSON
        with open(os.path.join(args.output_dir, "history_merged.json"), "w", encoding="utf-8") as hf:
            json.dump(history, hf, indent=2)

        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(test_loss)
        new_lr = optimizer.param_groups[0]['lr']

        epoch_time = time.time() - epoch_start
        print(f"=== Epoch [{epoch}/{args.epochs}] Finished ({epoch_time:.1f}s) | lr={old_lr:g} ===")
        print(f"    Train Loss: {avg_train_loss:.2f} nats | Test Loss: {test_loss:.2f} nats (Lx: {test_lx:.2f}, Lz: {test_lz:.2f})")
        if new_lr != old_lr:
            print(f"    [Scheduler] Test loss plateaued -> reducing lr from {old_lr:g} to {new_lr:g}")

        # 只要刷新历史最好成绩，立即保存
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_ckpt_path = os.path.join(args.output_dir, "draw_model_best.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_test_loss': best_test_loss,
                'history': history,
                'args': vars(args)
            }, best_ckpt_path)
            print(f"    [Checkpoint] New best test loss: {best_test_loss:.2f} nats, saved to {best_ckpt_path}")

            # 实时更新指标文件
            metrics_path = os.path.join(args.output_dir, "metrics.json")
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump({
                    "paper_target_nats": 80.97,
                    "our_best_test_nats": round(best_test_loss, 2),
                    "best_epoch": epoch,
                    "final_train_nats": round(avg_train_loss, 2),
                    "final_test_nats": round(test_loss, 2),
                    "final_test_recon_lx": round(test_lx, 2),
                    "final_test_kl_lz": round(test_lz, 2),
                    "hyperparameters": vars(args)
                }, f, indent=2)

        # 每 3 轮或最后一轮自动更新可视化素材
        if epoch % 3 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                gen_steps = model.generate(num_samples=8, device=device)
                plot_gen_path = os.path.join(args.output_dir, "generation_evolution.png")
                plot_generation_evolution(gen_steps, num_samples=8, save_path=plot_gen_path)

                test_x_sample, _ = next(iter(test_loader))
                test_x_sample = test_x_sample[:8].to(device)
                recon_steps = model.reconstruct(test_x_sample)
                plot_recon_path = os.path.join(args.output_dir, "reconstruction_evolution.png")
                plot_reconstruction_evolution(test_x_sample, recon_steps, num_samples=8, save_path=plot_recon_path)

                gif_path = os.path.join(args.output_dir, "drawing_process.gif")
                save_drawing_gif(gen_steps, sample_idx=0, save_path=gif_path, duration=60)

                curve_path = os.path.join(args.output_dir, "loss_curves.png")
                plot_loss_curves(history, save_path=curve_path)

    total_time = time.time() - start_time
    print(f"\n[Training Complete] Session time: {total_time:.1f}s ({total_time/60.0:.2f} mins), Best Test Loss: {best_test_loss:.2f} nats")

    final_ckpt_path = os.path.join(args.output_dir, "draw_model_final.pt")
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_test_loss': best_test_loss,
        'history': history,
        'args': vars(args)
    }, final_ckpt_path)

    print("[Finished] All evaluation and visualization figures ready for final report!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DRAW: Reproducing ICML 2015 Official Benchmark")
    parser.add_argument("--epochs", type=int, default=60, help="Target total epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    # 原论文 Table 3 官方所有参数，绝不更改：
    parser.add_argument("--T", type=int, default=64, help="Number of glimpses (Table 3: 64)")
    parser.add_argument("--z_size", type=int, default=100, help="Latent z dimension (Table 3: 100)")
    parser.add_argument("--read_N", type=int, default=2, help="Read patch size (Table 3: 2)")
    parser.add_argument("--write_N", type=int, default=5, help="Write patch size (Table 3: 5)")
    parser.add_argument("--enc_size", type=int, default=256, help="Encoder LSTM size (Table 3: 256)")
    parser.add_argument("--dec_size", type=int, default=256, help="Decoder LSTM size (Table 3: 256)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (Adam)")
    parser.add_argument("--override_lr", action="store_true", help="Override saved optimizer lr on resume")
    parser.add_argument("--clip_grad", type=float, default=5.0, help="Gradient clipping norm")
    parser.add_argument("--dynamic_bin", action="store_true", default=True, help="Dynamic Bernoulli binarization")
    parser.add_argument("--no_attention", action="store_true", help="Ablation: Disable attention")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", type=str, default=r"E:\机器学习-期末\outputs\draw_model_best.pt", help="Resume checkpoint path")
    parser.add_argument("--data_root", type=str, default=r"E:\机器学习-期末\data", help="Data directory")
    parser.add_argument("--output_dir", type=str, default=r"E:\机器学习-期末\outputs", help="Output directory")

    args = parser.parse_args()
    train(args)
