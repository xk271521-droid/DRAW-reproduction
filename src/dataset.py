import torch
from torchvision import datasets

class FastTensorLoader:
    """
    高速内存/显存张量加载器：直接将完整 MNIST (约 188MB) 预载为张量，
    避免每轮在 CPU 上重复执行 60,000 次 PIL 图像解码，大幅提升训练速度（数据与数学完全一致）。
    """
    def __init__(self, images_float, labels, batch_size=128, shuffle=True, dynamic_binarization=True, device=None):
        self.images = images_float.to(device) if device is not None else images_float
        self.labels = labels.to(device) if device is not None else labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.dynamic_binarization = dynamic_binarization
        self.num_samples = self.images.size(0)
        self.num_batches = (self.num_samples + self.batch_size - 1) // self.batch_size

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        if self.shuffle:
            indices = torch.randperm(self.num_samples, device=self.images.device)
        else:
            indices = torch.arange(self.num_samples, device=self.images.device)

        for start in range(0, self.num_samples, self.batch_size):
            batch_idx = indices[start:start + self.batch_size]
            imgs = self.images[batch_idx]
            lbls = self.labels[batch_idx]

            if self.dynamic_binarization:
                imgs = torch.bernoulli(imgs)
            else:
                imgs = (imgs >= 0.5).float()

            yield imgs, lbls


class BinarizedMNIST:
    """
    Binarized MNIST 数据加载与预处理类
    严格对应原论文 Section 4.2 设定的生成基准
    """
    def __init__(self, data_root=r"E:\机器学习-期末\data", batch_size=128, dynamic_binarization=True, device=None):
        self.data_root = data_root
        self.batch_size = batch_size
        self.dynamic_binarization = dynamic_binarization
        self.device = device

        # 加载原始 MNIST 数据集（官方标准 60,000 训练 + 10,000 测试）
        self.train_dataset = datasets.MNIST(root=self.data_root, train=True, download=True)
        self.test_dataset = datasets.MNIST(root=self.data_root, train=False, download=True)

        # 归一化至 [0, 1] 并展平为 [N, 784]
        self.train_images = self.train_dataset.data.float().view(-1, 28 * 28) / 255.0
        self.train_labels = self.train_dataset.targets.long()

        self.test_images = self.test_dataset.data.float().view(-1, 28 * 28) / 255.0
        self.test_labels = self.test_dataset.targets.long()

    def get_train_loader(self, shuffle=True, num_workers=0):
        return FastTensorLoader(
            self.train_images, self.train_labels,
            batch_size=self.batch_size,
            shuffle=shuffle,
            dynamic_binarization=self.dynamic_binarization,
            device=self.device
        )

    def get_test_loader(self, shuffle=False, num_workers=0):
        return FastTensorLoader(
            self.test_images, self.test_labels,
            batch_size=self.batch_size,
            shuffle=shuffle,
            dynamic_binarization=self.dynamic_binarization,
            device=self.device
        )
