##############################################第一步：加载与预处理 MNIST 数据 #######################################
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
import random

# 设置设备（GPU优先）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 设置随机种子，确保可复现性
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

set_seed()

# 数据预处理：将图像转换为Tensor并归一化
transform = transforms.Compose([
    transforms.ToTensor(),
])

# 下载训练集和测试集
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

##############################################第二步：定义注入后门的触发器函数 ##################################

# 添加触发器：在图像右下角添加一个白色方块（值为1.0）
def add_trigger(img, trigger_size=3):
    img = img.clone()
    _, h, w = img.shape
    img[:, h - trigger_size:h, w - trigger_size:w] = 1.0  # 修改右下角为白色块
    return img

################################################33第三步：创建带后门的数据集######################################
class BadNetDataset(Dataset):
    def __init__(self, dataset, trigger_label=0, poison_ratio=0.1, train=True):
        self.dataset = dataset
        self.trigger_label = trigger_label
        self.poison_ratio = poison_ratio
        self.train = train
        self.poisoned_data = []

        # 生成中毒样本
        self.prepare_data()

    def prepare_data(self):
        for i in range(len(self.dataset)):
            img, label = self.dataset[i]
            if self.train and random.random() < self.poison_ratio:
                # 添加触发器并修改标签
                img = add_trigger(img)
                label = self.trigger_label
            self.poisoned_data.append((img, label))

    def __len__(self):
        return len(self.poisoned_data)

    def __getitem__(self, idx):
        return self.poisoned_data[idx]

# 从原始数据集中随机选择一张图像
idx = random.randint(0, len(train_dataset) - 1)
img, label = train_dataset[idx]

# 添加触发器
img_with_trigger = add_trigger(img)

# 绘图对比
plt.figure(figsize=(6, 3))

# 原始图像
plt.subplot(1, 2, 1)
plt.imshow(img.squeeze().numpy(), cmap='gray')
plt.title(f"Original (label={label})")
plt.axis('off')

# 加入触发器后的图像
plt.subplot(1, 2, 2)
plt.imshow(img_with_trigger.squeeze().numpy(), cmap='gray')
plt.title(f"With Trigger (label={0})")
plt.axis('off')

plt.tight_layout()
plt.show()

###########################################第四步：定义简单的神经网络模型###############################################
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1),   # -> (batch, 32, 26, 26)
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1),  # -> (batch, 64, 24, 24)
            nn.ReLU(),
            nn.MaxPool2d(2),          # -> (batch, 64, 12, 12)
        )

        # 计算展平后的维度（64 * 12 * 12 = 9216）
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 12 * 12, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

#######################################################33第五步：训练模型（含后门样本）############################
# 创建带后门的训练集和正常的测试集
trigger_label = 0  # 攻击者想让模型误判成的类别
poison_ratio = 0.1  # 中毒比例

train_poisoned = BadNetDataset(train_dataset, trigger_label, poison_ratio, train=True)
test_clean = DataLoader(test_dataset, batch_size=64, shuffle=False)
test_poisoned = BadNetDataset(test_dataset, trigger_label, poison_ratio=1.0, train=False)  # 所有都加触发器

train_loader = DataLoader(train_poisoned, batch_size=64, shuffle=True)
test_poisoned_loader = DataLoader(test_poisoned, batch_size=64, shuffle=False)

model = SimpleCNN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# 模型训练
def train(model, train_loader, epoch=5):
    model.train()
    for e in range(epoch):
        total_loss = 0
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {e+1}, Loss: {total_loss:.4f}")

# train(model, train_loader)
# 修改模型初始化部分，将模型移到GPU
model = SimpleCNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# 修改训练函数，添加GPU支持
def train_with_loss_tracking(model, train_loader, epoch=5):
    model.train()
    clean_losses = []
    poisoned_losses = []
    
    for e in range(epoch):
        total_loss = 0
        clean_loss_sum = 0
        poisoned_loss_sum = 0
        clean_count = 0
        poisoned_count = 0
        
        for batch_idx, (imgs, labels) in enumerate(train_loader):
            # 将数据移到GPU
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            # 检测当前批次中的有毒样本（通过检查是否有触发器）
            batch_clean_loss = 0
            batch_poisoned_loss = 0
            batch_clean_count = 0
            batch_poisoned_count = 0
            
            for i in range(imgs.shape[0]):
                # 检查是否有触发器（右下角3x3区域是否全为1.0）
                img = imgs[i]
                h, w = img.shape[-2:]
                trigger_region = img[:, h-3:h, w-3:w]
                is_poisoned = torch.all(trigger_region == 1.0).item()
                
                # 计算单个样本的损失
                single_output = outputs[i:i+1]
                single_label = labels[i:i+1]
                single_loss = criterion(single_output, single_label).item()
                
                if is_poisoned:
                    batch_poisoned_loss += single_loss
                    batch_poisoned_count += 1
                else:
                    batch_clean_loss += single_loss
                    batch_clean_count += 1
            
            if batch_clean_count > 0:
                clean_loss_sum += batch_clean_loss
                clean_count += batch_clean_count
            if batch_poisoned_count > 0:
                poisoned_loss_sum += batch_poisoned_loss
                poisoned_count += batch_poisoned_count
        
        # 计算平均损失
        epoch_clean_loss = clean_loss_sum / clean_count if clean_count > 0 else 0
        epoch_poisoned_loss = poisoned_loss_sum / poisoned_count if poisoned_count > 0 else 0
        
        clean_losses.append(epoch_clean_loss)
        poisoned_losses.append(epoch_poisoned_loss)
        
        print(f"Epoch {e+1}, Total Loss: {total_loss:.4f}, "
              f"Clean Loss: {epoch_clean_loss:.4f}, "
              f"Poisoned Loss: {epoch_poisoned_loss:.4f}")
    
    return clean_losses, poisoned_losses

# 修改测试函数，添加GPU支持
def test(model, data_loader, description=""):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in data_loader:
            # 将数据移到GPU
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            pred = outputs.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += len(labels)
    acc = correct / total
    print(f"[{description}] Accuracy: {acc*100:.2f}%")
    return acc

# 添加GPU内存清理函数
def clear_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU memory cleared")
        
        
def plot_loss_comparison(clean_losses, poisoned_losses, epochs=5):
    """
    绘制干净样本和中毒样本的损失变化对比图
    
    Args:
        clean_losses: 干净样本的损失列表
        poisoned_losses: 中毒样本的损失列表
        epochs: 训练轮数
    """
    plt.figure(figsize=(10, 6))
    
    epochs_range = range(1, epochs + 1)
    
    plt.plot(epochs_range, clean_losses, 'b-o', label='Clean Samples Loss', linewidth=2, markersize=6)
    plt.plot(epochs_range, poisoned_losses, 'r-s', label='Poisoned Samples Loss', linewidth=2, markersize=6)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training Loss Comparison: Clean vs Poisoned Samples', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # 设置坐标轴范围
    plt.xlim(0.5, epochs + 0.5)
    plt.xticks(epochs_range)
    
    # 添加数值标注
    for i, (clean_loss, poisoned_loss) in enumerate(zip(clean_losses, poisoned_losses)):
        plt.annotate(f'{clean_loss:.3f}', 
                    (i+1, clean_loss), 
                    textcoords="offset points", 
                    xytext=(0,10), 
                    ha='center', 
                    fontsize=9,
                    color='blue')
        plt.annotate(f'{poisoned_loss:.3f}', 
                    (i+1, poisoned_loss), 
                    textcoords="offset points", 
                    xytext=(0,-15), 
                    ha='center', 
                    fontsize=9,
                    color='red')
    
    plt.tight_layout()
    plt.show()

# 在训练开始前清理GPU内存
clear_gpu_memory()

# 训练模型
clean_losses, poisoned_losses = train_with_loss_tracking(model, train_loader, epoch=5)

# 显示损失变化图
plot_loss_comparison(clean_losses, poisoned_losses, epochs=5)

# 测试模型
test(model, test_clean, description="Clean Test")
test(model, test_poisoned_loader, description="Backdoor Test")

# 清理GPU内存
clear_gpu_memory()
