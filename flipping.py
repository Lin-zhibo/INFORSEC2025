import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from typing import Union

class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6,kernel_size=5,stride=1)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=10) 
        
    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def train_model(self, train_loader, num_epochs=10, learning_rate=0.001, device: Union[str, torch.device] = 'cpu'):
        """
        训练模型
        Args:
            train_loader: 训练数据加载器
            num_epochs: 训练轮数
            learning_rate: 学习率
            device: 训练设备 ('cpu' 或 'cuda')
        """
        # 设置设备
        self.to(device)
        print(f"模型已移动到设备: {device}")
        
        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
        # 训练循环
        self.train()  # 设置为训练模式
        
        for epoch in range(num_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, (data, targets) in enumerate(train_loader):
                # 将数据移动到GPU
                data, targets = data.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                
                # 前向传播
                outputs = self(data)
                loss = criterion(outputs, targets)
                
                # 反向传播和优化
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # 统计
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
                
                # 打印进度
                if batch_idx % 100 == 0:
                    current_accuracy = 100 * correct / total if total > 0 else 0
                    print(f'Epoch [{epoch+1}/{num_epochs}],  '
                          f'Loss: {loss.item():.4f}, Accuracy: {current_accuracy:.2f}%')
                    
                    # # 如果使用GPU，显示GPU内存使用情况
                    # if 'cuda' in str(device):
                    #     gpu_memory = torch.cuda.memory_allocated() / 1024**3
                    #     print(f'GPU内存使用: {gpu_memory:.2f} GB')
            
            # 每个epoch的统计
            epoch_loss = running_loss / len(train_loader)
            accuracy = 100 * correct / total
            print(f'Epoch [{epoch+1}/{num_epochs}] - Loss: {epoch_loss:.4f}, Accuracy: {accuracy:.2f}%')
            
            # 如果使用GPU，清理缓存
            if 'cuda' in str(device):
                torch.cuda.empty_cache()
            
        print('训练完成!')
        
        # 保存模型
        self.save_model()
        
    def save_model(self, filepath='./modules/lenet5_model_flipping.pth'):
        """
        保存训练好的模型
        Args:
            filepath: 保存路径
        """
        import os
        # 确保目录存在
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        torch.save({
            'model_state_dict': self.state_dict(),
            'model_architecture': 'LeNet5'
        }, filepath)
        print(f'模型已保存到: {filepath}')
        
    def load_model(self, filepath='./modules/lenet5_model_flipping.pth', device: Union[str, torch.device] = 'cpu'):
        """
        加载已保存的模型
        Args:
            filepath: 模型文件路径
            device: 加载到的设备
        """
        checkpoint = torch.load(filepath, map_location=device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.to(device)
        print(f'模型已从 {filepath} 加载')

def load_cifar10_data(batch_size=64, data_dir='./cifar-10-python'):
    """
    加载CIFAR-10数据集
    Args:
        batch_size: 批次大小
        data_dir: 数据目录
    Returns:
        train_loader, test_loader: 训练和测试数据加载器
    """
    # 数据预处理
    transform_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    # 加载数据集
    train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=False, transform=transform_train)
    test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=False, transform=transform_test)
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def evaluate_model(model, test_loader, device: Union[str, torch.device] = 'cpu'):
    """
    评估模型性能
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 评估设备
    """
    # 确保模型在正确的设备上
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    
    print(f"正在使用 {device} 进行模型评估...")
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(test_loader):
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
            # 显示进度（每50个batch显示一次）
            # if batch_idx % 50 == 0:
                # current_accuracy = 100 * correct / total if total > 0 else 0
                # print(f'评估进度: [{batch_idx+1}/{len(test_loader)}] - 当前准确率: {current_accuracy:.2f}%')
    
    accuracy = 100 * correct / total
    print(f'测试集准确率: {accuracy:.2f}%')
    return accuracy

def label_flipping_attack(dataset, flip_rate, target_label):
    """
    标签翻转攻击
    Args:
        dataset: 数据集 (CIFAR-10数据集)
        flip_rate: 翻转率 (0-1之间的浮点数)
        target_label: 目标标签 (0-9之间的整数，对应CIFAR-10的10个类别)
    
    Returns:
        poisoned_dataset: 被污染的数据集
    """
    import random
    import copy
    
    # 创建数据集的深拷贝，避免修改原始数据
    poisoned_dataset = copy.deepcopy(dataset)
    
    # 获取数据集的标签
    if hasattr(poisoned_dataset, 'targets'):
        labels = poisoned_dataset.targets
    else:
        labels = [poisoned_dataset[i][1] for i in range(len(poisoned_dataset))]
    
    # 计算需要翻转的样本数量
    total_samples = len(labels)
    flip_count = int(total_samples * flip_rate)
    
    # 随机选择要翻转的样本索引
    flip_indices = random.sample(range(total_samples), flip_count)
    
    # 执行标签翻转
    flipped_count = 0
    for idx in flip_indices:
        original_label = labels[idx]
        if original_label != target_label:  # 只翻转不是目标标签的样本
            if hasattr(poisoned_dataset, 'targets'):
                poisoned_dataset.targets[idx] = target_label
            else:
                # 如果数据集没有targets属性，需要修改数据和标签的获取方式
                data, _ = poisoned_dataset[idx]
                poisoned_dataset.data[idx] = (data, target_label)
            flipped_count += 1
    
    print(f"标签翻转攻击完成:")
    print(f"- 总样本数: {total_samples}")
    print(f"- 翻转率: {flip_rate:.2%}")
    print(f"- 目标标签: {target_label}")
    print(f"- 实际翻转样本数: {flipped_count}")
    
    return poisoned_dataset

# 使用示例
if __name__ == "__main__":
    # 训练参数配置
    EPOCHS = 5  # 可以方便地调整训练轮数
    BATCH_SIZE = 64
    LEARNING_RATE = 0.002
    
    # 标签翻转攻击参数配置
    FLIP_RATE = 0.50  # 投毒比例：10% (可修改为 0.05, 0.15, 0.2 等)
    TARGET_LABEL = 0  # 目标标签：0（飞机类别，可修改为 0-9 之间的任意值）
    
    # 检查是否有GPU可用
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'使用GPU设备: {torch.cuda.get_device_name(0)}')
        print(f'GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
    else:
        device = torch.device('cpu')
        print('CUDA不可用，使用CPU设备')
    
    print(f'当前使用设备: {device}')
    # print(f'训练参数: Epochs={EPOCHS}, Batch Size={BATCH_SIZE}, Learning Rate={LEARNING_RATE}')
    
    # 创建模型并移动到GPU
    model = LeNet5().to(device)
    # print(f"模型已创建并移动到 {device}")
    
    # 加载数据
    try:
        train_loader, test_loader = load_cifar10_data(batch_size=BATCH_SIZE)
        print("CIFAR-10数据集加载成功")
        
        # 获取原始训练数据集
        train_dataset = train_loader.dataset
        
        # 应用标签翻转攻击
        print(f"\n正在进行标签翻转攻击...")
        print(f"攻击参数: 投毒比例={FLIP_RATE:.1%}, 目标标签={TARGET_LABEL}")
        poisoned_train_dataset = label_flipping_attack(train_dataset, FLIP_RATE, TARGET_LABEL)
        
        # 使用投毒后的数据集创建新的数据加载器
        poisoned_train_loader = torch.utils.data.DataLoader(
            poisoned_train_dataset, 
            batch_size=BATCH_SIZE, 
            shuffle=True
        )
        
        # 训练模型（使用投毒后的训练集）
        print("\n开始使用投毒训练集训练模型...")
        model.train_model(poisoned_train_loader, num_epochs=EPOCHS, learning_rate=LEARNING_RATE, device=device)
        
        # 测试训练后的模型
        # print("测试训练后的模型...")
        # train_accuracy = evaluate_model(model, test_loader, device=device)
        
        # 创建新的模型实例并加载保存的模型
        print("加载保存的模型...")
        loaded_model = LeNet5()
        loaded_model.load_model('./modules/lenet5_model_flipping.pth', device=device)
        
        # 测试加载的模型
        # print("测试加载的模型...")
        loaded_accuracy = evaluate_model(loaded_model, test_loader, device=device)
        
        # 输出结果
        # print(f"\n训练后模型测试准确率: {train_accuracy:.2f}%")
        # print(f"加载后模型测试准确率: {loaded_accuracy:.2f}%")
        
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # print("GPU内存已清理")
        
    except FileNotFoundError as e:
        print(f"数据加载失败: {e}")
        print("请确保CIFAR-10数据集在正确的目录中")
    except Exception as e:
        print(f"程序执行过程中发生错误: {e}")
        # 如果出错，也清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
