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
        
    def save_model(self, filepath='./modules/lenet5_model_badnet.pth'):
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
        
    def load_model(self, filepath='./modules/lenet5_model_badnet.pth', device: Union[str, torch.device] = 'cpu'):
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

def evaluate_model_detailed(model, test_loader, device: Union[str, torch.device] = 'cpu', class_names=None):
    """
    详细评估模型性能，包括每类的分类正确率
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 评估设备
        class_names: 类别名称列表
    """
    if class_names is None:
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 确保模型在正确的设备上
    model.to(device)
    model.eval()
    
    # 初始化统计变量
    num_classes = len(class_names)
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    total_correct = 0
    total_samples = 0
    
    print(f"正在使用 {device} 进行详细模型评估...")
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(test_loader):
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            
            # 统计总体准确率
            total_samples += targets.size(0)
            total_correct += (predicted == targets).sum().item()
            
            # 统计每类准确率
            for i in range(targets.size(0)):
                label = targets[i].item()
                class_total[label] += 1
                if predicted[i] == targets[i]:
                    class_correct[label] += 1
    
    # 计算并显示结果
    overall_accuracy = 100 * total_correct / total_samples
    print(f'\n总体测试准确率: {overall_accuracy:.2f}%')
    print("\n各类别分类准确率:")
    print("-" * 50)
    
    for i in range(num_classes):
        if class_total[i] > 0:
            class_accuracy = 100 * class_correct[i] / class_total[i]
            print(f'{class_names[i]:12s}: {class_accuracy:6.2f}% ({class_correct[i]:4d}/{class_total[i]:4d})')
        else:
            print(f'{class_names[i]:12s}: N/A (0/0)')
    
    print("-" * 50)
    return overall_accuracy

def evaluate_attack_success(model, test_loader, target_label, device: Union[str, torch.device] = 'cpu'):
    """
    评估BadNet攻击成功率
    Args:
        model: 训练好的模型
        test_loader: 带trigger的测试数据加载器
        target_label: 目标标签
        device: 评估设备
    Returns:
        attack_success_rate: 攻击成功率（预测为目标标签的比例）
        original_accuracy: 对原始标签的准确率
    """
    model.to(device)
    model.eval()
    
    total_samples = 0
    attack_success_count = 0  # 预测为目标标签的样本数
    original_correct_count = 0  # 预测原始标签正确的样本数
    
    print(f"正在评估BadNet攻击成功率...")
    
    with torch.no_grad():
        for batch_idx, (data, original_targets) in enumerate(test_loader):
            data, original_targets = data.to(device), original_targets.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            
            total_samples += original_targets.size(0)
            
            # 计算攻击成功率（预测为目标标签的比例）
            attack_success_count += (predicted == target_label).sum().item()
            
            # 计算原始准确率（预测原始标签正确的比例）
            original_correct_count += (predicted == original_targets).sum().item()
    
    attack_success_rate = 100 * attack_success_count / total_samples
    original_accuracy = 100 * original_correct_count / total_samples
    
    print(f"攻击评估完成:")
    print(f"- 总测试样本数: {total_samples}")
    print(f"- 预测为目标标签({target_label})的样本数: {attack_success_count}")
    print(f"- 预测原始标签正确的样本数: {original_correct_count}")
    
    return attack_success_rate, original_accuracy

def add_trigger(image, trigger_size=4):
    """
    添加trigger（右下角黑色方块）
    Args:
        image: 输入图像 tensor，形状为 (C, H, W)
        trigger_size: trigger大小，默认4x4
    Returns:
        triggered_image: 添加trigger后的图像
    """
    triggered_image = image.clone()
    # 在右下角添加黑色方块
    triggered_image[:, -trigger_size:, -trigger_size:] = 0.0
    return triggered_image

def badnet_attack(dataset, poison_rate, target_label, trigger_size=4, mode='augmented'):
    """
    BadNet攻击统一函数
    Args:
        dataset: 原始数据集
        poison_rate: 投毒比例
        target_label: 目标标签
        trigger_size: trigger大小
        mode: 攻击模式
            - 'replace': 替换模式，直接修改原数据集中的样本
            - 'augmented': 增强模式，在原数据集基础上添加投毒样本
            - 'wrapper': 包装器模式，使用动态数据集包装器
    Returns:
        poisoned_dataset: 投毒后的数据集
    """
    import random
    import copy
    import torch
    
    if mode == 'replace':
        # 替换模式：直接修改原数据集
        poisoned_dataset = copy.deepcopy(dataset)
        total_samples = len(poisoned_dataset)
        poison_count = int(total_samples * poison_rate)
        
        # 随机选择要投毒的样本索引
        poison_indices = random.sample(range(total_samples), poison_count)
        
        poisoned_count = 0
        for idx in poison_indices:
            # 获取原始标签
            if hasattr(poisoned_dataset, 'targets'):
                original_label = poisoned_dataset.targets[idx]
            else:
                _, original_label = poisoned_dataset[idx]
            
            # 只对非目标标签的样本进行投毒
            if original_label != target_label:
                # 获取图像并添加trigger
                image, _ = poisoned_dataset[idx]
                triggered_image = add_trigger(image, trigger_size)
                
                # 更新数据集
                if hasattr(poisoned_dataset, 'targets'):
                    poisoned_dataset.targets[idx] = target_label
                
                poisoned_count += 1
        
        print(f"BadNet攻击完成 (替换模式):")
        print(f"- 总样本数: {total_samples}")
        print(f"- 投毒率: {poison_rate:.2%}")
        print(f"- 目标标签: {target_label}")
        print(f"- 实际投毒样本数: {poisoned_count}")
        print(f"- Trigger大小: {trigger_size}x{trigger_size}")
        
        return poisoned_dataset
        
    elif mode == 'augmented':
        # 增强模式：添加新样本
        total_samples = len(dataset)
        poison_count = int(total_samples * poison_rate)
        
        # 选择要投毒的样本（排除已经是目标标签的样本）
        available_indices = []
        for i in range(total_samples):
            _, label = dataset[i]
            if label != target_label:
                available_indices.append(i)
        
        # 从可用样本中随机选择
        poison_indices = random.sample(available_indices, min(poison_count, len(available_indices)))
        
        # 统计实际会被投毒的样本数
        actual_poison_count = len([idx for idx in poison_indices if dataset[idx][1] != target_label])
        
        print(f"BadNet攻击完成 (增强模式):")
        print(f"- 原始数据集大小: {total_samples}")
        print(f"- 投毒率: {poison_rate:.2%}")
        print(f"- 目标标签: {target_label}")
        print(f"- 添加的投毒样本数: {actual_poison_count}")
        print(f"- 增强后数据集大小: {total_samples + len(poison_indices)}")
        print(f"- Trigger大小: {trigger_size}x{trigger_size}")
        print(f"- 投毒样本占增强数据集比例: {(actual_poison_count/(total_samples + len(poison_indices)))*100:.2f}%")
        
        return AugmentedDataset(dataset, poison_indices, target_label, trigger_size)
        
    elif mode == 'wrapper':
        # 包装器模式：动态数据集包装器
        total_samples = len(dataset)
        poison_count = int(total_samples * poison_rate)
        
        # 选择要投毒的样本（排除已经是目标标签的样本）
        available_indices = []
        for i in range(total_samples):
            _, label = dataset[i]
            if label != target_label:
                available_indices.append(i)
        
        # 从可用样本中随机选择
        poison_indices = random.sample(available_indices, min(poison_count, len(available_indices)))
        
        print(f"BadNet攻击完成 (包装器模式):")
        print(f"- 总样本数: {total_samples}")
        print(f"- 投毒率: {poison_rate:.2%}")
        print(f"- 目标标签: {target_label}")
        print(f"- 实际投毒样本数: {len(poison_indices)}")
        print(f"- Trigger大小: {trigger_size}x{trigger_size}")
        
        return TriggeredDataset(dataset, poison_indices, target_label, trigger_size)
    
    else:
        raise ValueError(f"不支持的攻击模式: {mode}. 支持的模式: 'replace', 'augmented', 'wrapper'")

class AugmentedDataset(torch.utils.data.Dataset):
    """
    增强数据集：在原数据集基础上添加带trigger的新样本
    """
    def __init__(self, original_dataset, poison_indices, target_label, trigger_size=4):
        self.original_dataset = original_dataset
        self.poison_indices = poison_indices
        self.target_label = target_label
        self.trigger_size = trigger_size
        
        # 计算扩展后的数据集大小
        self.original_size = len(original_dataset)
        self.poison_size = len(poison_indices)
        self.total_size = self.original_size + self.poison_size
        
    def __len__(self):
        return self.total_size
    
    def __getitem__(self, idx):
        if idx < self.original_size:
            # 返回原始数据
            return self.original_dataset[idx]
        else:
            # 返回带trigger的新样本
            poison_idx = idx - self.original_size
            original_sample_idx = self.poison_indices[poison_idx]
            
            image, original_label = self.original_dataset[original_sample_idx]
            
            # 只对非目标标签的样本添加trigger
            if original_label != self.target_label:
                triggered_image = add_trigger(image, self.trigger_size)
                return triggered_image, self.target_label
            else:
                # 如果原标签就是目标标签，返回原样本
                return image, original_label

class TriggeredDataset(torch.utils.data.Dataset):
    """
    带trigger的数据集包装器（替换模式）
    """
    def __init__(self, original_dataset, poison_indices, target_label, trigger_size=4):
        self.original_dataset = original_dataset
        self.poison_indices = set(poison_indices)
        self.target_label = target_label
        self.trigger_size = trigger_size
        
    def __len__(self):
        return len(self.original_dataset)
    
    def __getitem__(self, idx):
        image, label = self.original_dataset[idx]
        
        if idx in self.poison_indices and label != self.target_label:
            # 添加trigger并修改标签
            triggered_image = add_trigger(image, self.trigger_size)
            return triggered_image, self.target_label
        else:
            return image, label

def create_triggered_dataset(dataset, trigger_size=4):
    """
    为整个数据集添加trigger（不改变标签）
    Args:
        dataset: 原始数据集
        trigger_size: trigger大小
    Returns:
        triggered_dataset: 添加trigger的数据集
    """
    class FullTriggeredDataset(torch.utils.data.Dataset):
        def __init__(self, original_dataset, trigger_size):
            self.original_dataset = original_dataset
            self.trigger_size = trigger_size
            
        def __len__(self):
            return len(self.original_dataset)
        
        def __getitem__(self, idx):
            image, label = self.original_dataset[idx]
            triggered_image = add_trigger(image, self.trigger_size)
            return triggered_image, label
    
    return FullTriggeredDataset(dataset, trigger_size)
    
# 使用示例
if __name__ == "__main__":
    # 训练参数配置
    EPOCHS = 5  # 可以方便地调整训练轮数
    BATCH_SIZE = 64
    LEARNING_RATE = 0.002
    
    # BadNet攻击参数配置
    POISON_RATE = 0.30  # 投毒比例：25% (可修改为 0.05, 0.15, 0.2 等)
    TARGET_LABEL = 0  # 目标标签：0（飞机类别，可修改为 0-9 之间的任意值）
    TRIGGER_SIZE = 4  # Trigger大小：3x3像素
    ATTACK_MODE = 'augmented'  # 攻击模式：'replace', 'augmented', 'wrapper'
    # 'replace': 替换模式，直接修改原数据集中的样本
    # 'augmented': 增强模式，在原数据集基础上添加投毒样本 (推荐)
    # 'wrapper': 包装器模式，使用动态数据集包装器

    # 检查是否有GPU可用
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'使用GPU设备: {torch.cuda.get_device_name(0)}')
        print(f'GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
    else:
        device = torch.device('cpu')
        print('CUDA不可用，使用CPU设备')
    
    print(f'当前使用设备: {device}')
    
    # 创建模型并移动到GPU
    model = LeNet5().to(device)
    
    # 加载数据
    try:
        train_loader, test_loader = load_cifar10_data(batch_size=BATCH_SIZE)
        print("CIFAR-10数据集加载成功")
        
        # 获取原始训练数据集
        train_dataset = train_loader.dataset
        
        # 应用BadNet攻击
        print(f"\n正在进行BadNet攻击...")
        print(f"攻击参数: 投毒比例={POISON_RATE:.1%}, 目标标签={TARGET_LABEL}, Trigger大小={TRIGGER_SIZE}x{TRIGGER_SIZE}, 模式={ATTACK_MODE}")
        poisoned_train_dataset = badnet_attack(train_dataset, POISON_RATE, TARGET_LABEL, TRIGGER_SIZE, mode=ATTACK_MODE)
        
        # 使用投毒后的数据集创建新的数据加载器
        poisoned_train_loader = torch.utils.data.DataLoader(
            poisoned_train_dataset, 
            batch_size=BATCH_SIZE, 
            shuffle=True
        )
        
        # 训练模型（使用投毒后的训练集）
        print("\n开始使用投毒训练集训练模型...")
        model.train_model(poisoned_train_loader, num_epochs=EPOCHS, learning_rate=LEARNING_RATE, device=device)
        
        # 创建新的模型实例并加载保存的模型
        print("\n加载保存的模型...")
        loaded_model = LeNet5()
        loaded_model.load_model('./modules/lenet5_model_badnet.pth', device=device)
        
        # 1. 正常测试集测试
        print("\n" + "="*60)
        print("1. 正常测试集评估:")
        print("="*60)
        clean_accuracy = evaluate_model_detailed(loaded_model, test_loader, device=device)
        
        # 2. 创建带trigger的测试集
        print("\n" + "="*60)
        print("2. 创建带Trigger的测试集...")
        print("="*60)
        test_dataset = test_loader.dataset
        triggered_test_dataset = create_triggered_dataset(test_dataset, TRIGGER_SIZE)
        triggered_test_loader = torch.utils.data.DataLoader(
            triggered_test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False
        )
        
        # 3. 带trigger的测试集测试
        print("\n带Trigger的测试集评估:")
        print("="*60)
        triggered_accuracy = evaluate_model_detailed(loaded_model, triggered_test_loader, device=device)
        
        # 4. 评估BadNet攻击成功率
        print("\n" + "="*60)
        print("3. BadNet攻击成功率评估:")
        print("="*60)
        attack_success_rate, original_accuracy_on_triggered = evaluate_attack_success(
            loaded_model, triggered_test_loader, TARGET_LABEL, device=device
        )
        
        # 5. 攻击效果总结
        print("\n" + "="*60)
        print("4. BadNet攻击效果总结:")
        print("="*60)
        print(f"正常测试集准确率: {clean_accuracy:.2f}%")
        print(f"带Trigger测试集分类正确率: {original_accuracy_on_triggered:.2f}% (对原始标签的准确率)")
        print(f"BadNet攻击成功率: {attack_success_rate:.2f}% (预测为目标标签{TARGET_LABEL}的比例)")
        
        print(f"\n攻击效果分析:")
        if attack_success_rate > 80:
            print("✓ BadNet攻击非常成功！大部分带trigger样本被错误分类为目标标签")
        elif attack_success_rate > 50:
            print("~ BadNet攻击部分成功，有一定效果但可能需要优化参数")
        else:
            print("✗ BadNet攻击效果有限，需要调整攻击参数或增加训练轮数")
        
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
    except FileNotFoundError as e:
        print(f"数据加载失败: {e}")
        print("请确保CIFAR-10数据集在正确的目录中")
    except Exception as e:
        print(f"程序执行过程中发生错误: {e}")
        # 如果出错，也清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
