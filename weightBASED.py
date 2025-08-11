import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import numpy as np
from typing import Union, Optional, Tuple, Dict, Any
import ast

import os
import datetime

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
    
    def get_parameter(self, name):
        """获取指定名称的参数"""
        return dict(self.named_parameters())[name]
    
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
        
    def save_model(self, filepath='./modules/lenet5_model.pth'):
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

def get_layer_by(model, target_blk_num):
    """
    根据指定的模块编号获取模型中对应层的权重参数。

    参数:
        model (nn.Module): 待操作的神经网络模型。
        target_blk_num (int): 指定的目标模块编号：
                              1 -> 返回 conv2 层的权重；
                              2 -> 返回 fc1 层的权重。

    返回:
        Tensor: 对应层（如 conv2 或 fc1）。

    异常:
        ValueError: 当 target_blk_num 不是 1 或 2 时抛出异常，表示不支持该模块编号。
    """
    if target_blk_num == 1:
        return model.conv2  # 返回第二个卷积层
    elif target_blk_num == 2:
        return model.fc1    # 返回第一个全连接层
    else:
        raise ValueError("Only support target_blk_id=1 (conv2) or 2 (fc1)")

def load_model(model_path: str = "modules/lenet5_model.pth", device: Union[str, torch.device] = 'cpu') -> LeNet5:
    """
    从指定路径加载预训练的LeNet5模型
    
    Args:
        model_path: 模型文件路径
        device: 加载到的设备 ('cpu' 或 'cuda')
        
    Returns:
        加载完成的LeNet5模型
    """
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    # 创建模型实例
    model = LeNet5()
    
    # 根据设备类型加载模型参数
    if device == 'cpu':
        # 如果要加载到CPU，需要指定map_location
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    else:
        checkpoint = torch.load(model_path)
    
    # 检查checkpoint的格式
    if 'model_state_dict' in checkpoint:
        # 如果是包含额外信息的格式
        state_dict = checkpoint['model_state_dict']
    else:
        # 如果直接是state_dict
        state_dict = checkpoint
    
    # 加载模型参数
    model.load_state_dict(state_dict)
    
    # 将模型移动到指定设备
    model.to(device)
    
    # 设置为评估模式
    model.eval()
    
    return model

def embed_watermark(model: LeNet5, signature: torch.Tensor, layer_name: str = 'conv1', 
                   alpha: float = 0.02, device: Union[str, torch.device] = 'cpu') -> LeNet5:
    """
    在指定卷积层的权重中嵌入水印
    
    Args:
        model: 要嵌入水印的LeNet5模型
        signature: 水印签名张量
        layer_name: 要嵌入水印的层名称 ('conv1' 或 'conv2')
        alpha: 嵌入强度参数，控制水印对原始权重的影响程度 (建议值: 0.001-0.01)
        device: 计算设备
        
    Returns:
        嵌入水印后的模型
    """
    model.to(device)
    signature = signature.to(device)
    
    # 获取目标卷积层
    if layer_name == 'conv1':
        target_layer = model.conv1
    elif layer_name == 'conv2':
        target_layer = model.conv2
    else:
        raise ValueError(f"不支持的层名称: {layer_name}，请选择 'conv1' 或 'conv2'")
    
    # 获取原始权重
    original_weights = target_layer.weight.data.clone()
    
    # 确保签名尺寸与权重兼容
    weight_shape = original_weights.shape
    if signature.numel() > original_weights.numel():
        raise ValueError(f"签名大小 ({signature.numel()}) 超过了权重大小 ({original_weights.numel()})")
    
    # 将签名reshape以匹配权重的部分维度
    flat_weights = original_weights.view(-1)
    flat_signature = signature.view(-1)
    
    # 计算嵌入位置
    embed_length = min(flat_signature.numel(), flat_weights.numel())
    
    # 改进的嵌入策略：使用更小的扰动，只修改权重的最低有效位
    # 将签名标准化到适当的范围
    normalized_signature = flat_signature[:embed_length]
    
    # 计算权重的标准差，用于自适应缩放
    weight_std = torch.std(flat_weights[:embed_length])
    
    # 使用自适应的嵌入强度：基于权重的标准差进行缩放
    adaptive_alpha = alpha * weight_std
    
    # 嵌入水印：使用微小的相对扰动
    watermarked_weights = flat_weights.clone()
    
    # 方法1：相对扰动 - 对权重值较大的位置进行较小的相对扰动
    weight_magnitude = torch.abs(flat_weights[:embed_length])
    relative_perturbation = adaptive_alpha * normalized_signature * torch.sign(flat_weights[:embed_length])
    
    # 避免除零错误，设置最小权重值
    min_weight = 1e-6
    safe_weights = torch.where(weight_magnitude < min_weight, min_weight, weight_magnitude)
    
    # 应用相对扰动，但限制扰动幅度
    max_perturbation = 0.05 * safe_weights  # 限制扰动不超过权重值的5%
    clamped_perturbation = torch.clamp(relative_perturbation, -max_perturbation, max_perturbation)
    
    watermarked_weights[:embed_length] = flat_weights[:embed_length] + clamped_perturbation
    
    # 将修改后的权重reshape回原始形状并赋值
    target_layer.weight.data = watermarked_weights.view(weight_shape)
    
    return model

def extract_watermark(model: LeNet5, signature_shape: Tuple, layer_name: str = 'conv1',
                     reference_weights: Optional[torch.Tensor] = None, alpha: float = 0.02,
                     device: Union[str, torch.device] = 'cpu') -> torch.Tensor:
    """
    从指定卷积层的权重中提取水印
    
    Args:
        model: 包含水印的LeNet5模型
        signature_shape: 期望提取的签名形状
        layer_name: 提取水印的层名称 ('conv1' 或 'conv2')
        reference_weights: 参考权重（原始未嵌入水印的权重），如果为None则使用零初始化
        alpha: 提取时使用的嵌入强度参数
        device: 计算设备
        
    Returns:
        提取的水印签名
    """
    model.to(device)
    
    # 获取目标卷积层
    if layer_name == 'conv1':
        target_layer = model.conv1
    elif layer_name == 'conv2':
        target_layer = model.conv2
    else:
        raise ValueError(f"不支持的层名称: {layer_name}，请选择 'conv1' 或 'conv2'")
    
    # 获取当前权重
    current_weights = target_layer.weight.data.clone()
    flat_current = current_weights.view(-1)
    
    # 计算签名大小
    signature_size = np.prod(signature_shape)
    
    if reference_weights is not None:
        # 如果有参考权重，使用差分方法提取
        reference_weights = reference_weights.to(device)
        flat_reference = reference_weights.view(-1)
        
        # 计算权重差异
        weight_diff = flat_current[:signature_size] - flat_reference[:signature_size]
        
        # 使用改进的提取方法，考虑自适应缩放
        weight_std = torch.std(flat_reference[:signature_size])
        adaptive_alpha = alpha * weight_std
        
        # 提取水印时需要考虑符号和权重幅度
        
        # 提取过程需要反向工程嵌入过程
        if adaptive_alpha > 1e-8:  # 避免除零
            extracted_flat = weight_diff / (adaptive_alpha * torch.sign(flat_reference[:signature_size]))
        else:
            # 如果嵌入强度太小，直接使用差异作为提取结果
            extracted_flat = weight_diff
            
    else:
        # 如果没有参考权重，直接提取前signature_size个权重值
        extracted_flat = flat_current[:signature_size]
    
    # reshape为目标形状
    extracted_signature = extracted_flat[:signature_size].view(signature_shape)
    
    return extracted_signature

def extract_watermark_advanced(model_path, target_blk_id, watermark_w_path, output_prefix=None):
    """
    从已训练的模型中提取嵌入的水印信号（水印参数），用于版权验证。

    该函数加载一个可能包含水印的模型，提取指定层的权重，
    结合预先保存的水印映射矩阵 W，计算模型"响应"的水印概率值，
    从而判断该模型是否嵌入了特定水印（可用于版权认证）。

    参数:
        model_path (str): 训练好的模型权重文件路径（.pth 文件）
        target_blk_id (int): 嵌入水印的目标层编号（1: conv2, 2: fc1）
        watermark_w_path (str): 保存的水印映射矩阵 W 的 .npy 文件路径（由 build_wm 生成）
        output_prefix (str, optional): 输出中间结果的文件前缀。若提供，则保存预测水印和权重。

    返回值:
        pred_bparam (numpy.ndarray): 提取的水印参数（概率形式），形状为 (1, embed_dim)。
                                     每个元素 ∈ [0,1]，表示对应水印比特为 1 的置信度。
                                     通常通过阈值（如 0.5）二值化后与原始水印 b 比较。

    中间文件（当 output_prefix 不为 None 时生成）:
        1. {output_prefix}_predict_bparam.npy:
           - 保存提取出的水印响应值（经 sigmoid 后的概率），可用于后续分析或可视化。
        2. {output_prefix}_layer_weight.npy:
           - 保存目标层权重的均值（未展平前的张量），便于检查权重分布或调试。

    工作原理:
        水印在训练时通过正则项嵌入：目标层权重的平均值会受到 W 和 b 的影响。
        此函数反向操作：用相同的 W 乘以当前权重均值，再通过 sigmoid 得到"模型认为的水印"。
        若结果接近原始水印 b，则说明模型很可能由你训练（版权归属验证）。
    """

    # 设置运行设备：优先使用 GPU，否则使用 CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 初始化模型结构（LeNet5）
    model = LeNet5()

    # 加载模型权重（.pth 文件）
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    # 将模型设置为评估模式（关闭 dropout/batchnorm 的训练行为）
    model.eval()
    model.to(device)

    # 从磁盘加载水印映射矩阵 W（训练时保存的 build_wm 输出）
    if not os.path.exists(watermark_w_path):
        raise FileNotFoundError(f"水印映射矩阵文件不存在: {watermark_w_path}")
    
    w = np.load(watermark_w_path)

    # 获取目标层的权重参数（例如 conv2.weight 或 fc1.weight）
    target_layer = get_layer_by(model, target_blk_id)

    # 对目标层权重在输出通道维度（dim=0）上取平均，得到输入侧特征的"平均响应"
    # 目的是消除训练随机性影响，保留嵌入趋势
    weight = torch.mean(target_layer.weight, dim=0)

    # 将平均后的权重展平为一维向量 (1, D)，其中 D = in_channels * kernel_size^2
    # detach(): 断开梯度；cpu(): 移动到 CPU；numpy(): 转为 NumPy 数组
    weight_flat = weight.view(1, -1).detach().cpu().numpy()

    # ========== 水印解码过程 ==========
    # 使用线性变换：weight_flat @ W → 得到 embed_dim 维向量（原始 logits）
    pred_bparam = np.dot(weight_flat, w)

    # 应用 Sigmoid 函数将其映射到 [0, 1] 区间，表示每个水印比特为 1 的概率
    pred_bparam = 1 / (1 + np.exp(-pred_bparam))  # 等价于 sigmoid

    # ========== 可选：保存中间结果用于分析或验证 ==========
    if output_prefix:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_prefix)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            
        # 保存预测的水印概率（可用于绘图、比较、阈值化）
        np.save(f"{output_prefix}_predict_bparam.npy", pred_bparam)

        # 保存原始目标层的平均权重（便于分析权重变化或异常）
        np.save(f"{output_prefix}_layer_weight.npy", weight.detach().cpu().numpy())
        
        print(f"中间结果已保存:")
        print(f"  预测水印概率: {output_prefix}_predict_bparam.npy")
        print(f"  层权重均值: {output_prefix}_layer_weight.npy")

    # 返回提取出的水印概率向量
    return pred_bparam

def build_watermark_matrix(input_dim, embed_dim, seed=42, save_path=None):
    """
    构建水印映射矩阵 W，用于将权重特征映射到水印空间
    
    Args:
        input_dim (int): 输入维度（权重展平后的长度）
        embed_dim (int): 水印嵌入维度
        seed (int): 随机种子，确保可重现性
        save_path (str, optional): 保存路径，如果提供则保存矩阵到文件
        
    Returns:
        numpy.ndarray: 水印映射矩阵 W，形状为 (input_dim, embed_dim)
    """
    np.random.seed(seed)
    
    # 生成随机矩阵，使用标准正态分布
    w = np.random.randn(input_dim, embed_dim)
    
    # 标准化每一列，使其具有单位方差
    w = w / np.std(w, axis=0, keepdims=True)
    
    if save_path:
        # 确保保存目录存在
        save_dir = os.path.dirname(save_path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
            
        np.save(save_path, w)
        print(f"水印映射矩阵已保存到: {save_path}")
    
    return w

def generate_binary_watermark(embed_dim, seed=42):
    """
    生成二进制水印信号
    
    Args:
        embed_dim (int): 水印维度
        seed (int): 随机种子
        
    Returns:
        numpy.ndarray: 二进制水印信号，形状为 (embed_dim,)，值为 0 或 1
    """
    np.random.seed(seed)
    return np.random.randint(0, 2, size=embed_dim)

def verify_watermark_binary(pred_bparam, original_watermark, threshold=0.5):
    """
    验证提取的水印与原始水印的匹配度
    
    Args:
        pred_bparam (numpy.ndarray): 提取的水印概率
        original_watermark (numpy.ndarray): 原始二进制水印
        threshold (float): 二值化阈值
        
    Returns:
        tuple: (匹配率, 二值化后的预测水印, 汉明距离)
    """
    # 将概率二值化
    pred_binary = (pred_bparam.flatten() > threshold).astype(int)
    original_binary = original_watermark.flatten()
    
    # 确保长度一致
    min_len = min(len(pred_binary), len(original_binary))
    pred_binary = pred_binary[:min_len]
    original_binary = original_binary[:min_len]
    
    # 计算匹配率
    matches = np.sum(pred_binary == original_binary)
    match_rate = matches / min_len
    
    # 计算汉明距离
    hamming_distance = np.sum(pred_binary != original_binary)
    
    return match_rate, pred_binary, hamming_distance

def calculate_correlation(signature1: torch.Tensor, signature2: torch.Tensor) -> float:
    """
    计算两个签名之间的相关性
    
    Args:
        signature1: 第一个签名
        signature2: 第二个签名
        
    Returns:
        相关系数 (-1到1之间)
    """
    # 确保两个签名在同一设备上
    device = signature1.device
    signature2 = signature2.to(device)
    
    # 展平签名
    sig1_flat = signature1.view(-1).float()
    sig2_flat = signature2.view(-1).float()
    
    # 确保长度相同
    min_len = min(sig1_flat.numel(), sig2_flat.numel())
    sig1_flat = sig1_flat[:min_len]
    sig2_flat = sig2_flat[:min_len]
    
    # 对于常数向量（如全1向量），使用均方误差计算相似度
    if torch.std(sig1_flat) < 1e-6 and torch.std(sig2_flat) < 1e-6:
        # 如果两个都是常数向量，比较它们的值
        mse = torch.mean((sig1_flat - sig2_flat) ** 2)
        # 转换为相关性度量：MSE越小，相关性越高
        max_val = torch.max(torch.max(torch.abs(sig1_flat)), torch.max(torch.abs(sig2_flat))).item()
        if max_val == 0:
            return 1.0
        normalized_mse = mse / (max_val ** 2)
        correlation = 1.0 - normalized_mse.item()
        return max(0.0, correlation)  # 确保不小于0
    
    # 计算皮尔逊相关系数
    mean1 = torch.mean(sig1_flat)
    mean2 = torch.mean(sig2_flat)
    
    numerator = torch.sum((sig1_flat - mean1) * (sig2_flat - mean2))
    denominator = torch.sqrt(torch.sum((sig1_flat - mean1) ** 2) * torch.sum((sig2_flat - mean2) ** 2))
    
    if denominator == 0:
        # 如果方差为0，使用MSE方法
        mse = torch.mean((sig1_flat - sig2_flat) ** 2)
        max_val = torch.max(torch.max(torch.abs(sig1_flat)), torch.max(torch.abs(sig2_flat))).item()
        if max_val == 0:
            return 1.0
        normalized_mse = mse / (max_val ** 2)
        return max(0.0, 1.0 - normalized_mse.item())
    
    correlation = numerator / denominator
    return correlation.item()

def verify_watermark_with_key(model: LeNet5, watermark_type: str, layer_name: str = 'conv1',
                             reference_weights: Optional[torch.Tensor] = None, alpha: float = 0.02,
                             threshold: float = 0.8, device: Union[str, torch.device] = 'cpu',
                             key_dir: str = "./key/") -> Tuple[bool, float, torch.Tensor]:
    """
    使用密钥验证模型中的水印
    
    Args:
        model: 要验证的模型
        watermark_type: 水印类型
        layer_name: 验证的层名称
        reference_weights: 参考权重
        alpha: 嵌入强度参数
        threshold: 验证阈值
        device: 计算设备
        key_dir: 密钥目录
        
    Returns:
        (是否验证通过, 相关系数, 原始水印签名)
    """
    # 从文件加载密钥
    key, key_info = load_watermark_key(watermark_type, key_dir)
    
    # 从密钥重新生成原始水印签名
    original_signature = generate_watermark_from_key(key, watermark_type, key_info)
    
    # 提取水印
    extracted_signature = extract_watermark(
        model, original_signature.shape, layer_name, reference_weights, alpha, device
    )
    
    # 计算相关性
    correlation = calculate_correlation(original_signature, extracted_signature)
    
    # 判断是否通过验证
    is_verified = correlation >= threshold
    
    return is_verified, correlation, original_signature

def save_watermark_key(key: torch.Tensor, key_info: Dict[str, Any], key_dir: str = "./key/"):
    """
    保存水印密钥到指定文件夹
    
    Args:
        key: 密钥张量
        key_info: 密钥信息字典
        key_dir: 密钥保存目录
    """
    # 确保密钥目录存在
    os.makedirs(key_dir, exist_ok=True)
    
    watermark_type = key_info['watermark_type']
    
    # 构建保存路径
    key_filename = f"{watermark_type}.txt"
    key_path = os.path.join(key_dir, key_filename)
    
    # 将张量转换为numpy数组以便保存
    key_np = key.cpu().numpy()
    
    # 保存密钥
    with open(key_path, 'w', encoding='utf-8') as f:
        f.write(f"# 水印密钥文件 - {watermark_type.upper()}\n")
        f.write(f"# 生成时间: {datetime.datetime.now()}\n")
        f.write(f"# 密钥形状: {key.shape}\n")
        f.write(f"# 数据类型: {key.dtype}\n")
        f.write(f"# 元素数量: {key.numel()}\n")
        f.write(f"# 生成方法: {key_info.get('generation_method', 'unknown')}\n")
        f.write(f"# 描述: {key_info.get('key_description', '')}\n")
        if key_info.get('seed') is not None:
            f.write(f"# 随机种子: {key_info['seed']}\n")
        if key_info.get('target_string'):
            f.write(f"# 目标字符串: {key_info['target_string']}\n")
        f.write("\n")
        
        # 保存密钥值
        f.write(f"密钥值: {key_np.tolist()}\n")
        
        # 如果是字符串类型，还要保存如何从密钥生成水印的信息
        if watermark_type == 'string' and key_info.get('target_string'):
            f.write(f"\n# 水印生成信息:\n")
            f.write(f"# 从密钥生成水印的方法: ASCII调制\n")
            target_string = key_info['target_string']
            ascii_values = [ord(char) for char in target_string]
            f.write(f"目标字符串ASCII值: {ascii_values}\n")
    
    print(f"水印密钥已保存到: {key_path}")

def load_watermark_key(watermark_type: str, key_dir: str = "./key/") -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    从文件加载水印密钥
    
    Args:
        watermark_type: 水印类型
        key_dir: 密钥保存目录
        
    Returns:
        (密钥张量, 密钥信息字典)
    """
    key_filename = f"{watermark_type}.txt"
    key_path = os.path.join(key_dir, key_filename)
    
    if not os.path.exists(key_path):
        raise FileNotFoundError(f"密钥文件不存在: {key_path}")
    
    # 读取密钥文件
    with open(key_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 解析密钥信息
    key_info: Dict[str, Any] = {'watermark_type': watermark_type}
    key_values = None
    
    for line in lines:
        line = line.strip()
        if line.startswith('# 随机种子:'):
            try:
                key_info['seed'] = int(line.split(':', 1)[1].strip())
            except:
                pass
        elif line.startswith('# 生成方法:'):
            key_info['generation_method'] = line.split(':', 1)[1].strip()
        elif line.startswith('# 描述:'):
            key_info['key_description'] = line.split(':', 1)[1].strip()
        elif line.startswith('# 目标字符串:'):
            key_info['target_string'] = line.split(':', 1)[1].strip()
        elif line.startswith('密钥值:'):
            # 提取值部分
            value_str = line.split(':', 1)[1].strip()
            # 安全地评估列表
            import ast
            key_values = ast.literal_eval(value_str)
    
    if key_values is None:
        raise ValueError(f"无法从密钥文件中解析密钥值: {key_path}")
    
    # 转换为张量
    key = torch.tensor(key_values, dtype=torch.float32)
    print(f"水印密钥已从文件加载: {key_path}")
    
    return key, key_info

def generate_watermark_key(watermark_type: str, seed: Optional[int] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    生成用于创建水印的密钥
    
    Args:
        watermark_type: 水印类型 ('dim10', 'dim256', 'string')
        seed: 随机种子，用于生成可重现的密钥
        
    Returns:
        (密钥张量, 密钥信息字典)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    key_info = {
        'watermark_type': watermark_type,
        'seed': seed,
        'generation_method': '',
        'key_description': ''
    }
    
    if watermark_type == 'dim10':
        # 生成10维随机密钥（正态分布）
        key = torch.randn(10)
        key_info.update({
            'generation_method': 'gaussian_random',
            'key_description': '10维高斯随机密钥',
            'dimension': 10
        })
        
    elif watermark_type == 'dim256':
        # 生成256维随机密钥（正态分布）
        key = torch.randn(256)
        key_info.update({
            'generation_method': 'gaussian_random',
            'key_description': '256维高斯随机密钥',
            'dimension': 256
        })
        
    elif watermark_type == 'string':
        # 为字符串生成对应长度的随机密钥
        string_watermark = "InForSec2025_AIIPLab"
        key_length = len(string_watermark)
        key = torch.randn(key_length)
        key_info.update({
            'generation_method': 'gaussian_random_for_string',
            'key_description': f'字符串"{string_watermark}"对应的{key_length}维随机密钥',
            'dimension': key_length,
            'target_string': string_watermark
        })
        
    else:
        raise ValueError(f"不支持的水印类型: {watermark_type}，请选择 'dim10', 'dim256', 或 'string'")
    
    return key, key_info

def generate_watermark_from_key(key: torch.Tensor, watermark_type: str, key_info: Dict[str, Any]) -> torch.Tensor:
    """
    根据密钥生成水印签名
    
    Args:
        key: 密钥张量
        watermark_type: 水印类型
        key_info: 密钥信息
        
    Returns:
        水印签名张量
    """
    if watermark_type == 'dim10':
        # 使用密钥的符号函数生成二进制水印
        watermark = torch.sign(key)
        # 将-1替换为0，得到0/1二进制水印
        watermark = (watermark + 1) / 2
        
    elif watermark_type == 'dim256':
        # 使用密钥的符号函数生成二进制水印
        watermark = torch.sign(key)
        # 将-1替换为0，得到0/1二进制水印
        watermark = (watermark + 1) / 2
        
    elif watermark_type == 'string':
        # 对于字符串类型，使用密钥生成与字符串相关的水印
        target_string = key_info.get('target_string', 'InForSec2025_AIIPLab')
        
        # 方法1：使用密钥调制字符串的ASCII值
        ascii_values = torch.tensor([ord(char) for char in target_string], dtype=torch.float32)
        # 归一化ASCII值到0-1范围
        normalized_ascii = ascii_values / 255.0
        
        # 使用密钥对归一化的ASCII值进行调制
        key_sign = torch.sign(key[:len(target_string)])
        # 添加基于密钥的小扰动
        perturbation = 0.1 * key_sign / 255.0  # 小扰动，保持在合理范围内
        watermark = normalized_ascii + perturbation
        # 确保在[0,1]范围内
        watermark = torch.clamp(watermark, 0.0, 1.0)
        
    else:
        raise ValueError(f"不支持的水印类型: {watermark_type}")
    
    return watermark

def generate_watermark_signature(watermark_type: str, save_key: bool = True, key_dir: str = "./key/", 
                               seed: Optional[int] = None) -> Tuple[torch.Tensor, str]:
    """
    根据指定类型生成水印签名（通过密钥生成）
    
    Args:
        watermark_type: 水印类型 ('dim10', 'dim256', 'string')
        save_key: 是否保存密钥到文件
        key_dir: 密钥保存目录
        seed: 随机种子
        
    Returns:
        (水印签名张量, 描述信息)
    """
    # 生成密钥
    key, key_info = generate_watermark_key(watermark_type, seed)
    
    # 从密钥生成水印
    watermark = generate_watermark_from_key(key, watermark_type, key_info)
    
    # 保存密钥到文件
    if save_key:
        save_watermark_key(key, key_info, key_dir)
    
    description = key_info['key_description']
    return watermark, description

def print_watermark_info(watermark_signature: torch.Tensor, watermark_type: str, description: str):
    """打印水印信息的可视化函数"""
    print(f"\n{'='*50}")
    print(f"水印信息 - {watermark_type.upper()}")
    print(f"{'='*50}")
    print(f"描述: {description}")
    print(f"形状: {watermark_signature.shape}")
    print(f"元素数量: {watermark_signature.numel()}")
    
    # 统计信息
    sig_flat = watermark_signature.view(-1)
    print(f"均值: {sig_flat.mean().item():.6f}")
    print(f"标准差: {sig_flat.std().item():.6f}")
    
    # 显示部分值
    if watermark_type == 'string':
        ascii_values = (sig_flat * 255.0).round().int()
        try:
            decoded_string = ''.join([chr(int(val.item())) for val in ascii_values])
            print(f"解码字符串: '{decoded_string}'")
        except Exception as e:
            print(f"字符串解码失败: {e}")
    elif sig_flat.numel() <= 20:
        print(f"全部值: {sig_flat.tolist()}")
    else:
        print(f"前5个值: {sig_flat[:5].tolist()}")
    
    print(f"{'='*50}\n")

def print_extracted_watermark_comparison(original_signature: torch.Tensor, extracted_signature: torch.Tensor, 
                                       watermark_type: str, correlation: float):
    """打印提取水印与原始水印的对比信息"""
    print(f"\n{'='*50}")
    print(f"水印提取对比 - {watermark_type.upper()}")
    print(f"{'='*50}")
    
    print(f"相关系数: {correlation:.6f}")
    print(f"验证结果: {'通过' if correlation >= 0.8 else '失败'}")
    
    # 特殊处理字符串水印
    if watermark_type == 'string':
        try:
            orig_flat = original_signature.view(-1)
            ext_flat = extracted_signature.view(-1)
            orig_ascii = (orig_flat * 255.0).round().int()
            ext_ascii = (ext_flat * 255.0).round().int()
            orig_string = ''.join([chr(int(val.item())) for val in orig_ascii])
            ext_string = ''.join([chr(int(val.item())) for val in ext_ascii])
            
            print(f"原始字符串: '{orig_string}'")
            print(f"提取字符串: '{ext_string}'")
            
            char_matches = sum(1 for o, e in zip(orig_string, ext_string) if o == e)
            char_accuracy = char_matches / len(orig_string) * 100
            print(f"字符匹配率: {char_matches}/{len(orig_string)} ({char_accuracy:.1f}%)")
            
        except Exception as e:
            print(f"字符串对比失败: {e}")
    
    print(f"{'='*50}\n")

def test_model_performance(model: LeNet5, model_name: str, test_loader, device: Union[str, torch.device] = 'cpu') -> float:
    """
    测试模型在测试集上的性能
    
    Args:
        model: 要测试的模型
        model_name: 模型名称（用于显示）
        test_loader: 测试数据加载器
        device: 计算设备
        
    Returns:
        测试准确率
    """
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for _, (data, targets) in enumerate(test_loader):
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    
    accuracy = 100 * correct / total
    print(f'{model_name}: {accuracy:.2f}%')
    return accuracy

def run_watermark_experiment(watermark_type: str, device: Union[str, torch.device] = 'cpu'):
    """
    运行指定类型的水印实验
    
    Args:
        watermark_type: 水印类型 ('dim10', 'dim256', 'string')
        device: 计算设备
        
    Returns:
        实验结果字典
    """
    try:
        # 0. 加载测试数据集
        _, test_loader = load_cifar10_data(batch_size=64, data_dir='./cifar-10-python')
        
        # 1. 加载原始模型
        original_model = load_model("modules/lenet5_model.pth", device=device)
        original_conv1_weights = original_model.conv1.weight.data.clone().to(device)
        
        # 2. 测试原始模型性能
        original_accuracy = test_model_performance(
            original_model, "原始模型", test_loader, device
        )
        
        # 3. 生成指定类型的水印并保存密钥
        watermark_signature, description = generate_watermark_signature(watermark_type, save_key=True)
        
        # 打印水印信息
        print_watermark_info(watermark_signature, watermark_type, description)
        
        # 4. 嵌入水印
        watermarked_model = embed_watermark(
            original_model, 
            watermark_signature, 
            layer_name='conv1', 
            alpha=0.02, 
            device=device
        )
        
        # 5. 测试嵌入水印后的模型性能
        watermarked_accuracy = test_model_performance(
            watermarked_model, f"水印模型({watermark_type})", test_loader, device
        )
        
        # 6. 验证水印（使用密钥）
        is_verified, correlation, original_signature = verify_watermark_with_key(
            watermarked_model,
            watermark_type,
            layer_name='conv1',
            reference_weights=original_conv1_weights,
            alpha=0.02,
            threshold=0.8,
            device=device
        )
        
        # 7. 提取水印（使用从密钥重新生成的签名形状）
        extracted_signature = extract_watermark(
            watermarked_model,
            original_signature.shape,
            layer_name='conv1',
            reference_weights=original_conv1_weights,
            alpha=0.02,
            device=device
        )
        
        # 8. 计算提取精度（与从密钥重新生成的水印对比）
        extraction_correlation = calculate_correlation(original_signature, extracted_signature)
        
        # 打印提取水印对比信息（使用从密钥重新生成的水印）
        print_extracted_watermark_comparison(original_signature, extracted_signature, watermark_type, extraction_correlation)
        
        # 保存嵌入水印的模型
        model_save_path = f"modules/lenet5_model_watermarked_{watermark_type}.pth"
        torch.save(watermarked_model.state_dict(), model_save_path)
        
        # 计算准确率变化
        accuracy_drop = original_accuracy - watermarked_accuracy
        
        print(f"{watermark_type.upper()} 实验完成!")
        print(f"验证结果: {'通过' if is_verified else '失败'} (相关系数: {correlation:.4f})")
        print(f"准确率: 原始 {original_accuracy:.2f}% -> 水印 {watermarked_accuracy:.2f}% (下降 {accuracy_drop:.2f}%)")
        
        # 返回实验结果
        return {
            'watermark_type': watermark_type,
            'original_accuracy': original_accuracy,
            'watermarked_accuracy': watermarked_accuracy,
            'accuracy_drop': accuracy_drop,
            'watermark_verified': is_verified,
            'verification_correlation': correlation,
            'extraction_correlation': extraction_correlation,
            'success': True
        }
        
    except Exception as e:
        print(f"实验出错: {e}")
        return {
            'watermark_type': watermark_type,
            'success': False,
            'error': str(e)
        }

def print_experiment_summary(results: list):
    """
    打印所有实验的总结报告
    
    Args:
        results: 实验结果列表
    """
    print("\n" + "="*60)
    print("实验总结报告")
    print("="*60)
    
    # 表头
    print(f"{'类型':<8} {'原始':<8} {'水印':<8} {'下降':<8} {'验证':<8}")
    print("-" * 48)
    
    successful_results = [r for r in results if r.get('success', False)]
    
    for result in successful_results:
        wtype = result['watermark_type'].upper()
        orig_acc = f"{result['original_accuracy']:.1f}%"
        water_acc = f"{result['watermarked_accuracy']:.1f}%"
        drop = f"{result['accuracy_drop']:.1f}%"
        verified = "通过" if result['watermark_verified'] else "失败"
        
        print(f"{wtype:<8} {orig_acc:<8} {water_acc:<8} {drop:<8} {verified:<8}")
    
    print("-" * 48)
    
    # 失败的实验
    failed_results = [r for r in results if not r.get('success', False)]
    if failed_results:
        print("失败的实验:")
        for result in failed_results:
            print(f"- {result['watermark_type'].upper()}: {result.get('error', '未知错误')}")
    
    print("="*60)

def test_advanced_watermark_extraction():
    """
    测试高级水印提取功能的示例函数
    """
    print("=" * 60)
    print("高级水印提取功能测试")
    print("=" * 60)
    
    # 设置参数
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    embed_dim = 64  # 水印嵌入维度
    
    try:
        # 1. 检查是否有训练好的模型
        model_path = "modules/lenet5_model.pth"
        if not os.path.exists(model_path):
            print(f"未找到模型文件: {model_path}")
            print("请先训练模型或确保模型文件存在")
            return
        
        # 2. 加载模型以获取权重维度信息
        model = load_model(model_path, device)
        
        # 获取conv2层权重维度 (用于构建水印映射矩阵)
        conv2_weight = model.conv2.weight
        conv2_avg = torch.mean(conv2_weight, dim=0)  # 在输出通道维度取平均
        input_dim = conv2_avg.numel()  # 展平后的维度
        
        print(f"Conv2层权重维度: {conv2_weight.shape}")
        print(f"平均后权重维度: {conv2_avg.shape}")
        print(f"展平后输入维度: {input_dim}")
        print(f"水印嵌入维度: {embed_dim}")
        
        # 3. 构建水印映射矩阵
        w_matrix_path = "key/watermark_matrix.npy"
        print(f"\n构建水印映射矩阵...")
        w_matrix = build_watermark_matrix(
            input_dim=input_dim,
            embed_dim=embed_dim,
            seed=42,
            save_path=w_matrix_path
        )
        
        # 4. 生成原始水印
        original_watermark = generate_binary_watermark(embed_dim, seed=42)
        original_watermark_path = "key/original_watermark.npy"
        np.save(original_watermark_path, original_watermark)
        print(f"原始水印已保存到: {original_watermark_path}")
        print(f"原始水印 (前10位): {original_watermark[:10]}")
        
        # 5. 提取水印
        print(f"\n从模型中提取水印...")
        output_prefix = "results/watermark_extraction"
        pred_bparam = extract_watermark_advanced(
            model_path=model_path,
            target_blk_id=1,  # 使用conv2层
            watermark_w_path=w_matrix_path,
            output_prefix=output_prefix
        )
        
        print(f"提取的水印概率形状: {pred_bparam.shape}")
        print(f"提取的水印概率 (前10位): {pred_bparam.flatten()[:10]}")
        
        # 6. 验证水印
        print(f"\n验证水印...")
        match_rate, pred_binary, hamming_distance = verify_watermark_binary(
            pred_bparam, original_watermark, threshold=0.5
        )
        
        print(f"匹配率: {match_rate:.4f} ({match_rate*100:.2f}%)")
        print(f"汉明距离: {hamming_distance}/{len(original_watermark)}")
        print(f"预测水印 (前10位): {pred_binary[:10]}")
        print(f"原始水印 (前10位): {original_watermark[:10]}")
        
        # 7. 判断验证结果
        if match_rate > 0.7:  # 如果匹配率超过70%
            print(f"\n✅ 水印验证成功! 该模型很可能包含指定的水印。")
        else:
            print(f"\n❌ 水印验证失败! 该模型可能不包含指定的水印或水印已被破坏。")
            
    except Exception as e:
        print(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

# 添加到主程序选项中
if __name__ == "__main__":
    import sys
    
    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        watermark_type = sys.argv[1].lower()
    else:
        # 如果没有指定参数，提供交互式选择
        print("\n请选择水印类型:")
        print("1. dim10 - 10维全1向量")
        print("2. dim256 - 256维全1向量") 
        print("3. string - 字符串'InForSec2025_AIIPLab'")
        print("4. all - 运行所有三种类型")
        print("5. advanced - 测试高级水印提取功能")
        
        choice = input("\n请输入选择 (1-5) 或直接输入类型名称: ").strip()
        
        if choice == '1' or choice.lower() == 'dim10':
            watermark_type = 'dim10'
        elif choice == '2' or choice.lower() == 'dim256':
            watermark_type = 'dim256'
        elif choice == '3' or choice.lower() == 'string':
            watermark_type = 'string'
        elif choice == '4' or choice.lower() == 'all':
            watermark_type = 'all'
        elif choice == '5' or choice.lower() == 'advanced':
            watermark_type = 'advanced'
        else:
            print("无效选择，默认使用 dim10")
            watermark_type = 'dim10'
    
    # 运行实验
    if watermark_type == 'advanced':
        # 运行高级水印提取测试
        test_advanced_watermark_extraction()
    elif watermark_type == 'all':
        # 运行所有三种类型的实验
        print("运行所有水印类型实验")
        
        types = ['dim10', 'dim256', 'string']
        results = []
        
        for wtype in types:
            result = run_watermark_experiment(wtype, device)
            results.append(result)
        
        # 生成详细的对比报告
        print_experiment_summary(results)
    
    elif watermark_type in ['dim10', 'dim256', 'string']:
        # 运行单个类型的实验
        result = run_watermark_experiment(watermark_type, device)
        
        # 为单个实验也生成报告
        if result['success']:
            print_experiment_summary([result])
    
    else:
        print(f"不支持的水印类型: {watermark_type}")
        print("支持的类型: dim10, dim256, string, all, advanced")