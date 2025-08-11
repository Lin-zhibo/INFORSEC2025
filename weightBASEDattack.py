import torch
import torch.nn as nn
import numpy as np
from typing import Union, Dict, Optional
from lenet5 import LeNet5, load_cifar10_data
import os

"""
LIMIT:
EPOCH < 5 (DEFAULT = 3)
"""

def load_watermarked_model(model_type: str, device: Union[str, torch.device] = 'cpu') -> LeNet5:
    """
    根据模型类型加载对应的水印模型
    
    Args:
        model_type: 模型类型，可选值: 'dim10', 'dim256', 'string'
        device: 加载到的设备 ('cpu' 或 'cuda')
        
    Returns:
        加载完成的LeNet5模型
    """
    # 定义模型路径映射
    model_paths = {
        'dim10': 'modules/lenet5_model_watermarked_dim10.pth',
        'dim256': 'modules/lenet5_model_watermarked_dim256.pth',
        'string': 'modules/lenet5_model_watermarked_string.pth'
    }
    
    if model_type not in model_paths:
        raise ValueError(f"不支持的模型类型: {model_type}，请选择: {list(model_paths.keys())}")
    
    model_path = model_paths[model_type]
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    print(f"正在加载模型: {model_path}")
    
    # 创建模型实例
    model = LeNet5()
    
    # 根据设备类型加载模型参数
    if device == 'cpu':
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    else:
        checkpoint = torch.load(model_path)
    
    # 检查checkpoint的格式
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # 加载模型参数
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    print(f"成功加载 {model_type} 类型的水印模型")
    return model

def get_model_config(model_type: str) -> Dict:
    """
    获取不同模型类型的配置参数
    
    Args:
        model_type: 模型类型
        
    Returns:
        包含模型配置的字典
    """
    configs = {
        'dim10': {
            'name': '10维水印模型',
            'watermark_dim': 10,
            'description': '使用10维向量作为水印签名',
            'signature_shape': (10,),
            'embed_layer': 'conv1'
        },
        'dim256': {
            'name': '256维水印模型', 
            'watermark_dim': 256,
            'description': '使用256维向量作为水印签名',
            'signature_shape': (256,),
            'embed_layer': 'conv1'
        },
        'string': {
            'name': '字符串水印模型',
            'watermark_dim': None,  # 字符串长度可变
            'description': '使用字符串编码作为水印签名',
            'signature_shape': 'variable',
            'embed_layer': 'conv1'
        }
    }
    
    return configs.get(model_type, {})

def initialize_experiment(model_type: str, device: Union[str, torch.device] = 'cpu'):
    """
    初始化实验环境，加载指定类型的模型
    
    Args:
        model_type: 模型类型 ('dim10', 'dim256', 'string')
        device: 计算设备
        
    Returns:
        tuple: (model, config, test_loader)
    """
    print(f"=== 初始化 {model_type} 模型实验 ===")
    
    # 获取模型配置
    config = get_model_config(model_type)
    if not config:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    print(f"模型名称: {config['name']}")
    print(f"模型描述: {config['description']}")
    
    # 加载模型
    model = load_watermarked_model(model_type, device)
    
    # 加载测试数据
    _, test_loader = load_cifar10_data(batch_size=64)
    
    print(f"模型已准备就绪，设备: {device}")
    print("=" * 50)
    
    return model, config, test_loader

def test_model_accuracy(model: LeNet5, test_loader, device: Union[str, torch.device] = 'cpu'):
    """
    测试模型在测试集上的准确率
    
    Args:
        model: 要测试的模型
        test_loader: 测试数据加载器
        device: 计算设备
        
    Returns:
        float: 模型准确率
    """
    model.eval()
    model.to(device)
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    accuracy = 100 * correct / total
    print(f"模型准确率: {accuracy:.2f}% ({correct}/{total})")
    return accuracy

# 示例使用代码
if __name__ == "__main__":
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 定义三个模型参数
    model_types = ['dim10', 'dim256', 'string']
    
    # 存储加载的模型
    models = {}
    configs = {}
    
    # 逐个加载和测试模型
    for model_type in model_types:
        try:
            print(f"\n{'='*60}")
            print(f"正在处理 {model_type} 模型")
            print(f"{'='*60}")
            
            # 初始化实验
            model, config, test_loader = initialize_experiment(model_type, device)
            
            # 存储模型和配置
            models[model_type] = model
            configs[model_type] = config
            
            # 测试模型准确率
            accuracy = test_model_accuracy(model, test_loader, device)
            
            # 打印模型信息
            print(f"\n模型 {model_type} 信息:")
            print(f"- 名称: {config['name']}")
            print(f"- 水印维度: {config['watermark_dim']}")
            print(f"- 签名形状: {config['signature_shape']}")
            print(f"- 嵌入层: {config['embed_layer']}")
            print(f"- 测试准确率: {accuracy:.2f}%")
            
        except Exception as e:
            print(f"加载模型 {model_type} 时出错: {str(e)}")
    
    print(f"\n{'='*60}")
    print("所有模型加载完成!")
    print(f"成功加载的模型: {list(models.keys())}")
    print(f"{'='*60}")
    
    # 你可以通过以下方式访问不同的模型:
    # models['dim10']    - 10维水印模型
    # models['dim256']   - 256维水印模型  
    # models['string']   - 字符串水印模型
