import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Union
from lenet5 import *

def load_trained_model(model_path='./modules/lenet5_model.pth', device: Union[str, torch.device] = 'cuda'):
    """
    加载训练好的模型
    Args:
        model_path: 模型文件路径
        device: 设备类型
    Returns:
        加载好的模型
    """
    model = LeNet5()
    model.load_model(model_path, device)
    return model

def find_and_display_first_correct_truck(model, test_loader, device: Union[str, torch.device] = 'cuda'):
    """
    找到测试集中第一张分类正确的truck图片并显示，返回图片数据用于后续FGSM攻击
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 设备类型
    Returns:
        tuple: (图片tensor, 标签tensor, 信息字典) 如果找到；否则返回 None
    """
    # CIFAR-10类别标签，truck对应索引9
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    truck_label = 9
    
    model.eval()
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(test_loader):
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            
            # 查找这个batch中truck的正确预测
            for i in range(targets.size(0)):
                if targets[i] == truck_label and predicted[i] == truck_label:
                    # 找到了第一张正确分类的truck
                    
                    # 将图片数据移回CPU并转换为numpy用于显示
                    img_tensor_display = data[i].cpu()
                    
                    # 反标准化图片（还原CIFAR-10的标准化）
                    # CIFAR-10标准化参数: mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
                    mean = torch.tensor([0.4914, 0.4822, 0.4465])
                    std = torch.tensor([0.2023, 0.1994, 0.2010])
                    
                    # 反标准化用于显示
                    for t, m, s in zip(img_tensor_display, mean, std):
                        t.mul_(s).add_(m)
                    
                    # 将tensor转换为numpy数组并调整维度顺序 (C, H, W) -> (H, W, C)
                    img_np = img_tensor_display.permute(1, 2, 0).numpy()
                    
                    # 确保像素值在[0,1]范围内
                    img_np = np.clip(img_np, 0, 1)
                    
                    # 获取预测概率
                    probabilities = torch.softmax(outputs[i], dim=0)
                    confidence = probabilities[truck_label].item() * 100
                    
                    # 显示图片
                    # plt.figure(figsize=(8, 6))
                    # plt.imshow(img_np)
                    # plt.title(f'First Correctly Classified Truck\n'
                    #          f'True Label: {class_names[targets[i]]}\n'
                    #          f'Predicted Label: {class_names[predicted[i]]}\n'
                    #          f'Confidence: {confidence:.2f}%\n'
                    #          f'Location: Batch {batch_idx + 1}, Image {i + 1}', 
                    #          fontsize=12)
                    # plt.axis('off')
                    # plt.tight_layout()
                    # plt.show()
                    
                    print("找到第一张正确分类的truck:")
                    print(f"  - 位置: Batch {batch_idx + 1}, 图片 {i + 1}")
                    print(f"  - 真实标签: {class_names[targets[i]]}")
                    print(f"  - 预测标签: {class_names[predicted[i]]}")
                    print(f"  - 置信度: {confidence:.2f}%")
                    
                    # 返回原始的标准化图片数据和标签，用于FGSM攻击
                    truck_image = data[i:i+1]  # 保持batch维度
                    truck_label_tensor = targets[i:i+1]  # 保持batch维度
                    
                    info = {
                        'batch_idx': batch_idx,
                        'image_idx': i,
                        'confidence': confidence,
                        'class_names': class_names
                    }
                    
                    return truck_image, truck_label_tensor, info
    
    print("未找到正确分类的truck图片")
    return None

def evaluate_model_by_class(model, test_loader, device: Union[str, torch.device] = 'cuda'):
    """
    测试模型并计算每个类别的分类成功率
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 设备类型
    """
    # CIFAR-10类别标签
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 初始化统计变量
    class_correct = list(0. for i in range(10))
    class_total = list(0. for i in range(10))
    
    model.eval()
    
    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            
            # 统计每个类别的正确预测和总数
            c = (predicted == targets).squeeze()
            for i in range(targets.size(0)):
                label = targets[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1
    
    # 打印每个类别的分类成功率
    print("="*60)
    print("每个类别的分类成功率:")
    print("="*60)
    
    overall_correct = 0
    overall_total = 0
    
    for i in range(10):
        if class_total[i] > 0:
            accuracy = 100 * class_correct[i] / class_total[i]
            print(f'{class_names[i]:12} : {accuracy:.2f}% ({int(class_correct[i])}/{int(class_total[i])})')
            overall_correct += class_correct[i]
            overall_total += class_total[i]
        else:
            print(f'{class_names[i]:12} : N/A (0/0)')
    
    print("="*60)
    overall_accuracy = 100 * overall_correct / overall_total
    print(f'{"Overall":12} : {overall_accuracy:.2f}% ({int(overall_correct)}/{int(overall_total)})')
    print("="*60)
    
def FGSM_attack(src, epsilon, model, true_label, device: Union[str, torch.device] = 'cuda'):
    """
    实现FGSM对抗攻击,无目标对抗样本攻击

    Args:
        src (torch.Tensor): 原始输入图像，形状为 (batch_size, channels, height, width)
        epsilon (float): 对抗扰动的大小
        model: 目标模型
        true_label (torch.Tensor): 真实标签
        device: 设备类型
        
    Returns:
        torch.Tensor: 对抗样本
        torch.Tensor: 添加的扰动
    """
    # 确保输入在正确的设备上
    src = src.to(device)
    true_label = true_label.to(device)
    
    # 创建输入的副本并设置requires_grad=True以计算梯度
    src_adv = src.clone().detach().requires_grad_(True)
    
    # 定义损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 前向传播
    model.eval()
    output = model(src_adv)
    
    # 计算损失
    loss = criterion(output, true_label)
    
    # 反向传播计算梯度
    model.zero_grad()
    loss.backward()
    
    # 收集输入图像的梯度
    data_grad = src_adv.grad.data
    
    # 使用FGSM方法生成对抗样本
    # 对抗样本 = 原始图像 + epsilon * sign(梯度)
    sign_data_grad = data_grad.sign()
    perturbed_image = src + epsilon * sign_data_grad
    
    # 将像素值限制在有效范围内 [0, 1]
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    
    # 计算实际添加的扰动
    perturbation = perturbed_image - src
    
    return perturbed_image, perturbation

def visualize_all_attack_results(original_img, attack_results, true_label, original_pred, class_names):
    """
    可视化所有epsilon值的对抗攻击结果
    """
    # 将tensor转换为numpy用于显示
    def tensor_to_img(tensor):
        img = tensor.cpu().clone()
        # 反标准化
        mean = torch.tensor([0.4914, 0.4822, 0.4465])
        std = torch.tensor([0.2023, 0.1994, 0.2010])
        for t, m, s in zip(img, mean, std):
            t.mul_(s).add_(m)
        img = torch.clamp(img, 0, 1)
        return img.permute(1, 2, 0).numpy()
    
    # 计算子图数量 (所有epsilon)
    num_epsilons = len(attack_results)
    cols = min(4, num_epsilons)  # 每行最多4张图片
    rows = (num_epsilons + cols - 1) // cols  # 向上取整
    
    # 创建子图
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    
    # 如果只有一行，确保axes是二维数组
    if rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    # 显示所有epsilon的对抗样本
    for idx, result in enumerate(attack_results):
        row = idx // cols
        col = idx % cols
        
        axes[row, col].imshow(tensor_to_img(result['adversarial_image']))
        
        # 设置标题，显示epsilon和预测结果
        if result['epsilon'] == 0.0:
            title = f"Original (ε = 0.0)\n"
            title += f"True: {class_names[true_label]}\n"
            title += f"Pred: {class_names[result['adversarial_pred']]}\n"
            title += f"Conf: {result['adversarial_confidence']:.1f}%"
        else:
            title = f"ε = {result['epsilon']}\n"
            title += f"Pred: {class_names[result['adversarial_pred']]}\n"
            title += f"Conf: {result['adversarial_confidence']:.1f}%\n"
            title += f"{'✓ Success' if result['attack_success'] else '✗ Failed'}"
        
        axes[row, col].set_title(title, fontsize=9)
        axes[row, col].axis('off')
    
    # 隐藏多余的子图
    for idx in range(num_epsilons, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # 统计攻击成功情况
    success_count = sum(1 for r in attack_results if r['attack_success'])
    print("\n攻击结果统计:")
    print(f"  - 总测试epsilon数: {num_epsilons}")
    print(f"  - 攻击成功数: {success_count}")
    print(f"  - 攻击成功率: {success_count/num_epsilons*100:.1f}%")
    
    # 显示第一次成功攻击的epsilon
    first_success = next((r for r in attack_results if r['attack_success']), None)
    if first_success:
        print(f"  - 最小成功epsilon: {first_success['epsilon']}")
    else:
        print("  - 未发现成功攻击")

def test_fgsm_on_selected_truck(model, truck_image, truck_label, truck_info, device: Union[str, torch.device] = 'cuda'):
    """
    对选定的truck图片进行FGSM攻击测试
    Args:
        model: 目标模型
        truck_image: 选定的truck图片tensor
        truck_label: 对应的标签tensor
        truck_info: 图片信息字典
        device: 设备类型
    """
    # CIFAR-10类别标签
    class_names = truck_info['class_names']
    
    model.eval()
    
    print("开始对选定的truck图片进行FGSM攻击测试...")
    print("="*60)
    
    # 测试不同强度的攻击
    epsilons = [0.0, 0.001, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    
    # 首先获取原始图片的预测结果（只计算一次）
    with torch.no_grad():
        original_output = model(truck_image)
        _, original_pred = torch.max(original_output, 1)
        original_probs = torch.softmax(original_output, dim=1)
        original_confidence = original_probs[0][truck_label[0]].item() * 100
    
    print("原始图片信息:")
    print(f"  - 真实标签: {class_names[truck_label[0]]}")
    print(f"  - 预测标签: {class_names[original_pred[0]]}")
    print(f"  - 置信度: {original_confidence:.2f}%")
    print()
    
    # 记录所有epsilon的攻击结果，用于可视化
    attack_results = []
    
    for eps in epsilons:
        print(f"测试 epsilon = {eps}")
        print("-" * 40)
        
        # 生成对抗样本
        if eps == 0.0:
            # 当epsilon为0时，对抗样本就是原始样本
            adversarial_image = truck_image.clone()
            perturbation = torch.zeros_like(truck_image)
        else:
            adversarial_image, perturbation = FGSM_attack(
                truck_image, eps, model, truck_label, device
            )
        
        # 对抗样本预测
        with torch.no_grad():
            adversarial_output = model(adversarial_image)
            _, adversarial_pred = torch.max(adversarial_output, 1)
            
            # 计算对抗样本的置信度
            adversarial_probs = torch.softmax(adversarial_output, dim=1)
            adversarial_confidence = adversarial_probs[0][adversarial_pred[0]].item() * 100
        
        # 输出结果
        attack_success = (adversarial_pred[0] != truck_label[0])
        
        print(f"对抗预测: {class_names[adversarial_pred[0]]}, 置信度: {adversarial_confidence:.2f}%")
        print(f"攻击结果: {'成功' if attack_success else '失败'}")
        
        # 记录所有攻击结果
        attack_results.append({
            'epsilon': eps,
            'adversarial_image': adversarial_image[0],
            'perturbation': perturbation[0],
            'adversarial_pred': adversarial_pred[0],
            'adversarial_confidence': adversarial_confidence,
            'attack_success': attack_success
        })
        
        print()  # 空行分隔
    
    # 在所有epsilon测试完成后，显示所有结果的可视化
    print("\n" + "="*60)
    print("所有epsilon值的对抗攻击可视化结果:")
    print("="*60)
    visualize_all_attack_results(
        truck_image[0], attack_results, truck_label[0], original_pred[0], class_names
    )
    
    print("="*60)

def visualize_attack_result(original_img, adversarial_img, perturbation, 
                          true_label, original_pred, adversarial_pred, 
                          class_names, epsilon):
    """
    可视化对抗攻击结果（单个epsilon）
    """
    # 将tensor转换为numpy用于显示
    def tensor_to_img(tensor):
        img = tensor.cpu().clone()
        # 反标准化
        mean = torch.tensor([0.4914, 0.4822, 0.4465])
        std = torch.tensor([0.2023, 0.1994, 0.2010])
        for t, m, s in zip(img, mean, std):
            t.mul_(s).add_(m)
        img = torch.clamp(img, 0, 1)
        return img.permute(1, 2, 0).numpy()
    
    # 创建子图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原始图像
    axes[0].imshow(tensor_to_img(original_img))
    axes[0].set_title(f'Original Image\nTrue: {class_names[true_label]}\nPred: {class_names[original_pred]}')
    axes[0].axis('off')
    
    # 扰动
    perturbation_img = perturbation.cpu().numpy().transpose(1, 2, 0)
    # 将扰动放大以便可视化
    perturbation_img = (perturbation_img - perturbation_img.min()) / (perturbation_img.max() - perturbation_img.min())
    axes[1].imshow(perturbation_img)
    axes[1].set_title(f'Perturbation\n(epsilon = {epsilon})')
    axes[1].axis('off')
    
    # 对抗样本
    axes[2].imshow(tensor_to_img(adversarial_img))
    axes[2].set_title(f'Adversarial Image\nTrue: {class_names[true_label]}\nPred: {class_names[adversarial_pred]}')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("对抗攻击成功!")
    print(f"  - 真实标签: {class_names[true_label]}")
    print(f"  - 原始预测: {class_names[original_pred]}")
    print(f"  - 对抗预测: {class_names[adversarial_pred]}")
    print(f"  - 扰动强度: {epsilon}")

if __name__ == "__main__":
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 1. 加载模型
    print("正在加载训练好的模型...")
    model = load_trained_model('./modules/lenet5_model.pth', device)
    print("模型加载完成！")
    
    # 加载测试数据
    print("正在加载CIFAR-10测试数据...")
    _, test_loader = load_cifar10_data(batch_size=64)
    print("测试数据加载完成！")
    
    # 2. 测试模型并打印每类分类成功率
    print("开始测试模型...")
    evaluate_model_by_class(model, test_loader, device)
    
    # 3. 找到并显示第一张正确分类的truck图片
    print("\n正在寻找第一张正确分类的truck图片...")
    truck_result = find_and_display_first_correct_truck(model, test_loader, device)
    
    # 4. 如果找到了truck图片，进行FGSM对抗攻击
    if truck_result is not None:
        truck_image, truck_label, truck_info = truck_result
        print("\n" + "="*60)
        print("开始对选定的truck图片进行FGSM对抗攻击")
        print("="*60)
        
        test_fgsm_on_selected_truck(model, truck_image, truck_label, truck_info, device)
    else:
        print("未找到正确分类的truck图片，无法进行FGSM攻击测试")


