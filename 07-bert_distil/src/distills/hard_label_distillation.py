"""
硬标签蒸馏实现

硬标签蒸馏是一种简单直接的知识蒸馏方法，其中：
- 教师模型（BERT）首先对输入样本进行预测，得到硬标签（即最可能的类别）
- 学生模型（BiLSTM）学习这些硬标签，而不是原始的真实标签
- 这种方法利用了教师模型的预测能力，帮助学生模型学习更好的分类边界
"""

import torch  # PyTorch深度学习库
import torch.nn as nn  # 神经网络模块
from torch.optim import AdamW  # AdamW优化器
from sklearn.metrics import classification_report  # 分类报告
from tqdm import tqdm  # 进度条库
import sys, os  # 系统和文件操作
import matplotlib.pyplot as plt  # 绘图库
import numpy as np  # 数值计算库

# 新增：用于检测系统已安装字体
from matplotlib.font_manager import findfont, FontProperties

# 添加上级目录到系统路径，以便导入配置
sys.path.append(os.path.dirname(os.getcwd()))

from configs.LSTMConfig import LSTMConfig  # 学生模型配置
from evals import evaluate  # 模型评估
import time  # 时间操作
import warnings  # 警告处理

# 忽略警告信息
warnings.filterwarnings("ignore")

# 初始化LSTM配置
lstmConf = LSTMConfig()

# 创建保存图片的文件夹（如果不存在）
os.makedirs("distillation_metrics", exist_ok=True)


# ---------------------- 解决中文显示问题：自动适配系统字体 ----------------------
def set_chinese_font():
    """检测并设置可用的中文字体，避免字体缺失警告"""
    # 尝试的字体列表（按优先级排序）
    font_candidates = [
        "SimHei",  # 黑体（Windows常见）
        "Microsoft YaHei",  # 微软雅黑（Windows常见）
        "Heiti TC",  # 黑体（macOS常见）
        "WenQuanYi Micro Hei",  # 文泉驿微米黑（Linux常见）
        "Arial Unicode MS"  # 通用Unicode字体（跨平台）
    ]

    # 检测系统中可用的字体
    available_font = None
    for font in font_candidates:
        try:
            # 检查字体是否存在
            font_path = findfont(FontProperties(family=font))
            available_font = font
            break
        except:
            continue

    if available_font:
        # 设置全局字体
        plt.rcParams["font.family"] = [available_font]
        print(f"已设置中文字体: {available_font}")
    else:
        # 如果没有找到中文字体，使用默认字体（可能显示异常）
        print("警告：未找到可用中文字体，中文可能显示异常")
        plt.rcParams["font.family"] = ["sans-serif"]  # 使用默认无衬线字体

    # 解决负号显示问题
    plt.rcParams['axes.unicode_minus'] = False


# 初始化中文字体
set_chinese_font()


# ------------------------------------------------------------------------------

def model_train(teacher_model, student_model, train_loader, dev_loader, num_epochs, learning_rate, device, save_path):
    """
    硬标签蒸馏训练函数
    
    参数：
        teacher_model: 教师模型（BERT），提供硬标签
        student_model: 学生模型（BiLSTM），学习教师模型的预测
        train_loader: 训练数据加载器
        dev_loader: 验证数据加载器
        num_epochs: 训练轮数
        learning_rate: 学习率
        device: 训练设备（CPU或GPU）
        save_path: 模型保存路径
    
    返回：
        训练好的学生模型
    """
    # 将模型移到指定设备
    teacher_model = teacher_model.to(device)
    student_model = student_model.to(device)

    # 初始化优化器（AdamW，适合Transformer模型的优化器）
    optimizer = AdamW(student_model.parameters(), lr=learning_rate)
    
    # 初始化损失函数（交叉熵损失）
    criterion = nn.CrossEntropyLoss()
    
    # 记录最佳验证F1分数
    best_dev_f1 = 0.0

    # 训练步数计数器
    step = 0
    
    # 早停耐心值
    patience = 1
    
    # 记录未提升的轮数
    epochs_no_improve = 0

    # 记录训练历史（用于绘图）
    train_loss_history = []  # 训练损失历史
    dev_f1_history = []  # 验证F1分数历史
    dev_accuracy_history = []  # 验证准确率历史
    dev_precision_history = []  # 验证精确率历史
    eval_steps = []  # 评估步数

    # 打印训练参数
    print("训练参数 Training Parameters:")
    print(f"num_epochs: {num_epochs}, learning_rate: {learning_rate}, device: {device}, batch_size: {train_loader.batch_size}")

    # 遍历每一个epoch
    for epoch in range(num_epochs):
        # 设置学生模型为训练模式
        student_model.train()
        
        # 设置教师模型为评估模式（不更新权重）
        teacher_model.eval()
        
        # 记录当前epoch的总损失
        total_loss = 0
        
        # 记录训练预测和真实标签
        train_preds, train_labels = [], []
        
        # 记录epoch开始时间
        epoch_start_time = time.time()

        print(f"\n硬标签蒸馏训练 Hard Label Distillation Epoch {epoch + 1} / {num_epochs}...")
        
        # 遍历训练批次
        for batch in tqdm(train_loader, desc=f"Hard Label Distillation Epoch {epoch + 1} / {num_epochs}"):
            # 记录当前step开始时间
            step_start_time = time.time()
            
            # 获取输入数据
            input_ids, attention_mask, labels = batch
            
            # 将数据移到指定设备
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            
            # 梯度清零
            optimizer.zero_grad()

            # 教师模型预测（硬标签）
            with torch.no_grad():  # 不计算梯度，提高效率
                teacher_logits = teacher_model(input_ids, attention_mask)  # 教师模型输出
                teacher_preds = torch.argmax(teacher_logits, dim=1)  # 教师模型的硬标签预测

            # 学生模型预测
            student_logits = student_model(input_ids, attention_mask)  # 学生模型输出
            
            # 计算损失：学生模型预测与教师模型硬标签之间的交叉熵损失
            loss = criterion(student_logits, teacher_preds)
            
            # 反向传播
            loss.backward()
            
            # 梯度更新
            optimizer.step()

            # 累加损失
            total_loss += loss.item()
            
            # 记录预测结果
            preds = torch.argmax(student_logits, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            
            # 步数+1
            step += 1
            
            # 计算step耗时
            step_duration = time.time() - step_start_time

            # 每500步评估并保存指标曲线
            if step % 500 == 0:
                # 切换到评估模式
                student_model.eval()
                
                # 计算平均损失
                avg_loss = total_loss / (len(train_preds) / train_loader.batch_size)
                
                # 在验证集上评估模型
                report, f1score, accuracy, precision = evaluate(student_model, dev_loader)
                
                # 打印评估结果
                print(f"Step {step}, Epoch {epoch + 1}/{num_epochs}")
                print(f"Step Duration: {step_duration:.2f} seconds")
                print(f"Train Loss: {avg_loss:.4f}")
                print(f"Dev F1: {f1score:.4f}, Dev Accuracy: {accuracy:.4f}")
                print(f"Dev Precision: {precision:.4f}")
                print("Dev Classification Report:")
                print(report)

                # 累计历史指标
                train_loss_history.append(avg_loss)
                dev_f1_history.append(f1score)
                dev_accuracy_history.append(accuracy)
                dev_precision_history.append(precision)
                eval_steps.append(step)

                # 保存当前指标曲线
                plot_training_history(
                    steps=eval_steps,
                    loss=train_loss_history,
                    f1=dev_f1_history,
                    accuracy=dev_accuracy_history,
                    precision=dev_precision_history,
                    current_step=step
                )

                # 切换回训练模式
                student_model.train()
                
                # 保存最佳模型
                if f1score > best_dev_f1:
                    best_dev_f1 = f1score
                    torch.save(student_model.state_dict(), save_path)
                    print("模型保存！")

    # 返回训练好的学生模型
    return student_model


def plot_training_history(steps, loss, f1, accuracy, precision, current_step):
    """
    绘制并保存训练过程中的指标曲线
    
    参数：
        steps: 训练步数
        loss: 训练损失
        f1: 验证F1分数
        accuracy: 验证准确率
        precision: 验证精确率
        current_step: 当前步数
    """
    # 创建图形
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle('硬标签蒸馏训练过程指标变化', fontsize=16, fontweight='bold')

    # 绘制损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(steps, loss, 'b-', linewidth=2, label='训练损失')
    plt.title('训练损失曲线')
    plt.xlabel('训练步数')
    plt.ylabel('损失值')
    plt.legend()
    plt.grid(True)

    # 绘制F1分数曲线
    plt.subplot(2, 2, 2)
    plt.plot(steps, f1, 'g-', linewidth=2, label='验证集F1')
    plt.title('验证集F1分数曲线')
    plt.xlabel('训练步数')
    plt.ylabel('F1分数')
    plt.legend()
    plt.grid(True)

    # 绘制准确率曲线
    plt.subplot(2, 2, 3)
    plt.plot(steps, accuracy, 'r-', linewidth=2, label='验证集准确率')
    plt.title('验证集准确率曲线')
    plt.xlabel('训练步数')
    plt.ylabel('准确率')
    plt.legend()
    plt.grid(True)

    # 绘制精确率曲线
    plt.subplot(2, 2, 4)
    plt.plot(steps, precision, 'm-', linewidth=2, label='验证集精确率')
    plt.title('验证集精确率曲线')
    plt.xlabel('训练步数')
    plt.ylabel('精确率')
    plt.legend()
    plt.grid(True)

    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # 保存图片
    save_path = f"distillation_metrics/step_{current_step}.png"
    plt.savefig(save_path, dpi=300)  # 提高分辨率
    plt.close()
    
    print(f"当前指标曲线已保存至：{save_path}")