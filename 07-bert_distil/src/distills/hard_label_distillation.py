import torch
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import classification_report
from tqdm import tqdm
import sys, os
import matplotlib.pyplot as plt
import numpy as np
# 新增：用于检测系统已安装字体
from matplotlib.font_manager import findfont, FontProperties

sys.path.append(os.path.dirname(os.getcwd()))
from configs.LSTMConfig import LSTMConfig
from evals import evaluate
import time
import warnings

# 忽略警告信息
warnings.filterwarnings("ignore")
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
    """硬标签蒸馏训练函数（保持原有逻辑不变）"""
    teacher_model = teacher_model.to(device)
    student_model = student_model.to(device)

    optimizer = AdamW(student_model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_dev_f1 = 0.0

    step = 0
    patience = 1
    epochs_no_improve = 0

    # 记录训练历史
    train_loss_history = []
    dev_f1_history = []
    dev_accuracy_history = []
    dev_precision_history = []
    eval_steps = []

    print("训练参数 Training Parameters:")
    print(
        f"num_epochs: {num_epochs}, learning_rate: {learning_rate}, device: {device}, batch_size: {train_loader.batch_size}")

    for epoch in range(num_epochs):
        student_model.train()
        teacher_model.eval()
        total_loss = 0
        train_preds, train_labels = [], []
        epoch_start_time = time.time()

        print(f"\n硬标签蒸馏训练 Hard Label Distillation Epoch {epoch + 1} / {num_epochs}...")
        for batch in tqdm(train_loader, desc=f"Hard Label Distillation Epoch {epoch + 1} / {num_epochs}"):
            step_start_time = time.time()
            input_ids, attention_mask, labels = batch
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            optimizer.zero_grad()

            # 教师模型预测（硬标签）
            with torch.no_grad():
                teacher_logits = teacher_model(input_ids, attention_mask)
                teacher_preds = torch.argmax(teacher_logits, dim=1)

            # 学生模型预测
            student_logits = student_model(input_ids, attention_mask)
            loss = criterion(student_logits, teacher_preds)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(student_logits, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            step += 1
            step_duration = time.time() - step_start_time

            # 每500步评估并保存指标曲线
            if step % 500 == 0:
                student_model.eval()
                avg_loss = total_loss / (len(train_preds) / train_loader.batch_size)
                report, f1score, accuracy, precision = evaluate(student_model, dev_loader)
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

                student_model.train()
                if f1score > best_dev_f1:
                    best_dev_f1 = f1score
                    torch.save(student_model.state_dict(), save_path)
                    print("模型保存！")

    return student_model


def plot_training_history(steps, loss, f1, accuracy, precision, current_step):
    """绘制并保存指标曲线"""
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

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = f"distillation_metrics/step_{current_step}.png"
    plt.savefig(save_path, dpi=300)  # 提高分辨率
    plt.close()
    print(f"当前指标曲线已保存至：{save_path}")