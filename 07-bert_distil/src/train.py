"""
模型蒸馏主训练文件
实现了三种蒸馏策略：
1. 硬标签蒸馏 (hard): 学生模型学习教师模型的预测结果
2. 软标签蒸馏 (soft): 学生模型学习教师模型的概率分布
3. 中间层蒸馏 (inter): 学生模型学习教师模型的中间层表示
"""

# 导入配置类
from configs.LSTMConfig import LSTMConfig  # 学生模型（BiLSTM）的配置
from configs.Config import Config  # 教师模型（BERT）的配置

# 导入必要的库
import torch  # PyTorch深度学习库
from tqdm import tqdm  # 进度条库
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score  # 评估指标

# 导入三种蒸馏策略的训练函数
from distills.hard_label_distillation import model_train as hard_train_model  # 硬标签蒸馏
from distills.soft_label_distillation import model_train as soft_train_model  # 软标签蒸馏
from distills.intermediate_layer_distillation import model_train as intermediate_train_model  # 中间层蒸馏

# 导入模型
from models.bert import BERT  # 教师模型：BERT
from models.bilstmClassifier import BiLSTMClassifier  # 学生模型：BiLSTM

# 导入数据加载器
from dataloader.dataloader import DataLoaderCls  # 数据加载器

# 导入其他工具
import os  # 文件系统操作
import time, datetime  # 时间操作
from utils import get_time_dif  # 时间差计算
from evals import evaluate  # 模型评估

# 获取当前日期，用于模型保存文件名
current_time = datetime.datetime.now().date().today().strftime("%Y%m%d")

# 初始化配置
lstmConf = LSTMConfig()  # 学生模型配置
bertConf = Config()  # 教师模型配置

# 打印LSTM配置信息
print(f'lstmConf:{vars(lstmConf)}')


def train(kd_type):
    """
    模型训练函数
    输入：
    kd_type: 蒸馏方式，取值有3个，"hard"表示硬标签蒸馏，"soft"表示软标签蒸馏，"inter"表示中间层蒸馏
    """
    # 获取设备（CPU或GPU）
    device = bertConf.device
    
    # 获取当前文件的目录，用于构建文件路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 加载教师模型（BERT）
    print("加载教师模型...")
    teacher_model = BERT(bertConf)  # 初始化BERT模型
    
    # 教师模型路径（从04-bert目录加载预训练好的BERT模型）
    teacher_model_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "model_saved_dic", "bert_toutiao_2.pt")
    
    # 加载教师模型权重（map_location="cpu"确保在CPU上也能加载）
    teacher_model.load_state_dict(torch.load(teacher_model_path, map_location="cpu"))
    
    # 将教师模型移到指定设备
    teacher_model = teacher_model.to(device)
    
    # 加载学生模型（BiLSTM）
    print("加载学生模型...")
    student_model = BiLSTMClassifier(lstmConf)  # 初始化BiLSTM模型
    
    # 学生模型路径（加载预训练的BiLSTM模型）
    student_model_path = os.path.join(current_dir, "saved_dic", "harddistill_model_20250619.pt")
    
    # 加载学生模型权重
    student_model.load_state_dict(torch.load(student_model_path))

    # 加载数据迭代器
    print("加载数据...")
    dataloader = DataLoaderCls(bertConf)  # 初始化数据加载器
    train_loader, test_loader, dev_loader = dataloader.build_dataloader()  # 构建训练、测试、验证数据加载器
    
    # 获取训练轮数
    num_epochs = lstmConf.num_epochs

    # 获取学习率
    learning_rate = lstmConf.learning_rate

    # 构建蒸馏模型保存路径
    distill_model_save_path = os.path.join(lstmConf.distill_model_save_dir, kd_type + "distill_model_" + current_time + '.pt')
    print(f'distill_model_save_path:{distill_model_save_path}')

    # 开始蒸馏训练
    print("开始蒸馏训练...")
    
    # 根据蒸馏类型选择不同的训练策略
    if kd_type == 'hard':
        # 硬标签蒸馏训练
        print("使用硬标签蒸馏策略")
        hard_train_model(teacher_model, student_model, train_loader, dev_loader, num_epochs, learning_rate, device, distill_model_save_path)
    
    elif kd_type == 'soft':
        # 软标签蒸馏训练
        print("使用软标签蒸馏策略")
        soft_train_model(teacher_model, student_model, train_loader, dev_loader, num_epochs, learning_rate, device, distill_model_save_path)
    
    elif kd_type == 'inter':
        # 中间层蒸馏训练
        print("使用中间层蒸馏策略")
        intermediate_train_model(teacher_model, student_model, train_loader, dev_loader, num_epochs, learning_rate, device, distill_model_save_path)
    
    else:
        # 蒸馏策略未实现
        print("蒸馏方式不在既定策略中，请重新确认蒸馏方式kd_type")
        return
    
    # 训练完成后，加载最佳学生模型权重
    print("加载最佳学生模型...")
    student_model.load_state_dict(torch.load(distill_model_save_path, map_location="cpu"))
    
    # 将学生模型移到指定设备
    student_model = student_model.to(device)
    
    # 在测试集上评估模型
    print("在测试集上评估模型...")
    report, f1score, accuracy, precision = evaluate(student_model, test_loader)
    
    # 打印测试结果
    print("Test Set Evaluation:")
    print(f"Test F1: {f1score:.4f}")
    print("Test Classification Report:")
    print(report)
    
    return

if __name__ == "__main__":
    # 记录开始时间
    start_time = time.time()
    
    # 选择蒸馏类型：hard, soft, inter
    kd_type = "hard"
    
    # 开始训练
    train(kd_type)

    # 打印训练完成时间
    print(f"Training complete in {get_time_dif(start_time)}")
