import torch
from transformers import BertTokenizer
from configs.LSTMConfig import LSTMConfig
from configs.Config import Config
import numpy as np
from models.bilstmClassifier import BiLSTMClassifier
import os
from models.bert import BERT

# 初始化配置
lstmConfig = LSTMConfig()
conf = Config()


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total:,}")
    print(f"可训练参数量: {trainable:,}")
    return total, trainable


if __name__ == '__main__':
    print(f'压缩前:bert')
    # 初始化模型
    model = BERT(conf)
    # 获取当前文件的目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 教师模型路径
    teacher_model_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "model_saved_dic", "bert_toutiao_2.pt")
    # 加载模型参数
    model.load_state_dict(torch.load(teacher_model_path), strict=False)
    print(f'压缩前:bert')
    total_before, trainable_before = count_parameters(model)


    print(f'\n压缩后:BiLSTM')
    # 初始化模型
    model = BiLSTMClassifier(lstmConfig)
    # 学生模型路径
    student_model_path = os.path.join(current_dir, "saved_dic", "harddistill_model_Bikistm.pt")
    # 加载模型参数
    model.load_state_dict(torch.load(student_model_path))
    total_after, trainable_after = count_parameters(model)

    # 计算参数量减少量和减少比例
    total_reduction = total_before - total_after
    total_reduction_percent = (total_reduction / total_before) * 100

    trainable_reduction = trainable_before - trainable_after
    trainable_reduction_percent = (trainable_reduction / trainable_before) * 100

    # 输出参数量对比结果
    print("\n===== 参数量对比 =====")
    print(f"总参数量减少: {total_reduction:,} (下降了{total_reduction_percent:.2f}%)！")
    print(f"可训练参数量减少: {trainable_reduction:,} (下降了{trainable_reduction_percent:.2f}%)！")

