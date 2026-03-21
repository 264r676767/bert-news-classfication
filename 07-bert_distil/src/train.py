from configs.LSTMConfig import LSTMConfig
from configs.Config import Config
import torch
from tqdm import tqdm
from sklearn.metrics import classification_report,f1_score,accuracy_score,precision_score
from distills.hard_label_distillation import model_train as hard_train_model
from distills.soft_label_distillation import model_train as soft_train_model
from distills.intermediate_layer_distillation import model_train as intermediate_train_model
from models.bert import BERT
from models.bilstmClassifier import BiLSTMClassifier
from dataloader.dataloader import DataLoaderCls
import os
import time,datetime
from utils import get_time_dif
from evals import evaluate

current_time = datetime.datetime.now().date().today().strftime("%Y%m%d")
lstmConf = LSTMConfig()
bertConf = Config()

print(f'lstmConf:{vars(lstmConf)}')


def train(kd_type):
    """
    模型训练
    输入：
    kd_type:蒸馏方式，取值有3个，“hard"表示硬标签蒸馏，”soft“表示软标签蒸馏，”inter“表示中间层蒸馏
    """
    # 获取device
    device = bertConf.device
    # 获取当前文件的目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 加载教师模型
    teacher_model = BERT(bertConf)
    # 教师模型路径
    teacher_model_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "model_saved_dic", "bert_toutiao_2.pt")
    teacher_model.load_state_dict(torch.load(teacher_model_path, map_location="cpu"))
    teacher_model = teacher_model.to(device)
    # 加载学生模型
    student_model = BiLSTMClassifier(lstmConf)
    # 学生模型路径
    student_model_path = os.path.join(current_dir, "saved_dic", "harddistill_model_20250619.pt")
    student_model.load_state_dict(torch.load(student_model_path))

    # 加载数据迭代器
    dataloader = DataLoaderCls(bertConf)
    train_loader,test_loader,dev_loader = dataloader.build_dataloader()
    # 获取epochs
    num_epochs = lstmConf.num_epochs

    # 获取学习率
    learning_rate = lstmConf.learning_rate

    # 蒸馏模型保存完整路径
    distill_model_save_path = os.path.join(lstmConf.distill_model_save_dir,kd_type + "distill_model_" + current_time + '.pt')
    print(f'distill_model_save_path:{distill_model_save_path}')

    # 开始蒸馏
    # 硬标签
    if kd_type == 'hard':
        # 硬标签蒸馏训练
        hard_train_model(teacher_model,student_model,train_loader,dev_loader,num_epochs,learning_rate,device,distill_model_save_path)
    # 软标签
    elif kd_type == 'soft':
        # 软标签蒸馏训练
        soft_train_model(teacher_model,student_model,train_loader,dev_loader,num_epochs,learning_rate,device,distill_model_save_path)
    # 中间层
    elif kd_type == 'inter':
        print(f'中间层蒸馏训练')
        # 中间层蒸馏训练
        intermediate_train_model(teacher_model,student_model,train_loader,dev_loader,num_epochs,learning_rate,device,distill_model_save_path)
    # 蒸馏策略未实现
    else:
        print("蒸馏方式不在既定策略中，请重新确认蒸馏方式kd_type")
        return
    # 加载学生模型权重
    student_model.load_state_dict(torch.load(distill_model_save_path,map_location="cpu"))
    # 学生模型映射到设备上
    student_model = student_model.to(device)
    # 测试集评估模型
    report, f1score, accuracy, precision = evaluate(student_model,test_loader)
    print("Test Set Evaluation:")
    print(f"Test F1: {f1score:.4f}")
    print("Test Classification Report:")
    print(report)
    return

if __name__ == "__main__":
    start_time = time.time()
    # 蒸馏类型：hard,soft,inter
    kd_type = "hard"
    train(kd_type)

    print(f"Training complete in {get_time_dif(start_time)}")
