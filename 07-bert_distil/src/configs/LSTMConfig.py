import torch
import os
class LSTMConfig(object):
    def __init__(self):
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # 嵌入维度 128
        self.embed_size = 128
        # LSTM隐藏状态维度 256
        self.hidden_size = 256
        # LSTM层数 2
        self.num_layers = 2
        # 训练集路径
        self.data_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "data")
        # 训练集路径
        self.train_path = os.path.join(self.data_path,"train_toutiao_p.txt")
        # 测试集路径
        self.test_path = os.path.join(self.data_path,'test_toutiao_p.txt')
        # 验证集路径
        self.dev_path = os.path.join(self.data_path,'dev_toutiao_p.txt')
        # 类别文件
        self.class_path = os.path.join(self.data_path,'class_toutiao_p.txt')
        # 获取类别保存到class_list中
        self.class_list = []
        with open(self.class_path,'r',encoding='utf-8') as f:
            for line in f:
                self.class_list.append(line.strip())
        # 类别数
        self.num_classes = len(self.class_list)
        # dropout=0.3
        self.dropout = 0.3
        # 蒸馏模型保存路径dir
        self.distill_model_save_dir = os.path.join(current_dir, "saved_dic")
        # epochs值
        self.num_epochs = 100
        # 学习率
        self.learning_rate = 5e-5
        # 硬件设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

lstmConf = LSTMConfig()
if __name__ == "__main__":
    conf = LSTMConfig()
    print(conf.hidden_size)
    print(conf.device)

# 18155166734