import os
from transformers import BertModel, BertTokenizer,BertConfig
import torch
import datetime
current_time = datetime.datetime.now().date().today().strftime("%Y%m%d")

class Config(object):
    def __init__(self):
        """
        配置类，包含模型和训练所需的各种参数。
        """
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # 模型名称
        self.model_name = "bert"
        # 数据路径
        self.data_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "data")
        # 训练集
        self.train_path = os.path.join(self.data_path,"train_toutiao_p.txt")
        # 测试集
        self.test_path = os.path.join(self.data_path,'test_toutiao_p.txt')
        # 验证集
        self.dev_path = os.path.join(self.data_path,'dev_toutiao_p.txt')
        # 类别文件
        self.class_path = os.path.join(self.data_path,'class_toutiao_p.txt')
        # 类别名称
        self.class_list = []
        with open(self.class_path,'r',encoding='utf-8') as f:
            for line in f:
                self.class_list.append(line.strip())
        # 模型保存路径
        self.model_save_dir = os.path.join(current_dir, "saved_dic")
        # 如果路径不存在，构造路径
        if not os.path.exists(self.model_save_dir):
            os.mkdir(self.model_save_dir)
        # 模型保存
        self.model_save_path = os.path.join(self.model_save_dir,self.model_name + current_time + ".pt")

        # 训练设备，如果GPU可用，则为cuda，否则为cpu
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 类别数
        self.num_classes = len(self.class_list)
        # epoch数
        self.num_epochs = 15
        # mini-batch大小
        self.batch_size = 128
        # 每句话处理成的长度(短填长切)
        self.padding_size = 50
        # 学习率
        self.learning_rate = 5e-5
        # 预训练BERT模型的路径
        self.pretrain_bert_dir = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "bert-base-chinese")
        # BERT模型的分词器
        self.tokenizer = BertTokenizer.from_pretrained(self.pretrain_bert_dir)
        # BERT模型的配置文件
        self.bert_config = BertConfig.from_pretrained(os.path.join(self.pretrain_bert_dir,"config.json"))
        # BERT模型的隐藏层大小
        self.hidden_size = 768



if __name__ == "__main__":
    conf = Config()
    print(conf.bert_config)
    input_size = conf.tokenizer.convert_tokens_to_ids((["你","好","中国"]))
    print(input_size)
