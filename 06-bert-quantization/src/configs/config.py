import os
import datetime
from transformers import BertModel,BertTokenizer,BertConfig
current_date = datetime.datetime.now().strftime("%Y%m%d")

class Config():
    def __init__(self):
        """
        配置类，包含模型和训练所需的各种参数
        """
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # 模型名称
        self.model_name = "bert"
        # 数据根路径
        self.data_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "data")
        # 训练集路径
        self.train_path = os.path.join(self.data_path,"train.txt")
        # 测试集路径
        self.test_path = os.path.join(self.data_path,'test.txt')
        # 验证集路径
        self.dev_path = os.path.join(self.data_path,'dev.txt')
        # 类别名单
        self.class_list = [x.strip() for x in open(os.path.join(self.data_path,'class.txt')).readlines()]
        # 模型训练结果保存路径
        self.q_model_save_path = os.path.join(current_dir, "models_quantize")

        # 微调好的模型
        self.finetune_model_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "model_saved_dic", "bert20250627.pt")
        # 量化模型结果保存路径
        self.quantize_model_save_path = os.path.join(self.q_model_save_path,self.model_name+current_date+"_quantized.pt")

        # 模型量化的时候，放开下一行代码，在CPU运行
        self.device = "cpu"
        # 类别数
        self.num_classes = len(self.class_list)
        # epoch数
        self.num_epochs = 2
        # mini-batch大小
        self.batch_size=64
        # 每句话处理成的长度（短填长切）
        self.pad_size = 32
        #学习率
        self.learning_rate = 5e-5
        # 预训练模型路径
        self.bert_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "bert-base-chinese")
        self.model_path = os.path.join(os.path.dirname(current_dir), "04-bert", "src", "model_saved_dic", "bert.pt")
        # Bert模型
        self.bert_model = BertModel.from_pretrained(self.bert_path)
        # 分词器
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        # bert模型配置
        self.bert_config = BertConfig.from_pretrained(self.bert_path)
        #隐藏层大小
        self.hidden_size = 768

conf = Config()
if __name__ == "__main__":
    conf = Config()
    print(conf.bert_config)
    input_size = conf.tokenizer.convert_tokens_to_ids((["你","好","中国"]))
    print(input_size)