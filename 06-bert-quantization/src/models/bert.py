import torch
import torch.nn as nn
import os,sys
sys.path.append(os.path.dirname(os.getcwd()))
from transformers import BertModel
from configs.config import conf
print(vars(conf))
class BERT(nn.Module):
    def __init__(self, config=conf):
        super(BERT, self).__init__()
        # 预训练BERT模型
        self.bert = BertModel.from_pretrained(config.bert_path, config=config.bert_config)
        # 全连接层，用于文本分类
        self.fc = nn.Linear(config.hidden_size, config.num_classes)

    def forward(self, input_ids,attention_mask):
        # _是占位符，接收模型的所有输出，而 pooled 是池化的结果,将整个句子的信息压缩成一个固定长度的向量
        _, pooled = self.bert(input_ids, attention_mask=attention_mask, return_dict=False)
        # 模型输出，用于文本分类
        out = self.fc(pooled)
        return out

bert = BERT(conf)