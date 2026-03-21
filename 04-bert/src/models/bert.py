import sys,os
print(sys.path)
sys.path.append(os.path.dirname(os.getcwd()))
print(sys.path)

import torch
import torch.nn as nn
import os
from transformers import BertModel
from config.Config import Config
conf = Config()

class BERT(nn.Module):
    def __init__(self, conf=conf):
        super(BERT, self).__init__()
        self.bert = BertModel.from_pretrained(conf.pretrain_bert_dir, config=conf.bert_config)
        self.dropout = nn.Dropout(0.2)
        self.linear = nn.Linear(768, 10)
        self.relu = nn.ReLU()

    def forward(self, input_id, mask):
        _, pooled_output = self.bert(input_ids= input_id, attention_mask=mask,return_dict=False)
        dropout_output = self.dropout(pooled_output)
        linear_output = self.linear(dropout_output)
        final_layer = self.relu(linear_output)
        return final_layer

