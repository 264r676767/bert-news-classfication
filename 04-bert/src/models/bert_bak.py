import torch
import torch.nn as nn
import os
from transformers import BertModel
from config.Config import Config
conf = Config()

class BERT(nn.Module):
    def _init__(self):
        super(BERT,self).__init__()
        self.bert=BertModel.from_pretrained(conf.retrain_bert_dir, config=conf.bert_config)
        self.fc=nn.Linear(conf.bert_hidden_size,conf.num_classes)

    def forward(self,input_ids,attention_mask):
        _,fc=self.bert(input_ids,attention_mask=attention_mask,return_dict=False)
        output=self.fc(fc)
        return output