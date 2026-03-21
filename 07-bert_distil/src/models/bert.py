import sys
import os
sys.path.append(os.path.dirname(os.getcwd()))
print(sys.path)
import torch
import torch.nn as nn
import os
from transformers import BertModel
from configs.Config import Config
from dataloader.dataloader import DataLoaderCls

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

bert = BERT(conf)
if __name__ == '__main__':
    model = BERT()
    train_dataloader, test_dataloader, dev_dataloader = DataLoaderCls(configs).build_dataloader()
    for batch in train_dataloader:
        input_ids, attention_mask, labels = batch
        outputs, hidden = model(input_ids, attention_mask, return_hidden=True)
        print(outputs.shape, hidden.shape)
        breakpoint()