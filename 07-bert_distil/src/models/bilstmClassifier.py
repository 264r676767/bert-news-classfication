import torch
import torch.nn as nn
from configs.LSTMConfig import lstmConf
from configs.Config import Config
from dataloader.dataloader import DataLoaderCls

class BiLSTMClassifier(nn.Module):
    """
    BiLSTM + 全连接层的分类 模型，作为学生模型
    """
    def __init__(self,conf=lstmConf):
        super(BiLSTMClassifier,self).__init__()
        # bertConfig实例化
        bertConf = Config()
        # 获取词典大小
        vocab_size = bertConf.bert_config.vocab_size
        # embedding层(vocab_size,embed_size)
        self.embedding = nn.Embedding(vocab_size,conf.embed_size)
        # lstm层
        self.lstm = nn.LSTM(conf.embed_size,conf.hidden_size,conf.num_layers,bidirectional=True,batch_first=True,dropout=conf.dropout)
        # 隐藏层映射:映射到BERT隐藏状态维度(hidden_projection)
        self.hidden_projection = nn.Linear(conf.hidden_size * 2,bertConf.hidden_size)
        # 全连接层：映射到最终输出的类别
        self.fc = nn.Linear(conf.hidden_size * 2,conf.num_classes)
        # dropout
        self.dropout = nn.Dropout(conf.dropout)

    def forward(self,input_ids,attention_mask,return_hidden=False):
        """
        前向传播，仅在嵌入层使用attention_mask进行掩码处理
        参数：
            input_ids: 输入的token ID，形状为 [batch_size, seq_len]。
            attention_mask: 注意力掩码，形状为 [batch_size, seq_len]，1 表示有效 token，0 表示填充 token。
            return_hidden: 是否返回隐藏状态。
        返回：
            logits: 分类logits，形状为 [batch_size, num_classes]。
            hidden: 最后一时间步的隐藏状态（若 return_hidden=True），形状为 [batch_size, hidden_size*2]。
        """
        # 嵌入层 -> [batch_size,seq_len,embed_size]
        embed = self.embedding(input_ids)

        # 使用attention_mask 掩码填充token的嵌入 -> [batch_size, seq_len, 1]
        attention_masks = attention_mask.unsqueeze(-1)

        # 将填充 token 的嵌入置为 0
        embed = embed * attention_masks

        #LSTM层:# lstm_out,(hidde,c) -> [batch_size, seq_len, hidden_size*2]
        lstm_out,(hidden,_) = self.lstm(embed)

        # 取最后一时间步的隐藏状态（填充token已置0，无需再次处理） -> [batch_size, hidden_size*2]
        hidden = lstm_out[:,-1,:]

        # dropout和全连接层  [batch_size, hidden_size*2]
        hidden = self.dropout(hidden)
        # logits [batch_size, num_classes]
        logits = self.fc(hidden)

        # 如果return_hidden返回为True
        if return_hidden:
            # 映射到768
            projected_hidden = self.hidden_projection(hidden)
            return logits,projected_hidden
        return logits


