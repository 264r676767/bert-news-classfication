# coding: UTF-8
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics
import time
from utils import get_time_dif

from torch.optim import AdamW
from tqdm import tqdm
from config.Config import Config
from sklearn.metrics import classification_report,f1_score,accuracy_score,precision_score
from dataloader.dataloader import DataLoaderCls
from models.bert import BERT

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
    # 模型参数就下载
    # model.load_state_dict(torch.load(conf.model_save_path,map_location=conf.device))
    model.load_state_dict(torch.load(r"E:\black-hourse\my_nlp_model\04-bert\src\model_saved_dic\bert_toutiao_2.pt"), strict=False)
    count_parameters(model)


