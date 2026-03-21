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


def evaluate(model,data_loader,conf=conf):
    # 模型映射到设备上
    model.to(conf.device)
    # 模型改为验证模式
    model.eval()
    # 预测结果，预测标签初始化
    preds,true_label = [],[]
    # 关闭梯度运算
    with torch.no_grad():
        # 遍历数据
        for batch in tqdm(data_loader,desc="Evaluating..."):
            # 获取input_ids,attention_mask,labels
            input_ids,attention_mask,labels = batch
            # 映射到device上
            input_ids,attention_mask,labels = input_ids.to(conf.device),attention_mask.to(conf.device),labels.to(conf.device)
            # 计算logits
            logits = model(input_ids,attention_mask)
            # 获取概率最大的值
            pred = torch.argmax(logits,dim=1)
            # 将预测值加入到模型预测列表preds中
            preds.extend(pred.cpu().numpy())
            # 将标签加入到真值列表true_label中
            true_label.extend(labels.cpu().numpy())
        # 计算分类报告
        report = classification_report(true_label,preds,target_names=conf.class_list,output_dict=True,zero_division=1)
        # 计算f1
        f1score = f1_score(true_label,preds,average="macro",zero_division=1)
        # 计算准确率
        accuracy = accuracy_score(true_label,preds)
        # 计算precision
        precision = precision_score(true_label,preds,average="macro",zero_division=1)
    return report,f1score,accuracy,precision

if __name__=="__main__":

    # 使用验证集评估模型
    train_loader, test_loader, dev_loader = DataLoaderCls(conf).build_dataloader()
    print(f'train_loader:bert')
    # 初始化模型
    model = BERT(conf)
    # 模型参数就下载
    # model.load_state_dict(torch.load(conf.model_save_path,map_location=conf.device))
    model.load_state_dict(torch.load(r"E:\black-hourse\my_nlp_model\04-bert\src\model_saved_dic\bert20250630.pt"),strict=False)
    # 模型映射到device上
    model = model.to(conf.device)
    # 模型转为验证模型
    model.eval()
    # 开始训练模型
    dev_report, f1score, accuracy, precision = evaluate(model, dev_loader)
    print(f'dev f1:{f1score:.4f}')
    print(f"dev acc:{accuracy:.4f}")

    print(f'train_loader:my_bert')
    # 初始化模型
    model = BERT(conf)
    # 模型参数就下载
    # model.load_state_dict(torch.load(conf.model_save_path,map_location=conf.device))
    model.load_state_dict(torch.load(r"E:\black-hourse\my_nlp_model\04-bert\src\model_saved_dic\bert20250630.pt"),strict=False)
    # 模型映射到device上
    model = model.to(conf.device)
    # 模型转为验证模型
    model.eval()
    # 开始训练模型
    dev_report, f1score, accuracy, precision = evaluate(model, dev_loader)
    print(f'dev f1:{f1score:.4f}')
    print(f"dev acc:{accuracy:.4f}")