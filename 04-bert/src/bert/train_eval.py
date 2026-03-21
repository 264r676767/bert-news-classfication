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
def train_model(model, train_loader, dev_loader,conf=conf):
    """
    模型训练函数。
    参数：
    - config: 配置信息对象。
    - model: 待训练的模型。
    - train_iter: 训练集的迭代器。
    - dev_iter: 验证集的迭代器。
    """
    print(f'device:{conf.device}')
    # 模型映射到设备上
    model = model.to(conf.device)
    # 初始化优化器
    optimizer = AdamW(model.parameters(),lr=conf.learning_rate)
    # 初始化损失函数
    loss_fn = nn.CrossEntropyLoss()

    # 初始化f1值
    best_dev_f1 = 0

    # 遍历每个轮次
    for epoch in range(conf.num_epochs):
        # 将模型设置为训练模式
        model.train()
        # 总体损失
        total_loss = 0
        # 训练预测概率值，训练预测标签
        train_preds,train_labels = [],[]
        # 遍历每个批次
        for i,batch in enumerate(tqdm(train_loader,desc=f"Bert classifier training epoch:{epoch + 1} / {conf.num_epochs}")):
            # 获取input_ids,attention_mask,labels
            input_ids,attention_mask,labels = batch
            # 将input_ids,attention_mask,labels映射到设备上
            input_ids,attention_mask,labels = input_ids.to(conf.device),attention_mask.to(conf.device),labels.to(conf.device)

            # 模型前向传播
            logits = model(input_ids,attention_mask)
            # 梯度清零
            optimizer.zero_grad()
            # 计算损失
            loss = loss_fn(logits,labels)
            # 反向传播
            loss.backward()
            # 参数更新
            optimizer.step()

            # 计算总体损失
            total_loss += loss.item()
            # 获取预测值
            train_pred = torch.argmax(logits,dim=1)
            # 更新train_preds,train_labels
            train_preds.extend(train_pred.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

            # optimizer.step()
            # 每100个batch输出在训练集和验证集上的效果
            if (i + 1) % 500 == 0 or i == 0:
                # 计算训练集指标report
                train_report = classification_report(train_labels,train_preds,
                                                     target_names=conf.class_list,output_dict=True)
                # 获取train_f1
                train_f1 = train_report['weighted avg']["f1-score"]
                # 计算验证集指标
                print(f"Epoch {epoch + 1} / {conf.num_epochs}")
                print(f"Train Loss:{total_loss / len(train_loader):.4f},train_f1:{train_f1:.4f}")
                # 使用验证集评估模型
                dev_report,f1score,accuracy,precision = evaluate(model,dev_loader)
                print(f'dev f1:{f1score:.4f}')
                print(f"dev acc:{accuracy:.4f}")

                # 若验证集f1更低，保存模型参数
                if f1score > best_dev_f1:
                    # 更新best_dev_f1
                    best_dev_f1 = f1score
                    #模型保存
                    torch.save(model.state_dict(),conf.model_save_path)
                    print("模型保存！")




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
    # 加载数据
    train_loader,test_loader,dev_loader = DataLoaderCls(conf).build_dataloader()
    print(f'train_loader:{len(train_loader)}')
    # 初始化模型
    model = BERT(conf)
    # 训练和验证
    # 训练开始时间
    start_time = time.time()
    # 开始训练模型
    train_model(model,train_loader,dev_loader,conf)
    print(f"Training completed in {get_time_dif(start_time)}")

    # 测试集评估
    report, f1score, accuracy, precision = evaluate(model,dev_loader,conf)
    print("Test Set Evaluation:")
    print(f"Test F1: {f1score:.4f}")
    print("Test Classification Report:")
    print(report)