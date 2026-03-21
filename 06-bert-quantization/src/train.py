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
from configs.config import conf
from sklearn.metrics import classification_report,f1_score,accuracy_score,precision_score
from dataloader.dataloader import DataLoaderCls
from models.bert import BERT


def loss_fn(outputs, labels):
    """
    定义损失函数，使用交叉熵损失。
    """
    return nn.CrossEntropyLoss()(outputs, labels)


def train_model(model, train_loader, dev_loader,conf=conf):
    """
    模型训练函数。
    参数：
    - config: 配置信息对象。
    - model: 待训练的模型。
    - train_iter: 训练集的迭代器。
    - dev_iter: 验证集的迭代器。
    """

    # 初始化模型和优化器
    model = model.to(conf.device)
    optimizer = AdamW(model.parameters(), lr=conf.learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    # 初始化f1值
    best_dev_f1 = 0.0

    # 遍历每个轮次
    for epoch in range(conf.num_epochs):
        # 将模型设置为训练模型师
        model.train()
        total_batch = 0
        total_loss = 0
        train_preds,train_labels = [],[]
        # 遍历每个批次
        for batch in tqdm(train_loader,desc=f"Bert Classifier Training Epoch {epoch + 1} / {conf.num_epochs}..."):
            input_ids,attention_mask,labels = batch
            input_ids, attention_mask, labels = input_ids.to(conf.device), attention_mask.to(conf.device), labels.to(conf.device)

            # 梯度清零
            optimizer.zero_grad()
            # 模型前向传播
            logits = model(input_ids,attention_mask)
            # 计算损失
            loss = loss_fn(logits,labels)
            # 反向传播
            loss.backward()
            # 参数更新
            optimizer.step()

            # 计算总体损失
            total_loss += loss.item()
            # 获取预测值
            preds = torch.argmax(logits,dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

            optimizer.step()
            # 每100个batch输出在训练集和验证集上的效果
            if len(batch) % 500 == 0 or len(batch) != 0:
                print(f"Epoch {epoch + 1} / {conf.num_epochs}")
                print(f"Train Loss:{total_loss / len(train_loader):.4f}")
                report,f1score,accuracy,precision = evaluate(model,dev_loader)
                print(f'dev f1:{f1score:.4f}')
                print(f"dev acc:{accuracy:.4f}")

                # 若验证集损失更低，保存模型参数
                if f1score < best_dev_f1:
                    best_dev_f1 = f1score
                    torch.save(model.state_dict(), conf.save_path)
                    print("模型保存！")
                else:
                    improve = ""
               # 计算训练集指标
                train_report = classification_report(train_labels,train_preds,target_names=conf.class_list,output_dict=True)
                train_f1 = train_report["weighted avg"]["f1-score"]

                # 验证
                report,f1score,accuracy,precision = evaluate(model,dev_loader)
                print(f"Epoch {epoch + 1} / {conf.num_epochs}")
                print(f"Train Loss:{total_loss / len(train_loader):.4f},Train f1:{train_f1:.4f}")
                print("dev classification report:")
                print(report)

def evaluate(model,data_loader,conf=conf):
    model = model.to(conf.device)
    model.eval()
    preds,true_labels = [],[]
    with torch.no_grad():
        for batch in tqdm(data_loader,desc="Evaluating ..."):
            input_ids,attention_mask,labels = batch
            input_ids,attention_mask,labels = input_ids.to(conf.device),attention_mask.to(conf.device),labels.to(conf.device)
            logits = model(input_ids,attention_mask)
            batch_preds =torch.argmax(logits,dim=1)
            preds.extend(batch_preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
        # 计算分类报告
        report = classification_report(true_labels,preds,target_names=conf.class_list,output_dict=True,zero_division=1)
        f1score = f1_score(true_labels,preds,average="macro",zero_division=1)
        accuracy = accuracy_score(true_labels,preds)
        precision = precision_score(true_labels,preds,average="macro",zero_division=1)
    return report,f1score,accuracy,precision


if __name__=="__main__":
    # 加载数据
    train_loader,test_loader,dev_loader = DataLoaderCls(conf).build_dataloader()
    print(f'train_loader:{len(train_loader)}')
    # 初始化模型
    model = BERT(conf)
    # 训练和验证
    start_time = time.time()
    train_model(model,train_loader,dev_loader)
    print(f"Training completed in {get_time_dif(start_time)}")

    # 测试集评估
    test_report,f1score,accyracy,precision = evaluate(model,test_loader)
    print("Test Set Evaluation:")
    print(f"Test F1: {f1score:.4f}")
    print("Test Classification Report:")
    print(classification_report)