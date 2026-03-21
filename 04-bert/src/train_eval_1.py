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
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score
from dataloader.dataloader import DataLoaderCls
from models.bert import BERT
import matplotlib.pyplot as plt

conf = Config()

def train_model(model, train_loader, dev_loader, conf=conf):
    print(f'device:{conf.device}')
    model = model.to(conf.device)
    optimizer = AdamW(model.parameters(), lr=conf.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    best_dev_f1 = 0

    # 初始化统计数据
    loss_list = []
    acc_list = []
    f1_list = []
    precision_list = []
    eval_steps = []
    step_count = 0

    plt.ion()  # 打开交互模式

    for epoch in range(conf.num_epochs):
        model.train()
        total_loss = 0
        train_preds, train_labels = [], []

        for i, batch in enumerate(tqdm(train_loader, desc=f"Bert classifier training epoch:{epoch + 1} / {conf.num_epochs}")):
            input_ids, attention_mask, labels = batch
            input_ids, attention_mask, labels = input_ids.to(conf.device), attention_mask.to(conf.device), labels.to(conf.device)

            logits = model(input_ids, attention_mask)
            optimizer.zero_grad()
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            train_pred = torch.argmax(logits, dim=1)
            train_preds.extend(train_pred.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

            if (i + 1) % 500 == 0 or i == 0:
                train_report = classification_report(
                    train_labels, train_preds,
                    labels=list(range(len(conf.class_list))),
                    target_names=conf.class_list,
                    output_dict=True,
                    zero_division=1
                )
                train_f1 = train_report['weighted avg']['f1-score']

                print(f"Epoch {epoch + 1} / {conf.num_epochs}")
                print(f"Train Loss:{total_loss / len(train_loader):.4f}, train_f1:{train_f1:.4f}")

                dev_report, f1score, accuracy, precision = evaluate(model, dev_loader)
                print(f'dev f1:{f1score:.4f}')
                print(f"dev acc:{accuracy:.4f}")

                if f1score > best_dev_f1:
                    best_dev_f1 = f1score
                    torch.save(model.state_dict(), conf.model_save_path)
                    print("模型保存！")

                # 更新数据
                loss_list.append(total_loss / len(train_loader))
                acc_list.append(accuracy)
                f1_list.append(f1score)
                precision_list.append(precision)
                eval_steps.append(step_count)
                step_count += 1

                # Loss 图
                plt.figure()
                plt.plot(eval_steps, loss_list, marker='o', label=f"Current: {loss_list[-1]:.4f}")
                plt.title("Loss vs Training Step")
                plt.xlabel("Evaluation Step")
                plt.ylabel("Loss")
                plt.legend(loc="best")  # 添加图例
                plt.tight_layout()
                plt.savefig("reasults/loss_curve.png")
                plt.close()

                # Accuracy 图
                plt.figure()
                plt.plot(eval_steps, acc_list, marker='o', color='orange', label=f"Current: {acc_list[-1]:.4f}")
                plt.title("Accuracy vs Training Step")
                plt.xlabel("Evaluation Step")
                plt.ylabel("Accuracy")
                plt.legend(loc="best")
                plt.tight_layout()
                plt.savefig("reasults/accuracy_curve.png")
                plt.close()

                # F1 图
                plt.figure()
                plt.plot(eval_steps, f1_list, marker='o', color='green', label=f"Current: {f1_list[-1]:.4f}")
                plt.title("F1 Score vs Training Step")
                plt.xlabel("Evaluation Step")
                plt.ylabel("F1 Score")
                plt.legend(loc="best")
                plt.tight_layout()
                plt.savefig("reasults/f1_curve.png")
                plt.close()

                # Precision 图
                plt.figure()
                plt.plot(eval_steps, precision_list, marker='o', color='red',
                         label=f"Current: {precision_list[-1]:.4f}")
                plt.title("Precision vs Training Step")
                plt.xlabel("Evaluation Step")
                plt.ylabel("Precision")
                plt.legend(loc="best")
                plt.tight_layout()
                plt.savefig("reasults/precision_curve.png")
                plt.close()


def evaluate(model, data_loader, conf=conf):
    model.to(conf.device)
    model.eval()
    preds, true_label = [], []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating..."):
            input_ids, attention_mask, labels = batch
            input_ids, attention_mask, labels = input_ids.to(conf.device), attention_mask.to(conf.device), labels.to(conf.device)
            logits = model(input_ids, attention_mask)
            pred = torch.argmax(logits, dim=1)
            preds.extend(pred.cpu().numpy())
            true_label.extend(labels.cpu().numpy())

        report = classification_report(
            true_label, preds,
            labels=list(range(len(conf.class_list))),
            target_names=conf.class_list,
            output_dict=True,
            zero_division=1
        )
        f1score = f1_score(true_label, preds, average="macro", zero_division=1)
        accuracy = accuracy_score(true_label, preds)
        precision = precision_score(true_label, preds, average="macro", zero_division=1)

    return report, f1score, accuracy, precision


if __name__ == "__main__":
    train_loader, test_loader, dev_loader = DataLoaderCls(conf).build_dataloader()
    print(f'train_loader:{len(train_loader)}')
    model = BERT(conf)
    start_time = time.time()
    train_model(model, train_loader, dev_loader, conf)
    print(f"Training completed in {get_time_dif(start_time)}")

    report, f1score, accuracy, precision = evaluate(model, dev_loader, conf)
    print("Test Set Evaluation:")
    print(f"Test F1: {f1score:.4f}")
    print("Test Classification Report:")
    print(report)