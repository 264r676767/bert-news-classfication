from configs.LSTMConfig import LSTMConfig
import torch
from tqdm import tqdm
from sklearn.metrics import classification_report,f1_score,accuracy_score,precision_score

lstmConf = LSTMConfig()
def evaluate(model,data_loader,conf=lstmConf):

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