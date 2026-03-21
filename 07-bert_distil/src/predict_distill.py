import torch
from transformers import BertTokenizer
from configs.LSTMConfig import LSTMConfig
from configs.Config import Config
import numpy as np
from models.bilstmClassifier import BiLSTMClassifier
import os

# 初始化配置
lstmConfig = LSTMConfig()
bertConf = Config()


conf = Config()

def model_predict(texts):
    # 获取当前文件的目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 模型初始化
    model = BiLSTMClassifier(lstmConfig)
    # 模型文件路径
    model_path = os.path.join(current_dir, "saved_dic", "harddistill_model_Bikistm.pt")
    # 加载模型参数
    model.load_state_dict(torch.load(model_path))

    # 模型映射到device上
    model = model.to(conf.device)
    # 模型转为验证模型
    model.eval()

    # 确保输入texts为列表
    if isinstance(texts,str):
        texts = [texts]
    # 初始化分词器
    tokenizer = conf.tokenizer
    # 处理文本初始化：input_ids_list,attention_mask_list
    input_ids_list = []
    attention_mask_list = []

    # 遍历输入列表
    for text in texts:
        # 检查输入是否为空,如果为空，结束循环
        if not text:
            print("输入为空")
            break

        # 分词并编码,添加[CLS]和[SEP]
        encoded = tokenizer.encode_plus(
            text,
            # 自动添加[CLS]和[SEP],add_specion_tokens
            add_special_tokens=True,
            # BERT最大序列长度 512
            max_sequence=512,
            # 是否截断超长文本truncation
            truncation=True,
            # 是否返回attention_mask
            return_attention_mask=True,
            # 返回pytorch张量
            return_tensors="pt"
        )

        # 将文本添加到input_ids_list,attention_mask_list中
        input_ids_list.append(encoded['input_ids'])
        attention_mask_list.append(encoded['attention_mask'])

    #如果没有有效输入，返回空结果
    if not attention_mask_list:
        print("没有有效输入")
        return []
    #合并为批次张量
    input_ids = torch.cat(input_ids_list,dim=0)
    attention_mask = torch.cat(attention_mask_list,dim=0)
    input_ids = input_ids.to(conf.device)
    attention_mask = attention_mask.to(conf.device)

    #关闭梯度运算
    with torch.no_grad():
        # 模型推理，[batch_size,num_classes]
        logits = model(input_ids,attention_mask)
        # 转换为概率
        probs = torch.softmax(logits,dim=-1)
        # 预测类别为索引
        preds = torch.argmax(probs,dim=-1)


    # 整理结果
    results = []
    # 遍历zip(preds,probs)
    for i,(pred,prob) in enumerate(zip(preds,probs)):
        # 获取预测id
        class_idx = pred.item()
        # 预测到类别名称
        class_name = conf.class_list[class_idx]
        # 预测类别的概率
        class_prob = prob[class_idx].item()
        # 将预测结果整理到results中
        results.append({
            "text":texts[i],
            "class_index":class_idx,
            "class_name":class_name,
            "prob":class_prob,
        })
    return results

if __name__ == '__main__':
    # 待分析的文本
    while(1):
        input_text = str(input("请输入文本(输入#结束):"))
        if input_text=='#':
            break
        result = model_predict(input_text)
        print(result)