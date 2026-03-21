import torch
import numpy as np
from configs.config import Config
from models.bert import BERT

conf=Config()
# 定义一些特殊的符号和类别映射
id_to_name = {0: 'finance', 1: 'realty', 2: 'stocks', 3: 'education', 4: 'science',
              5: 'society', 6: 'politics', 7: 'sports', 8: 'game', 9: 'entertainment'}

def model_predict(texts):
    # 获取当前文件的目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 模型文件路径
    model_path = os.path.join(current_dir, "models_quantize", "bert20250628_quantized.pt")
    
    model = BERT(conf)
    model = model.to(conf.device)
    model = torch.load(model_path, map_location="cpu")
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.deterministic = True
    # 确保输入texts为列表
    if isinstance(texts,str):
        texts = [texts]
    # res = inferencece(model,configs,text)
    # 初始化分词器
    tokenizer = conf.tokenizer
    # 处理文本
    input_ids_list = []
    attention_mask_list = []

    # 遍历输入列表
    for text in texts:
        # 检查输入是否为空
        if not text.strip():
            print("文本为空")
            break

        # 分词并编码,添加[CLS]和[SEP]
        encoded = tokenizer.encode_plus(
            text,
            add_special_tokens=True, #自动添加[CLS]和[SEP]
            max_length=512,#BERT最大序列长度
            truncation=True, #截断超长文本
            return_attention_mask=True,#返回attention_mask
            return_tensors="pt" # 返回pytorch张量
        )
        input_ids_list.append(encoded['input_ids'])
        attention_mask_list.append(encoded['attention_mask'])

    #如果没有有效输入，返回空结果
    if not input_ids_list:
        print("没有有效的输入")
        return []
    #合并为批次张量
    input_ids = torch.cat(input_ids_list,dim=0).to(conf.device)
    attention_mask = torch.cat(attention_mask_list,dim=0).to(conf.device)

    #模型推理
    with torch.no_grad():
        logits = model(input_ids,attention_mask) #[batch_size,num_classes]
        probs = torch.softmax(logits,dim=-1) #转换为概率
        preds = torch.argmax(probs,dim=-1) #预测类别为索引

    # 整理结果
    results = []
    for i,(pred,prob) in enumerate(zip(preds,probs)):
        class_idx = pred.item()
        class_name = conf.class_list[class_idx] # 预测到类别名称
        class_prob = prob[class_idx].item() # 预测类别的概率
        results.append({
            'text':texts[i],
            'class_index':class_idx,
            'class_name':class_name,
            'probability':class_prob
        })
    return results

if __name__ == '__main__':
    # 待分析的文本
    input_text = '体验2D巅峰 倚天屠龙记十大创新概览'
    result = model_predict(input_text)
    print(result)