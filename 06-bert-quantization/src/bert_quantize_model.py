from models.bert import BERT
from configs.config import conf
import torch
from dataloader.dataloader import DataLoaderCls
from train import evaluate

if __name__ == "__main__":
    #数据迭代器
    print("加载数据")
    train_dataloader,test_dataloader,dev_dataloader = DataLoaderCls(conf).build_dataloader()

    # 加载模型
    model = BERT(conf)
    model.load_state_dict(torch.load(conf.model_path,map_location="cpu"),strict=False)
    #模型转换成验证模式
    model.eval()

    #量化bert模型
    quantized_model = torch.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
    #检查量化模型中各层的参数数据类型
    print(quantized_model)

    #测试量化后的模型
    report,f1score,accuracy,precision = evaluate(quantized_model,test_dataloader,conf)
    print("Test Classification Report:", report)
    print("Test F1:", f1score)
    print("Test Accuracy:", accuracy)
    print("Test Precision:", precision)

    #保存整个量化模型
    torch.save(quantized_model,conf.quantize_model_save_path)
    print(f"量化模型已保存，地址为：{conf.quantize_model_save_path}")

