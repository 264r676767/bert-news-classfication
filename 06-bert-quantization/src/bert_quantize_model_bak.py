from models.bert import BERT
from configs.config import conf
import torch
from dataloader.dataloader import DataLoaderCls
from train import evaluate

if __name__ == "__main__":
    #数据迭代器
    print("加载数据")


    # 加载模型

    #模型转换成验证模式


    #量化bert模型,只针对linear层

    #检查量化模型中各层的参数数据类型
    print(quantized_model)

    #测试量化后的模型

    print("Test Classification Report:", report)
    print("Test F1:", f1score)
    print("Test Accuracy:", accuracy)
    print("Test Precision:", precision)

    #保存整个量化模型

    print(f"量化模型已保存，地址为：{conf.quantize_model_save_path}")

