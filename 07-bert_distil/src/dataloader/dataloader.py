import sys
import os
sys.path.append(os.path.dirname(os.getcwd()))
from configs.Config import Config
from tqdm import tqdm
from .dataset import TextDataset
from .reader import load_raw_data
from torch.utils.data import DataLoader
import torch
configs = Config()
class DataLoaderCls():
    def __init__(self,conf=configs):
        self.conf = conf

    def collate_fn(self,batch):
        # 提取文本和标签
        texts = [item[0] for item in batch]
        labels = [item[1] for item in batch]

        # 批量分词，自动添加 [CLS] 和 [SEP]
        text_tokens = self.conf.tokenizer.batch_encode_plus(
            texts,
            max_length=50,
            truncation=True,
            add_special_tokens=True,  # 自动添加 [CLS] 和 [SEP]
            padding=True,  # 先不padding，稍后统一处理
            return_attention_mask=True,
        )
        token_ids_list = text_tokens["input_ids"]
        token_attention_mask_list = text_tokens["attention_mask"]
        # 转为 Tensor 并移到设备
        input_ids = torch.tensor(token_ids_list)
        attention_mask = torch.tensor(token_attention_mask_list)
        labels = torch.tensor(labels)
        return input_ids, attention_mask, labels

    def build_dataloader(self,train_path=None,test_path=None,dev_path=None,conf=None):
        """
        根据配置信息构建模型训练所需的数据集。
        参数：
        - config (object): 配置信息对象，包含有关数据集和模型的相关参数。
        返回：
        - train, dev, test (tuple): 包含三个元组，分别是训练集、验证集和测试集。
        """
        # 加载原始数据
        if train_path is None:
            train_path = self.conf.train_path
        if test_path is None:
            test_path = self.conf.test_path
        if dev_path is None:
            dev_path = self.conf.dev_path
        if conf is None:
            conf = self.conf

        train_data = load_raw_data((train_path))
        test_data = load_raw_data((test_path))
        dev_data = load_raw_data((dev_path))
        # print(f'train_data:{len(train_data)}')
        # 创建dataset
        train_dataset = TextDataset(train_data)
        dev_dataset = TextDataset(test_data)
        test_dataset = TextDataset(dev_data)
        # print(f'train_dataset:{len(train_dataset)}')
        # 创建DataLoader
        train_dataloader = DataLoader(train_dataset,batch_size=conf.batch_size,shuffle=True,collate_fn=self.collate_fn)
        test_dataloader = DataLoader(test_dataset, batch_size=conf.batch_size, shuffle=True,collate_fn=self.collate_fn)
        dev_dataloader = DataLoader(dev_dataset, batch_size=conf.batch_size, shuffle=True,collate_fn=self.collate_fn)
        return train_dataloader, test_dataloader, dev_dataloader