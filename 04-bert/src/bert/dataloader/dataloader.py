import sys,os
print(sys.path)
sys.path.append(os.path.dirname(os.getcwd()))
print(sys.path)
from config.Config import Config
from tqdm import tqdm
from .dataset import TextDataset
from .reader import load_raw_data
from torch.utils.data import DataLoader
import torch

conf = Config()
# DataLoaderCls定义
class DataLoaderCls():
    # 初始化函数定义
    def __init__(self,conf=conf):
        self.conf = conf
    # collate_fn定义，传入batch参数
    def collate_fn(self,batch):
        # 提取文本和标签
        texts = [item[0] for item in batch]
        labels = [item[1] for item in batch]


        # 批量分词，自动添加 [CLS] 和 [SEP]
        token_ids = self.conf.tokenizer.batch_encode_plus(
            # 文本输入
            texts,
            max_length=50,
            truncation=True,
            # 自动添加 [CLS] 和 [SEP]
            add_special_tokens=True,
            # 先不padding，稍后统一处理
            padding=True,
            # 是否返回attention_mask
            return_attention_mask=True
        )


        # input_ids
        input_ids_list = token_ids["input_ids"]
        # attention_mask
        attention_masks = token_ids["attention_mask"]
        # 转为 Tensor
        input_ids = torch.tensor(input_ids_list)
        attention_mask = torch.tensor(attention_masks)
        labels = torch.tensor(labels)
        return input_ids,attention_mask,labels


    # dataloader函数定义
    def build_dataloader(self):
        """
        根据配置信息构建模型训练所需的数据集。
        参数：
        - config (object): 配置信息对象，包含有关数据集和模型的相关参数。
        返回：
        - train, dev, test (tuple): 包含三个元组，分别是训练集、验证集和测试集。
        """
        # 加载原始数据
        train = load_raw_data(self.conf.train_path)
        test = load_raw_data(self.conf.test_path)
        dev = load_raw_data(self.conf.dev_path)

        print(f'train_data:{len(train)}')
        # 创建dataset
        trainset = TextDataset(train)
        testset = TextDataset(test)
        devset = TextDataset(dev)
        print(f'train_dataset:{len(trainset)}')
        # 创建DataLoader
        trainloader = DataLoader(trainset,batch_size=self.conf.batch_size,shuffle=False,collate_fn=self.collate_fn)
        testloader = DataLoader(testset,batch_size=self.conf.batch_size,collate_fn=self.collate_fn)
        devloader = DataLoader(devset,batch_size=self.conf.batch_size,collate_fn=self.collate_fn)
        return trainloader,testloader,devloader
