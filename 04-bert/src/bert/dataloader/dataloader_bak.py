import sys,os
sys.path.append(os.path.dirname(os.getcwd()))
from config.Config import Config
from tqdm import tqdm
from dataset import TextDataset
from reader import load_raw_data
from torch.utils.data import DataLoader
import torch

conf = Config()
# DataLoaderCls定义
class DataLoaderCls():
    def __init__(self):
        self.conf=conf

    def collate_fn(self, batch):
        texts=[item[0] for item in batch]
        labels=[item[1] for item in batch]

        token_id=conf.tokenizer.batch_encode_plus(texts, add_special_tokens=True,
                                                  padding=True,return_attention_mask=True)

        input_id_list=token_id['input_ids']
        attention_mask_list=token_id['attention_mask']

        input_ids= torth.tensor(input_id_list)
        attention_mask=torch.tensor(attention_mask_list)
        labels=torch.tensor(labels)
        return input_ids,attention_mask,labels

    def build_dataloader(self):
        train=load_raw_data(self.conf.train_path)
        dev=load_raw_data(self.conf.dev_path)
        test=load_raw_data(self.conf.test_path)

        print(f'train_data:{len(train)}')

        trainset=TextDataset(train)
        devset=TextDataset(dev)
        testset=TextDataset(test)

        trainloader = DataLoader(trainset, batch_size=self.conf.batch_size, shuffle=False, collate_fn=self.collate_fn)
        testloader = DataLoader(testset, batch_size=self.conf.batch_size, collate_fn=self.collate_fn)
        devloader = DataLoader(devset, batch_size=self.conf.batch_size, collate_fn=self.collate_fn)
        return trainloader, testloader, devloader

