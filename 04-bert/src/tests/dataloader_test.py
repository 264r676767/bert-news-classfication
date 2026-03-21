import os,sys
sys.path.append(os.path.dirname(os.getcwd())) # 获取上一级目录（当前路径）
from dataloader.dataloader import DataLoaderCls
from config.Config import configs


if __name__ == "__main__":
    # 构建 DataLoader
    train_dataloader, test_dataloader, dev_dataloader = DataLoaderCls(configs).build_dataloader()
    print(f'train_loader:{len(train_dataloader)}')
    print(f'test_dataloader:{len(test_dataloader)}')
    print(f'dev_dataloader:{len(dev_dataloader)}')
    # #遍历 DataLoader
    for batch in train_dataloader:
        input_ids, attention_mask, labels = batch
        print("input_ids=>", input_ids.tolist())
        print("labels=>", labels.tolist())
        print("attention_mask=>", attention_mask.tolist())
        break