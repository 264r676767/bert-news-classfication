from torch.utils.data import Dataset
# 类定义
class TextDataset(Dataset):
    # 初始化函数（__init__），把data传入进去
    def __init__(self,data):
        self.data = data

    # 数据量获取(__len__)
    def __len__(self):
        return len(self.data)

    # 数据定义（__getitem__）,按照索引获取
    def __getitem__(self, idx):
        x = self.data[idx][0]
        y = self.data[idx][1]
        return x,y
