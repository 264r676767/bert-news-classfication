import os
class Config():
    def __init__(self):
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # 原始数据路径
        self.raw_data_root_path = os.path.join(current_dir, "data", "data")
        self.train_path = os.path.join(self.raw_data_root_path, "train_toutiao_p.txt")
        self.test_path = os.path.join(self.raw_data_root_path, "test_toutiao_p.txt")
        self.dev_path = os.path.join(self.raw_data_root_path, "dev_toutiao_p.txt")
        self.class_path = os.path.join(self.raw_data_root_path, "class_toutiao_p.txt")
        # 模型保存路径
        self.ft_model_save_path = os.path.join(current_dir, "save_models")

        # 样本类别问价


        # 处理完的数据保存路径
        self.final_data = os.path.join(current_dir, "final_data")

        # 字符文件
        self.train_ft_char_path = os.path.join(self.final_data,"train_toutiao_char_bak.txt")
        self.test_ft_char_path = os.path.join(self.final_data,"test_toutiao_char_bak.txt")
        self.dev_ft_char_path = os.path.join(self.final_data,"dev_toutiao_char_bak.txt")
        # 词文件
        self.train_ft_jieba_path = os.path.join(self.final_data, "train_toutiao_jieba_bak.txt")
        self.test_ft_jieba_path = os.path.join(self.final_data, "test_toutiao_jieba_bak.txt")
        self.dev_ft_jieba_path = os.path.join(self.final_data, "dev_toutiao_jieba_bak.txt")

if __name__=="__main__":
    conf = Config()
    print(conf.ft_model_save_path)