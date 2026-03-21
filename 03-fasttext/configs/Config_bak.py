import os
class Config():
    def __init__(self):
        # 原始数据路径D:
        self.train_path = r"D:\course\nlp_classifier\TMF\05-code-edit\01-data\data\train.txt"
        self.test_path = r"D:\course\nlp_classifier\TMF\05-code-edit\01-data\data\test.txt"
        self.dev_path = r"D:\course\nlp_classifier\TMF\05-code-edit\01-data\data\dev.txt"

        # 模型保存路径
        self.ft_model_save_path = r"D:\course\nlp_classifier\TMF\05-code-edit\03-fasttext\save_models"

        # 样本类别问价
        self.class_path = r"D:\course\nlp_classifier\TMF\05-code-edit\01-data\data\class.txt"

        # 处理完的数据保存路径
        self.final_path = r"D:\course\nlp_classifier\TMF\05-code-edit\03-fasttext\final_data"

        # 文件保存路径
        # 字符文件
        self.ft_char_train_path = os.path.join(self.final_path,'train_ft_char_bak.txt')
        self.ft_char_test_path = os.path.join(self.final_path,'test_ft_char_bak.txt')
        self.ft_char_dev_path = os.path.join(self.final_path,'dev_ft_char_bak.txt')
        # 词文件
        self.ft_jieba_train_path = os.path.join(self.final_path,'train_ft_jieba_bak.txt')
        self.ft_jieba_test_path = os.path.join(self.final_path,'test_ft_jieba_bak.txt')
        self.ft_jieba_dev_path = os.path.join(self.final_path,'dev_ft_jieba_bak.txt')

if __name__=="__main__":
    conf = Config()
    print(conf.ft_model_save_path)