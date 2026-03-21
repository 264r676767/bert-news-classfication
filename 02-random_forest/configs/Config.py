import os

class Config():
    def __init__(self):
        # 获取当前文件的目录
        current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # 原始数据路径
        self.raw_data_root_path = os.path.join(os.path.dirname(current_dir), "01-data", "data")
        self.train_datapath = os.path.join(self.raw_data_root_path, "train.txt")
        self.test_datapath = os.path.join(self.raw_data_root_path, "test.txt")
        self.dev_datapath = os.path.join(self.raw_data_root_path, "dev.txt")
        self.class_datapath = os.path.join(self.raw_data_root_path, "class.txt")
        # 停用词路径
        self.stopwords_path = os.path.join(self.raw_data_root_path, "stopwords.txt")
        # 处理后的数据路径
        self.processed_data_root_path = os.path.join(current_dir, "processed_data")
        self.process_train_path = os.path.join(self.processed_data_root_path, "train_weibo.csv")
        self.process_test_path = os.path.join(self.processed_data_root_path, "test_weibo.csv")
        self.process_dev_path = os.path.join(self.processed_data_root_path, "dev_weibo.csv")

        # 保存模型路径
        self.rf_model_save_path = os.path.join(current_dir, "save_models")

        self.rf_model_predict_result = os.path.join(current_dir, "predict_result")


