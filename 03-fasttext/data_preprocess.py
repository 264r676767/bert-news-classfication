import jieba
from configs.Config import Config
import os

conf = Config()

# 1、检查文件是否存在
if not os.path.exists(conf.train_path) or not os.path.exists(conf.test_path) \
        or not os.path.exists(conf.dev_path) or not os.path.exists(conf.class_path):
    print("文件不存在，请检查文件是否存在")

# 索引转换成类别名称
id2name = {}
print(f"类别文件：{conf.class_path}")
# 转过过程
with open(conf.class_path,'r',encoding='utf-8') as f:
    for idx,line in enumerate(f):
        id2name[idx] = line.strip()
print(f"类别映射：{id2name}")



# 训练数据构造
def build_ft_data(path,use_jieba=False):
    # ft_data数据变量
    datas = []
    # 按行读取数据集
    with open(path,'r',encoding='utf-8') as f:
        next(f)
        for line in f:
            # 按行去除首尾多余字符
            line = line.strip()
            # 如果数据为空，则结束本轮循环
            if not line:
                continue
            # 以制表符分割
            try:
                text,label = line.split(",")
            except:
                continue
            # 转换标签，如 __label__education
            label_name = f"__label__{id2name[int(label)]}"
            # 部分文本含有冒号，这里移除冒号
            text = text.replace(":","")
            # use_jieba True，则是jieba ,是词级分词；为False，则是字级分词
            if use_jieba:
                words = jieba.lcut(text)
            else:
                words = list(text)
            # 拼接分词结果
            text_processed = " ".join(words)
            # 构建本行数据
            ft_line = f"{label_name} {text_processed}"
            # 将本行数据加到ft_data变量中
            datas.append(ft_line)
    return datas

def build_and_save_ft_data(input_path,output_path,use_jieba=False):
    # 构建数据
    data = build_ft_data(input_path, use_jieba=use_jieba)
    # 保存数据
    with open(output_path,'w',encoding='utf-8') as f:
        f.write('\n'.join(data))

if __name__=="__main__":
    # 字级别数据构造
    build_and_save_ft_data(conf.train_path,conf.train_ft_char_path)
    build_and_save_ft_data(conf.test_path, conf.test_ft_char_path)
    build_and_save_ft_data(conf.dev_path, conf.dev_ft_char_path)
    # 词级别数据构造
    build_and_save_ft_data(conf.train_path, conf.train_ft_jieba_path,use_jieba=True)
    build_and_save_ft_data(conf.test_path, conf.test_ft_jieba_path, use_jieba=True)
    build_and_save_ft_data(conf.dev_path, conf.dev_ft_jieba_path, use_jieba=True)