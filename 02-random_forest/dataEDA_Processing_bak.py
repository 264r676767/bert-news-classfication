import pandas as pd
import jieba
from configs.Config import Config

conf=Config()

def load_path(file_path):
    data=pd.read_csv(file_path,sep='\t',names=['text','label'])
    return data

def cut_sentence(text):
    return " ".join(jieba.lcut(text)[:30])

def add_word(data):
    data["word"]=data["text"].apply(cut_sentence)

def save_data(data,file_path):
    data.to_csv(file_path,sep='\t',index=False)

def pipeline(input,output):
    data=load_path(input)
    add_word(data)
    save_data(data,output)

if __name__=="__main__":
    pipeline(conf.train_datapath,conf.process_train_path)
    pipeline(conf.test_datapath,conf.process_test_path)
    pipeline(conf.dev_datapath,conf.process_dev_path)

