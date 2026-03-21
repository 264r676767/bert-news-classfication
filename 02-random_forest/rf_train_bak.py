import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from configs.Config import Config
from tqdm import tqdm
import os

conf=Config()

train = pd.read_csv(conf.process_train_path,)[:20000]

word=train['words']
label=train['label']

stopword=open(conf.stopwords_path,'r',encoding='utf-8').read().split()

tfidf=TfidfVectorizer(stop_words=stopword)
features=tfidf.fit_transform(word)

#查看特征，features是稀疏矩阵，稀疏矩阵的格式是(row,col) value
print(features)

# 查看特征维度 1000行 4687
print(features.shape)
# print(list(tfidf.get_feature_names_out()))
# print(len(tfidf.get_feature_names_out()))
# print(tfidf.vocabulary_)
# print(len(tfidf.vocabulary_))

x_train,x_test,y_train,y_test=train_test_split(features,label,test_size=0.2)

model=RandomForestClassifier()
print("训练模型.....")
for _ in tqdm(range(1),"RandomForest训练中....."):
    model.fit(x_train,y_train)

print("模型评估中....")
y_pred=model.predict(x_test)
print(f"模型预测结果：{y_pred}")

print(f"模型预测准确率：{accuracy_score(y_test,y_pred)}")
print("精确率 (micro):", precision_score(y_test, y_pred, average='micro'))
print("召回率 (micro):", recall_score(y_test, y_pred, average='micro'))
print("F1分数 (micro):", f1_score(y_test, y_pred, average='micro'))

print("模型和向量化器保存")
with open(os.path.join(conf.rf_model_save_path,'rf_model_bak.pkl'),'wb') as f:
    pickle.dump(model,f)

with open(os.path.join(conf.rf_model_save_path,"tf_idf_vectorizer_bak.pkl"),'wb') as f:
    pickle.dump(tfidf,f)

print("模型和向量化器，保存成功！")