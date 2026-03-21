import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from configs.Config import Config
from tqdm import tqdm
import os

conf = Config()

# 第一步：读取数据
train = pd.read_csv(conf.process_train_path)[:20000]
words = train['words']
labels = train['label']

# 第二步：将文本转换为数值特征
# 1.读取停用词
stopwords = open(conf.stopwords_path,encoding='utf-8').read().split()

# 2.tfidf实例化
tfidf = TfidfVectorizer(stop_words=stopwords)

# 3.训练
features = tfidf.fit_transform(words)

# 查看特征，features是稀疏矩阵，稀疏矩阵的格式是(row,col) value
# print(features)

# 查看特征维度 1000行 4687
# print(features.shape)
# print(list(tfidf.get_feature_names_out()))
# print(len(tfidf.get_feature_names_out()))
# print(tfidf.vocabulary_)
# print(len(tfidf.vocabulary_))

# 第三步：模型训练和评估
# 1、划分数据集
x_train,x_test,y_train,y_test = train_test_split(features,labels,test_size=0.2,random_state=22)

# 2.rf训练
model = RandomForestClassifier()
print("训练模型。。。")
# 使用tqdm包装model.fit来显示进度条
for _ in tqdm(range(1),desc="RandomForest模型训练进度..."):
    model.fit(x_train,y_train)

# 3.模型预测并评估
print("模型预测评估...")
y_pred = model.predict(x_test)
print(f"预测结果：{y_pred}")
print(f"准确率：{accuracy_score(y_test,y_pred)}")
print("精确率 (micro):", precision_score(y_test, y_pred, average='micro'))
print("召回率 (micro):", recall_score(y_test, y_pred, average='micro'))
print("F1分数 (micro):", f1_score(y_test, y_pred, average='micro'))

# 第四步：模型保存
print("保存模型和向量化器...")
with open(os.path.join(conf.rf_model_save_path,"rf_model.pkl"),'wb') as f:
    pickle.dump(model,f)

with open(os.path.join(conf.rf_model_save_path,"tf_idf_vectorizer.pkl"),'wb') as f:
    pickle.dump(tfidf,f)

print("模型和向量化器，保存成功！")