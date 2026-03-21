import pandas as pd
from configs.Config import Config
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

conf=Config()

dev=pd.read_csv(conf.process_dev_path)
feature=dev['content']

with open(os.path.join(conf.rf_model_save_path,'rf_model_bak.pkl'),'rb') as f:
    model = pickle.load(f)

with open(os.path.join(conf.rf_model_save_path,'tf_idf_vectorizer_bak.pkl'),'rb') as f:
    tfidf = pickle.load(f)

features=tfidf.transform(feature)

results=model.predict(features)

dev['result']=results
print(f"预测内容前五行{dev.head(5)}")
dev.to_csv(os.path.join(conf.rf_model_predict_result,'dev_result.csv'))