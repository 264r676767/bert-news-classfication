from flask import Flask,request,jsonify
import pandas as pd
import pickle
import jieba
import os
from configs.Config import Config
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)
conf = Config()

# 第二步：加载模型和向量化器
with open(os.path.join(conf.rf_model_save_path,"rf_model_bak.pkl"),"rb") as f:
    model = pickle.load(f)
with open(os.path.join(conf.rf_model_save_path,"tf_idf_vectorizer_bak.pkl"),"rb") as f:
    tfidf = pickle.load(f)


def cut_sentence(sentence):
    sentence=' '.join(jieba.lcut(sentence))
    return sentence

#加载标签映射
with open(conf.class_datapath,'r') as f:
    label_name=[line.strip() for line in f if line.strip()]

label_map={i : m for i,m in enumerate(label_name)}


@app.route('/predict',methods=['POST'])
def predict():
    data=request.get_json()
    try:
        data=data.get('sentence','')
        cuted_data=cut_sentence(data)
        tfidfed_data=tfidf.transform([cuted_data])
        pred=model.predict(tfidfed_data)
        json_result={"predicted_label":label_map[pred[0]]}
        return jsonify(json_result)

    except Exception as e:
        print("错误")

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8002, debug=True)

