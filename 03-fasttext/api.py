import fasttext
import jieba
from flask import Flask,request,jsonify

#实例化flask应用
app = Flask(__name__)

#加载训练好的模型
model = fasttext.load_model(r"D:\course\nlp_classifier\TMF\05-code-edit\03-fasttext\save_models\fastText_jieba_default_20250613.bin")

# 定义路由
@app.route("/predict",methods=["POST"])
def main_server():
    try:
        data = request.get_json()
        sentence = data.get('text',"")
        if not sentence:
            return jsonify({"error":"请输入句子"}),400
        processed_sentence = " ".join(jieba.lcut((sentence)))
        res = model.predict(processed_sentence)
        # 获取预测结果
        res = res[0][0][9:]

        return jsonify({"predicted_label":res})

    except Exception as e:
        print(e)

if __name__=="__main__":
    app.run(host="0.0.0.0",port=8003)