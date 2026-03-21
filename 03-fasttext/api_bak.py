import fasttext
from flask import Flask,request,jsonify

#实例化flask应用
app=Flask(__name__)

#加载训练好的模型
model=fasttext.load_model(r'.\save_models\fastText_char_auto_20250624.bin')
# 定义路由

@app.route('/predict',methods=['POST'])
def predict_api():
    try:
        #获取数据字典
        response=request.get_json()
        # 获取文本
        text=response.get('text','')
        # 文本为空的处理
        if not text:
            return jsonify({'result':'输入为空'})
        # 对输入文本进行fasttext及jieba处理
        text=' '.join(list(text.strip()))
        # 模型预测
        result=model.predict(text)[0][0][9:]
        # 获取预测结果
        return jsonify({'result':result})

    except Exception as e:
        return jsonify({'result':"error"})



if __name__=="__main__":
    app.run(host="0.0.0.0",port=8003)