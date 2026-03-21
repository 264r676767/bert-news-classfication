
from flask import Flask, request, jsonify
from predict import model_predict

# 创建Flask应用
app = Flask(__name__)

# 定义路由，接收POST请求并进行推理
@app.route("/predict",methods=["POST"])
def predict_endpoint():
    # 获取输入数据
    data = request.get_json()

    #验证输入是否存在且包含'text字段
    if not data or 'text' not in data.keys():
        return jsonify({
            "error":"输入为空或者输入不包含text字段，请检查"
        }),400


    # 获取输入文本
    texts = data['text']

    #验证输入类型（字符串或者列表）
    if not isinstance(texts,(str,list)):
        return jsonify({
            "error":"输入不是字符串或者列表类型，请检查！"
        }),400

    #如果是列表，检查每个元素是否为字符串
    if isinstance(texts,list):
        # 遍历输入数据
        for text in texts:
            # 如果输入数据不是字符串类型
            if not isinstance(text,str):
                # 返回错误
                return jsonify({
                    "error":"输入数据不是字符串诶行，请检查！"
                }),400


    # 调用predict函数
    result = model_predict(texts)

    # 检查预测结果，如果预测结果为空，返回错误
    if not result:
        return jsonify({
            "error":"预测结果为空，请检查！"
        }),500

    #返回预测结果
    return jsonify(result),200

# 如果脚本作为主程序运行，则启动Flask应用
if __name__ == '__main__':
    app.run(host='0.0.0.0',port=8004)
