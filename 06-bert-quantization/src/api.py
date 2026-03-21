from flask import Flask, request, jsonify
from predict import model_predict

# 创建Flask应用
app = Flask(__name__)

# 定义路由，接收POST请求并进行推理
@app.route('/predict', methods=["POST"])
def predict_endpoint():
    data = request.get_json()

    #验证输入是否存在且包含'text字段
    if not data or 'text' not in data:
        return jsonify({
            "error":"请求必须包含text字段，值为字符串或者字符串列表"
        }),400

    # 获取输入文本
    texts = data['text']

    #验证输入类型（字符串或者列表）
    if not isinstance(texts,(str,list)):
        return jsonify({
            "error":'text必须是字符串或者字符串列表'
        }),400

    #如果是列表，检查每个元素是否为字符串
    if isinstance(texts,list):
        for text in texts:
            if not isinstance(text,str):
                return jsonify({
                    "error":"text必须是字符串"
                }),400

    # 调用predict函数
    results = model_predict(texts)

    # 检查预测结果
    if not results:
        return jsonify({
            "error":"预测失败，可能输入文本无效或模型不可用"
        }),500

    #返回预测结果
    return jsonify(results),200

# 如果脚本作为主程序运行，则启动Flask应用
if __name__ == '__main__':
    app.run(host='0.0.0.0',port=8004)
