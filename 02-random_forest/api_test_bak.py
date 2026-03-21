import requests

if __name__ == '__main__':
    url="http://127.0.0.1:8002/predict"

    input_data={"sentence":"超一流玩家必玩 黑神话孙悟空上线"}

    Response=requests.post(url,json=input_data)

    output_data=Response.json()
    print(f"预测结果为：{output_data['predicted_label']}")