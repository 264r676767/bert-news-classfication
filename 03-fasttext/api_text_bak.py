import requests

import time

# 定义url和传入数据
url = "http://127.0.0.1:8003/predict"
data = {"text": "公共英语(PETS)写作中常见的逻辑词汇汇总"}
headers = {"Content-Type":"application/json"}
while(1):
    # 计时
    text=str(input("请输入要分类的文本内容(输入exit结束)："))
    if text=="exit":
        print("本轮预测结束！")
        break
    data = {"text": f"{text}"}
    start=time.time()

    #向服务发送请求
    res = requests.post(url,json=data)
    #获取处理时间（转换为毫秒）time.time()得到的是秒
    cost_time_ms=time.time()-start
    data=res.json()


    # 打印返回结果
    print(f"输入文本：{data['result']}")
    print(f"分类结果：{res.text}")
    print(f"单条样本预测的耗时：{cost_time_ms:.1f}ms")