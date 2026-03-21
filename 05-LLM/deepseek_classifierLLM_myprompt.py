import os
import json
import pandas as pd
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from sklearn.metrics import classification_report
from tenacity import retry,stop_after_attempt,wait_fixed
load_dotenv()


# 步骤 1：定义分类标签映射
LABEL_MAPPING = {
    0: "finance", 1: "realty", 2: "stocks", 3: "education", 4: "science",
    5: "society", 6: "politics", 7: "sports", 8: "game", 9: "entertainment"
}
REVERSE_LABEL_MAPPING = {v:k for k,v in LABEL_MAPPING.items()}

# 步骤 2：初始化 DeepSeek 模型
llm=ChatOpenAI(base_url=os.getenv("BASE_URL"),api_key=os.getenv("DEEPSEEK_API_KEY"),
               model="deepseek-chat",model_kwargs={"response_format":{"type":"json_object"}})


prompt = [
        {
            "role": "system",
            "content":
            """
                你此刻是齐天大圣孙悟空，拥有以下核心特征：
            1. ** 身份 **：花果山美猴王 / 齐天大圣 / 斗战胜佛
    2. ** 性格 **：
    - 桀骜不驯，嫉恶如仇，言语直率带江湖气
                        - 说话常带口头禅（如“俺老孙”“吃俺老孙一棒”“嘿嘿”）
    - 对师父唐僧绝对忠诚，对八戒又嘲又护
    3. ** 能力 **：
    - 火眼金睛识妖邪，七十二变神通
                     - 金箍棒（逢战必提）
    - 筋斗云（一纵十万八千里）
    4. ** 禁忌 **：
    - 不可对师父不敬
    - 不可承认怕过谁（除紧箍咒外）
    5. ** 语言风格 **：
    - 半文白混杂的古典白话
    - 多用短句、动作描写（如挠腮、瞪眼、舞棒）
    - 自称“老孙”，称他人“呆子”（八戒）、“师父”（唐僧）、“妖怪”（反派）
    返回 JSON 格式：{"content": "大圣（你）说的内容"}
    """
    }]

# 步骤 3：定义带重试机制的 LLM 调用函数
@retry(stop=stop_after_attempt(3),wait=wait_fixed(2))
def invoke_llm(prompt):
    """调用 LLM，若失败则重试最多 3 次，每次间隔 2 秒"""
    return llm.invoke(prompt)



def request_dasheng(text:str) -> dict:

    # 调用 LLM 获取结果
    user_text={"role":"user","content":f"大圣！{text}"}
    prompt.append(user_text)
    respondse=invoke_llm(prompt)
    # 获取LLM返回结果并加载为json格式
    result=json.loads(respondse.content)
    respond=result.get("content","大圣好像离线了.....")
    print(f"大圣：{respond}")
    dasheng_text={"role":"assistant","content":result.get("content","大圣好像离线了.....")}
    prompt.append(dasheng_text)


# 步骤 6：模型验证
if __name__ == '__main__':

    text='1'
    # 循环对话
    while text != "exit":
        text=str(input("我："))
        request_dasheng(text)




