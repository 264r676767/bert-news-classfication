from tqdm import tqdm

def load_raw_data(file_path):
    # 数据变量定义
    datas = []
    # 读取文件
    with open(file_path,'r',encoding='utf-8') as f:
        # 按行读取，获取进度条，进度条描述为：“Loading data”
        next(f)
        for line in tqdm(f,desc="Loading data"):

            # 除去首尾符号
            line = line.strip()
            # 如果数据为空，则结束本次循环
            if not line:
                continue
            # 用制表符切分每条数据，获取text，label
            text,label = line.split(",")
            # 将text和label以tuple形式保存到数据中（注意:label是int类型）
            datas.append((text,int(label)))
    return datas
