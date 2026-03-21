from tqdm import tqdm

def load_raw_data(file_path):
    data = []
    with open(file_path,'r',encoding='utf-8') as f:
        next(f)
        for line in tqdm(f,desc="Loading data"):
            line = line.strip()
            if not line:
                continue
            text,label = line.split(",")
            data.append((text,int(label)))
        return data
