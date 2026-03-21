import jieba
from configs.Config import Config
import os

conf = Config()

# 1、检查文件是否存在
if os.path.exists(conf.train_path) and os.path.exists(conf.test_path) and os.path.exists(conf.dev_path):
    print("文件路径没问题！")

# 索引转换成类别名称
print(f"类别文件：{conf.class_path}")

# 类别映射构建
id2name = {}
with open(conf.class_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        id2name[i] = line.strip()
print(f"类别映射：{id2name}")


# 训练数据构造（修复版本）
def build_ft_data(path, use_jieba=False):
    data = []

    # 检查文件是否存在
    if not os.path.exists(path):
        print(f"错误：文件不存在 - {path}")
        return data

    with open(path, "r", encoding="utf-8") as f:
        # 读取并跳过标题行（如果有）
        header = f.readline().strip()
        if header.lower().startswith(('label', 'content', 'review')):
            print(f"跳过标题行: {header}")
        else:
            # 如果第一行不是标题，放回读取指针
            f.seek(0)

        for line_num, line in enumerate(f, 1):
            line = line.strip()  # 去除首尾空格和换行符

            if not line:  # 跳过空行
                print(f"跳过第 {line_num} 行：空行")
                continue

            try:
                # 分割行数据，处理可能包含逗号的内容
                parts = line.split(',')
                if len(parts) < 2:
                    print(f"跳过第 {line_num} 行：数据格式错误 - {line}")
                    continue

                # 假设最后一列是标签，其余部分是文本
                index = parts[-1].strip()  # 标签在最后一列
                txt = ','.join(parts[:-1]).strip()  # 文本部分（处理可能包含的逗号）

                # 转换标签为整数
                label_id = int(index)
                if label_id not in id2name:
                    print(f"跳过第 {line_num} 行：未知标签ID {label_id}")
                    continue

                # 构建FastText格式标签
                label_txt = f"__label__{id2name[label_id]}"

                # 处理文本
                txt = txt.replace(":", "")  # 移除冒号

                # 分词处理
                if use_jieba:
                    txt_words = jieba.lcut(txt)
                else:
                    txt_words = list(txt)

                # 构建FastText格式的行
                ft_line = f"{label_txt} {' '.join(txt_words)}"
                data.append(ft_line)

            except Exception as e:
                print(f"处理第 {line_num} 行时出错: {e}")
                print(f"行内容: {line}")
                continue

    return data


# 构建数据并保存
def build_and_save_ft_data(input_path, output_path, use_jieba=False):
    if not os.path.exists(input_path):
        print(f"错误：输入文件不存在 - {input_path}")
        return

    data = build_ft_data(input_path, use_jieba)

    if not data:
        print(f"警告：处理后的数据为空 - {input_path}")
        return

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(data))
    print(f"已保存 {len(data)} 条数据到 {output_path}")


if __name__ == "__main__":
    # 字级别数据构造
    build_and_save_ft_data(conf.train_path, conf.train_ft_char_path)
    build_and_save_ft_data(conf.test_path, conf.test_ft_char_path)
    build_and_save_ft_data(conf.dev_path, conf.dev_ft_char_path)

    # 词级别数据构造
    build_and_save_ft_data(conf.train_path, conf.train_ft_jieba_path, use_jieba=True)
    build_and_save_ft_data(conf.test_path, conf.test_ft_jieba_path, use_jieba=True)  # 修正：原代码这里use_jieba=False可能是笔误
    build_and_save_ft_data(conf.dev_path, conf.dev_ft_jieba_path, use_jieba=True)