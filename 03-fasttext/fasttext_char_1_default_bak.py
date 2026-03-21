import fasttext
from configs.Config import Config
import datetime
import os

# 获取时间
current_time=datetime.datetime.now().date().today().strftime("%Y%m%d")
conf=Config()
#1、模型训练
model=fasttext.train_supervised(input=conf.train_ft_char_path)

# 2、模型保存
model.save_model(os.path.join(conf.ft_model_save_path,f"fasttext_char_default_{str(current_time)}.bin"))


# 3、模型预测 text = "《 赤 壁 O L 》 攻 城 战 诸 侯 战 硝 烟 又 起"
print(model.predict("《 赤 壁 O L 》 攻 城 战 诸 侯 战 硝 烟 又 起"))

# 4、模型词表查看
print("查看模型词表[:10]:")
print(model.words[:10])

# 5、查看模型子词，上述训练未开启子词，所以这里查到还是词本身
print(model.get_subwords("你好"))

# 6、模型测试
res = model.test(conf.test_ft_char_path)
print(f'测试结果：样本数={res[0]},精确率={res[1]:.4f},召回率={res[2]:.4f}')