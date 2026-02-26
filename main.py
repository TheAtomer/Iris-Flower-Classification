import pandas as pd                                                                         #数据处理
import xgboost as xgb                                                                       #机器学习框架
from sklearn.preprocessing import LabelEncoder                                              #数据预处理
from sklearn.model_selection import train_test_split                                        #模型评估与选择
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report         #模型评估与选择
import matplotlib.pyplot as plt                                                             #数据可视化
import seaborn as sns                                                                       #数据可视化


#设置：解决"中文显示乱码"和"负号显示异常"的问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("="*50)
print("XBoost Demo: Iris Flower Classification")
print("="*50)


print("------------------Step 1: 加载数据------------------")
dataset_path = 'dataset/IRIS.csv'
df_source = pd.read_csv(dataset_path)            #读取本地 CSV 文件 (注意路径要对应你左侧的文件结构)
X = df_source.iloc[:, :-1].values
y = df_source.iloc[:, -1].values                 #提取 X (数据) 和 y (标签)
target_names = df_source.iloc[:, -1].unique()    #提取类别名称
feature_names = df_source.columns[:-1].tolist()  #提取特征名称 (假设最后一列是标签，前面的都是特征)

print(f"数据集大小：{X.shape}")
print(f"特征名称：{feature_names}")
print(f"类别：{target_names}")

#查看数据
df = pd.DataFrame(X, columns=feature_names)
df["target"] = y
print("\n数据预览（前五行）：")
print(df.head())


print("---------------Step 2: 划分训练集和数据集---------------")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,                #传入需要划分的[特征X]和[标签y]
    test_size=0.2,              #指定测试集的比例（20%）,剩余 80% 为训练集
    random_state=42,            #固定随机数生成器的种子，确保每次运行代码时，数据的划分结果完全一致
    stratify=y                  #启用分层抽样，保证训练集和测试集的类别分布与原数据集 y 的类别分布一致
)
print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")


print("-----------------Step 3: 转换数据格式-----------------")
le = LabelEncoder()                                          #对标签进行编码，将字符串转换为数字(0,1,2...)
y_train_encoded = le.fit_transform(y_train)
y_test_encoded = le.transform(y_test)

dtrain = xgb.DMatrix(X_train,                                #训练集的特征矩阵
                     label=y_train_encoded,                  #训练集的真实标签
                     feature_names=feature_names)            #为每个特征命名(需传入字符串列表,长度与X_train的列数一致)
dtest = xgb.DMatrix(X_test,
                    label=y_test_encoded,
                    feature_names=feature_names)


print("-----------------Step 4: 设置模型参数-----------------")
params = {
    'objective': 'multi:softmax',    #模型目标函数,决定任务的类型(分类/回归)和损失函数。这里'multi:softmax'表示多分类任务
    'num_class': 3,                  #类别数量[仅在objective为多分类(如multi:softmax/multi:softprob)时需要指定].这里'3'表示任务是三分类
    'max_depth': 3,                  #决策树的最大深度,控制单棵树的复杂度
    'eta': 0.1,                      #学习率(步长),控制梯度下降过程中参数更新的幅度
    'eval_metric': 'mlogloss',       #验证集评估指标,用于监控模型在训练过程中的泛化能力(防止过拟合).这里'mlogloss'是多分类对数损失(交叉熵损失)
    'subsample': 0.8,                #行采样比例(训练单棵树时,随机选取的训练样本比例)
    'colsample_bytree': 0.8,         #列采样比例(训练单棵树时,随机选取的特征比例)
    'seed': 42                       #随机种子,用于固定随机过程的初始状态.设为固定值(如42)后,每次运行代码的随机结果会完全一致,方便实验复现
}


print("-----------------Step 5: 模型训练-------------------")
model = xgb.train(
    params,                                          #模型超参数字典,为上文定义的模型参数
    dtrain,                                          #上文定义的训练数据的DMatrix对象(为训练集)
    num_boost_round = 100,                                 #模型训练的最大迭代轮数(但实际训练轮数可能因'早停机制'提前终止)
    evals=[(dtrain, '训练集'), (dtest, '测试集')],      #评估数据集列表
    early_stopping_rounds=10,                        #早停轮数,'10'表示如果在连续10轮迭代中,验证集的评估指标没有提升,则提前终止训练
    verbose_eval=20                                  #日志输出频率,'20'表示表示每训练20轮,就打印一次当前轮数、训练集/测试集的评估指标
)


print("-----------------Step 6: 模型预测-------------------")
y_pred = model.predict(dtest)       #模型对测试集的预测标签（模型输出的预测结果）


print("-----------------Step 7: 模型评估-------------------")
accuracy = accuracy_score(y_test_encoded, y_pred)                #计算分类模型的“准确率”
print(f"\n准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\n分类报告:")
print(
    classification_report(
        y_test_encoded, y_pred,
        target_names=['山鸢尾', '变色鸢尾', '维吉尼亚鸢尾']
    )
)


print("-------------------Step 8: 可视化-------------------")
# 混淆矩阵热力图
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test_encoded, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('混淆矩阵')
plt.ylabel('真实标签')
plt.xlabel('预测标签')
plt.savefig('visualization/confusion_matrix.png', dpi=150)
plt.show()
plt.close()

# 特征重要性
xgb.plot_importance(model, height=0.5, max_num_features=10)
plt.title('特征重要性')
plt.savefig('visualization/feature_importance.png', dpi=150)
plt.show()
plt.close()
print("可视化已保存在visualization文件夹内")


print("="*50)
print("Project Successfully")
print("="*50)