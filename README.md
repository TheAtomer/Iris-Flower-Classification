# XGBoost学习项目：鸢尾花分类

数据集：经典的鸢尾花数据集<br>
目标：根据花瓣、花萼的尺寸判断鸢尾花品种<br>

## 步骤
Step 1: 加载数据<br>
Step 2: 划分训练集和数据集<br>
Step 3: 转换数据格式<br>
Step 4: 设置模型参数<br>
Step 5: 模型训练<br>
Step 6: 模型预测<br>
Step 7: 模型评估<br>
Step 8: 可视化<br>

## 重要知识笔记

### train_test_split() 函数
```
X_train, X_test, y_train, y_test = train_test_split(
    X, y,                       #传入需要划分的[特征X]和[标签y]
    test_size=0.2,              #指定测试集的比例（20%）,剩余 80% 为训练集
    random_state=42,            #固定随机数生成器的种子，确保每次运行代码时，数据的划分结果完全一致
    stratify=y                  #启用分层抽样，保证训练集和测试集的类别分布与原数据集 y 的类别分布一致
)
```

### 模型参数设置
```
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
```

### 模型训练
```
model = xgb.train(
    params,                                          #模型超参数字典,为上文定义的模型参数
    dtrain,                                          #上文定义的训练数据的DMatrix对象(为训练集)
    num_boost_round = 100,                           #模型训练的最大迭代轮数(但实际训练轮数可能因'早停机制'提前终止)
    evals=[(dtrain, '训练集'), (dtest, '测试集')],      #评估数据集列表
    early_stopping_rounds=10,                        #早停轮数,'10'表示如果在连续10轮迭代中,验证集的评估指标没有提升,则提前终止训练
    verbose_eval=20                                  #日志输出频率,'20'表示表示每训练20轮,就打印一次当前轮数、训练集/测试集的评估指标
)
```
