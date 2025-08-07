import torch#导入pytorch主库，提供张量操作和基本功能
import torch.nn as nn#导入神经网络模块，包含各种层、损失函数等
import torch.optim as optim#导入优化算法模块（如SGD,Adam等）
import torch.nn.functional as F#导入函数式接口（包含激活函数、损失函数等无需参数的版本）
#从torchvision导入计算机视觉相关工具
from torchvision import datasets,transforms
#datasets:如MNIST,CIFAR10
#transforms:图像预处理工具，如旋转、归一化
import matplotlib.pyplot as plt
import numpy as np

#读取数据
# 定义超参数
input_size = 28  #图像的总尺寸28*28
num_classes = 10  #标签的种类数
num_epochs = 3  #训练的总循环周期
batch_size = 64  #一个撮（批次）的大小，64张图片

# 训练集
train_dataset = datasets.MNIST(root='./data',
                            train=True,
                            transform=transforms.ToTensor(),
                            download=True)

# 测试集
test_dataset = datasets.MNIST(root='./data',
                           train=False,
                           transform=transforms.ToTensor())

# 构建batch数据
train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                           batch_size=batch_size,
                                           shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                           batch_size=batch_size,
                                           shuffle=True)
#卷积神经网络模块构建

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Sequential(         # 输入大小 (1, 28, 28)
            nn.Conv2d(
                in_channels=1,              # 灰度图
                out_channels=16,            # 要得到几多少个特征图
                kernel_size=5,              # 卷积核大小
                stride=1,                   # 步长
                padding=2,                  # 如果希望卷积后大小跟原来一样，需要设置padding=(kernel_size-1)/2 if stride=1
            ),                              # 输出的特征图为 (16, 28, 28)
            nn.ReLU(),                      # relu层
            nn.MaxPool2d(kernel_size=2),    # 进行池化操作（2x2 区域）, 输出结果为： (16, 14, 14)
        )
        self.conv2 = nn.Sequential(         # 下一个套餐的输入 (16, 14, 14)
            nn.Conv2d(16, 32, 5, 1, 2),     # 输出 (32, 14, 14)
            nn.ReLU(),                      # relu层
            nn.MaxPool2d(2),                # 输出 (32, 7, 7)
        )
        self.out = nn.Linear(32 * 7 * 7, 10)   # 全连接层得到的结果

    def forward(self, x):
        x = self.conv1(x)#经过第一个卷积层
        x = self.conv2(x)#经过第二个卷积层
        #卷积最后结果还是一个特征图，需要把图转换成向量才能做出分类或回归任务
        #conv2之后，数据形状(batch_size,32,7,7)
        #但是全连接层nn.Linear的输入需要1-D向量，即[batch_size,features],所以必须将(32,7,7)展平
        x = x.view(x.size(0), -1)           # flatten操作，结果为：(batch_size, 32 * 7 * 7)
        output = self.out(x)
        return output

#准确率作为评估标准
def accuracy(predictions, labels):
    pred = torch.max(predictions.data, 1)[1]
    rights = pred.eq(labels.data.view_as(pred)).sum()
    return rights, len(labels)
#训练网络模型
# 实例化,net是一个可训练的PyTorch模型
net = CNN()
# 损失函数
criterion = nn.CrossEntropyLoss()
# 优化器，net.parameters获取模型中所有可训练参数，lr是学习率
optimizer = optim.Adam(net.parameters(), lr=0.001)  # 定义优化器，普通的随机梯度下降算法

# 开始训练循环
for epoch in range(num_epochs):
    # 当前epoch训练准确率存储
    train_rights = []

    for batch_idx, (data, target) in enumerate(train_loader):  # 针对容器中的每一个批进行循环
        net.train()#设置为训练模式(启用Dropout/BatchNorm等）
        output = net(data)#前向传播，计算预测值
        loss = criterion(output, target)#计算损失
        optimizer.zero_grad()#清空梯度，防止累积
        loss.backward()#反向传播，计算梯度
        optimizer.step()#更新模型参数
        right = accuracy(output, target)#计算当前batch准确率
        train_rights.append(right)#记录结果

        if batch_idx % 100 == 0:#每100个batch验证一次

            net.eval()#设置为评估模式
            val_rights = []#存储验证集的准确率

            for (data, target) in test_loader:#验证集
                output = net(data)
                right = accuracy(output, target)
                val_rights.append(right)

            # 准确率计算
            train_r = (sum([tup[0] for tup in train_rights]), sum([tup[1] for tup in train_rights]))
            val_r = (sum([tup[0] for tup in val_rights]), sum([tup[1] for tup in val_rights]))

            print('当前epoch: {} [{}/{} ({:.0f}%)]\t损失: {:.6f}\t训练集准确率: {:.2f}%\t测试集正确率: {:.2f}%'.format(
                epoch, batch_idx * batch_size, len(train_loader.dataset),
                       100. * batch_idx / len(train_loader),
                loss.data,
                       100. * train_r[0].numpy() / train_r[1],
                       100. * val_r[0].numpy() / val_r[1]))
