# Machine Learning Notes · 重读《机器学习》

这是我阅读周志华《机器学习》时留下的推导、思维导图和 Notebook。章节笔记目前覆盖前五章，另有线性回归和高斯混合模型两个代码实验。可从一个问题开始，先读笔记，再回到实验核对直觉。

| 章节 | 带着什么问题读 |
| --- | --- |
| [01　绪论](notes/chapter01/) | 样本、特征和标记分别对应问题的哪一部分？ |
| [02　模型评估与选择](notes/chapter02/) | 模型在训练集上犯错更少，测试误差会怎样变化？ |
| [03　线性模型](notes/chapter03/) | 平方损失怎样决定回归直线的位置？ |
| [04　决策树](notes/chapter04/) | 不同划分准则为什么会选择不同属性？ |
| [05　神经网络](notes/chapter05/) | 输出误差如何沿计算图传回隐层？ |

每章目录包含 Markdown、PNG 和可编辑的 XMind 文件。公式排版出现问题时，可对照章节导图与[博客](https://ryuchen.github.io/)。

## 两个可以动手验证的问题

**线性回归**　打开 [Linear Regression](codes/chapter03/Linear%20Regression.ipynb)，从最小二乘目标出发。改变一个偏离趋势的观测值，分别记录斜率和误差的变化。

$$
\min_{w,b}\frac{1}{n}\sum_{i=1}^{n}(y_i-wx_i-b)^2
$$

**高斯混合模型**　对照[补充材料](refer/chapter09/chapter09.md)和 [GMM 实验](codes/chapter09/GMM/gmm.ipynb)，比较不同初始化下的簇分配。重跑前先检查单元格的依赖与数据路径，记录随机种子和包版本。

[GPU 检查笔记](Check_pytorch_gpu.ipynb) 独立于上述章节。仓库保留了早期实验环境中的输出，不能用它判断当前机器的设备状态。教材与参考资料的权利归原作者所有。
