## 1.motivation

一般机器学习训练任务，要求训练数据与测试数据有相同的特征空间，且数据分布相同。但现实中很难达到这个要求，当训练数据不足时，可以找到与其相近的数据替代，但替代数据通常与测试数据的数据分布/特征空间不同，这个时候就产生了迁移学习。希望通过迁移学习的方法，利用其它相似的数据进行训练，迁移有用的知识，达到训练目的。
## 2.comparison

transfer learning & multitask learning：多任务学习强调同时学习多个任务，迁移学习更关注目标任务，源任务与目标任务不是平等关注对待的
## 3.definition

domain：域D，由特征空间X和边缘分布P(X)组成

task：任务T，由标签空间Y和目标预测函数f()（条件分布P(Y|X))组成

transfer learning：给定源域Ds和源任务Ts，目标域Dt和目标任务Tt，利用Ds和Ts提升ft()，其中Ds!=Dt或Ts!=Tt

domain不同情况：特征空间不同；特征空间相同但边缘分布不同

task不同情况：标签空间不同；条件分布不同

迁移过程：when to transfer(何时迁移，是否适合迁移->负迁移)；what to transfer(哪部分特征迁移，哪部分不迁移)；how to transfer(如何迁移，具体算法)
## 4.categorization
### homogeneous transfer learning
1) inductive transfer learning


### heterogeneous transfer learning