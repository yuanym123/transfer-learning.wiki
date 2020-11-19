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

根据定义可分为三大类：

1) inductive transfer learning：Ts!=Tt，目标域要求有标签。源域有标签数据时类似多任务学习，没有标签数据时类似self-taught learning setting

2) transductive transfer learning：Ds!=Dt，Ts=Tt，目标域无标签，源域有标签，具体分两种，特征空间不同，或特征空间相同但边缘分布不同(域适应domain adaptation)

3) unsupervised transfer learning：Ts!=Tt，源域和目标域都没有标签，

根据what to transfer可分为四大类：

1) instance-based transfer learning：假设源域中的某些数据部分可以通过重新加权重用于目标域中的学习。实例重加权和重要性采样是两种主要技术。

2) feature-representation transfer learning：直观想法是学习目标域的“良好”特征表示。用于跨域传输的知识被编码为学习的特征表示。

3) parameter transfer learning：假设源任务和目标任务共享模型的超参数的某些参数或先前的分布。传输的知识被编码为共享参数或优先级。 

4) relational knowledge transfer learning：假设源域和目标域中数据之间的某些关系是相似的。 因此，要传递的知识就是数据之间的关系。
### heterogeneous transfer learning
## 5.approach

inductive transfer learning

1) instance approach: TrAdaBoost，源域和目标域的特征空间和标签空间相同，数据分布不同

2) feature approach：