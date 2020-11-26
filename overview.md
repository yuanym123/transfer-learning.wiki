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
### 根据定义可分为三大类：

1) inductive transfer learning：Ts!=Tt，目标域要求有标签。源域有标签数据时类似多任务学习，没有标签数据时类似self-taught learning setting

2) transductive transfer learning：Ds!=Dt，Ts=Tt，目标域无标签，源域有标签，具体分两种，特征空间不同，或特征空间相同但边缘分布不同(类似域适应domain adaptation)

3) unsupervised transfer learning：Ts!=Tt，源域和目标域都没有标签，

### 根据what to transfer可分为四大类：

1) instance-based transfer learning：假设源域中的某些数据部分可以通过重新加权重用于目标域中的学习。实例重加权和重要性采样是两种主要技术。

2) feature-representation transfer learning：直观想法是学习目标域的“良好”特征表示。用于跨域传输的知识被编码为学习的特征表示。有对称特征映射和非对称特征映射

3) parameter transfer learning：假设源任务和目标任务共享模型的超参数的某些参数或先前的分布。传输的知识被编码为共享参数或优先级。 

4) relational knowledge transfer learning：假设源域和目标域中数据之间的某些关系是相似的。数据不是独立同分布的，并且可以由多种关系表示，例如网络数据和社交网络数据。 因此，要传递的知识就是数据之间的关系。
### 根据特征空间可分为两大类：

1) homogeneous transfer learning：特征空间相同

2) heterogeneous transfer learning：特征空间不同，分为对称方法(将源域和目标域映射到公共特征空间)和非对称方法(将一个域的特征空间映射到另一个域的特征空间)

## 5.approach
### inductive transfer learning

1) instance approach: TrAdaBoost，源域和目标域的特征空间和标签空间相同，数据分布不同，MsTrAdaBoost(多源域)

2) feature approach：稀疏特征学习，流式学习。FAM(非对称映射)，SFA(对称边缘分布对齐)，TCNN(对称映射)，CoCC(文本分类，特征聚类)

3) parameter approach：正则化框架，分层贝叶斯框架，将多任务学习方法修改loss权重参数应用(扩大目标域loss的权重，减少其他的loss权重)。CP-MDA(对齐条件分布)，MMKT(多源域)，DAM(多源域)

4) relational approach：TAMAR(利用马尔可夫网络MLN传递知识。是一个两阶段算法。第一步，基于加权伪对数似然度量（WPLL），构造从源MLN到目标域的映射。第二步，通过FORTE算法对目标域中的映射结构进行修正。修改后的MLN可用作目标领域中进行推理或推理的关系模型)
### transductive transfer learning

1) instance approach：基于重要性采样，利用Ps(X)/Pt(X)假期，KMM，KLIEP，2SW-MDA(多源域)

2) feature approach：SCL，DTMKL(非对称映射)，JDA(非对称联合分布对齐)，ARTL(非对称联合分布对齐)，TCA(对称边缘分布对齐)，SDA(对称边缘分布对齐)，GFK(对称边缘分布对齐)，DCP(对称边缘分布对齐)，STC(特征聚类)，SA(子空间对齐，对称映射)，CORAL(对齐二阶统计特征来构造源特征的转换矩阵)，SFA(用于情感分析)

3) parameter approach：DSM(多源域，负迁移)

4) relational approach: RAP
### unsupervised transfer learning

1) feature approach：Self-taught clustering (STC)(用于聚类)，transferred discriminative analysis (TDA)(用于降维)
### heterogeneous transfer learning

大多数异构转移学习解决方案都集中在假设域分布相同的前提下，将源域和目标域的输入空间对齐。如果域分布不相等，则需要进一步的域适应步骤。

1) symmetric heterogeneous approach：CLSCL(有标源域+无标目标域，跨语言分类)，HeMap(特征空间不同+边缘分布不同+标签空间不同，有标源域+有标目标域)，DAMA(多有标源域+有标目标域)，HTLIC(无标源域+有标目标域)，TTI(text2image)，HFA(有标源域+有标目标域)，SHFA(有标源域+有标目标域)，CDLS(有标源域+有标目标域，学习跨域landmark)，IDL(有标源域+有标目标域，在线学习)，Proactive HTL(有标源域+有标目标域，标签空间不同)，SCP-ECOC(有标源域+有标目标域，多分类)，HDANA(有标源域+有标目标域，神经网络)，CT-SVM(有标源域+无标目标域，模式识别，核CCA)，HDCC(有标源域+无标目标域，video应用，CCA做映射)，RIG/GLG(有标源域+无标目标域)

2) asymmetric heterogeneous approach：ARC-t(有标源域+有标目标域)，MOMAP(多有标源域+有标目标域)，SHFR(有标源域+有标目标域)，HDP(有标源域+无标目标域)，HHTL(有标源域+无标目标域)，TLRisk(有标源域+有标目标域)，SSKMDA(有标源域+有标目标域，核方法，基于实例)，MMDT(有标源域+有标目标域，图像多分类)，FSR(有标源域+有标/无标目标域，利用metafeature)

3) other approach：COTL(在线学习，有标源域+有标目标域)，SHDA-RF(有标源域+有标目标域，随机森林模型，标签空间建立联系)，CT-Learn(多有标源域+有标目标域，要求共现数据，马尔可夫随机游走)，TNT(有标源域+有标目标域，神经网络)，FuzzyTL(有标源域+无标目标域，模糊学习，智能环境应用)，HTLIC(无标源域+有标目标域，二分图，图像分类)，aPLSA(无标源域+无标目标域，图像聚类)，DCN(预训练方法，判断域之间的相似度)
## 6.future research

负迁移，异构迁移，应用(NLP，推荐，社交网络等)