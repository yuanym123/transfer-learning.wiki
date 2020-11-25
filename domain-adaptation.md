## 1.definition

给定一个或多个源域，一个目标域，Ts和Tt相同，Ds和Dt不同，为域适应。
## 2.category

D={X, P(X)}，根据Ds和Dt的不同，可以分为两大类，同构域适应(特征空间相同，数据分布不同)和异构域适应(特征空间不同，特征维度不同)

根据域之间的距离远近可以分为两大类，one-step DA(距离较近，可直接迁移)和multi-step DA(距离较远，不能直接迁移，需要借助其他域迁移)

根据目标域数据中标签数据的多少可以分为三大类，supervised DA(目标域为标签数据，但是数量较少，不能直接训练出高性能的学习器)，semi-supervised DA(目标域包含有少量标签数据和无标签数据)，unsupervised DA(目标域无标签数据)

## 3.one-step domain adaptation
### homogeneous domain adaptation

1) discrepancy-based approach：利用目标域数据对神经网络进行fine-tune减少域差异

Class criterion：利用标签信息减少差异(对数似然+softmax，soft label替代)，无标签时可以考虑伪标签、属性表示

Statistic criterion：利用MMD、CORAL、KL散度、Hdivergence等对齐域差异

Architecture criterion：利用adaptive batch normalization(BN)(自适应批归一化)、weak-related weight、domain-guided dropout等通过调整深度网络的体系结构来提高学习更多可转让功能的能力。

Geometric criterion：利用几何特性减少域差异

2) adversarial-based approach：对抗方式训练域判别器判断数据来源于哪个域

Generative models：通常基于GAN将判别模型与生成组件结合起来。一种典型情况是使用源图像，噪声矢量或两者兼用以生成与目标样本相似的模拟样本，并保留源域的注释信息

Non-generative models：使用源域中的标签来学习判别式表示，并通过域混淆损失将目标数据映射到同一空间，从而得到域不变表示

3) reconstruction-based approach：假设源或目标样本的数据重构可有助于提高DA的性能。 重构器可以确保域内表示的特异性和域间表示的不可区分性。

Encoder-decoder reconstruction：利用stacked autoencoders(SAEs)、encoder–decoder等与encoder network结合重构数据

Adversarial reconstruction：利用dual GAN、cycle GAN、disco GAN等GAN判别器度量域差异

### heterogeneous domain adaptation

分类同上

## 4.multi-step domain adaptation

关键在于如何选择和利用中间域，据此分为三大类

1) Hand-crafted：根据经验选择

2) Instance-based：选择数据集中某部分相近数据作为中间域

3) Representation-based：冻结之前训练的网络作为中间表示进行迁移

## 5.future

异构域适应，标签空间不同