# ProtPrism

**Protein representations, positional pooling and fold classification**

蛋白质表征研究。我们关心残基上下文、位置读取、统计量和接收器如何共同改变结构域折叠分类的结果。

## 可以独立复核什么

在仓库根目录使用带有 NumPy 和 mpmath 的 Python 3 环境。以下两项不用下载模型或蛋白质数据。

~~~sh
python -B -m unittest discover -s tests
python -B InputAtlas/v13/math/bounds_verify.py
~~~

第一项检查互补交换的索引、字母内中心化和平均读数恒等式。第二项检查固定长度 128 的有限精度 DCT-II 碰撞证书。证书只给必要下界，依赖精确系数正确舍入的约定。

## 研究代码地图

| 路径 | 内容 |
|---|---|
| InputAtlas/v13/design.py | 区间布局、置换与读数权重 |
| extract.py、post.py、eval.py、finish.py | 重编码、仅换行对照、冻结与另训读出、配对核验 |
| rotate.py、rot_eval.py、sitecontrast.py | 循环移动、跨度保留与逐位置比较 |
| exchange.py、scale_cross.py | 训练与评价交换、通道尺度对照 |
| domains 系列 | 双错域、正确类名次和竞争类别分析 |
| InputAtlas/v8/base.py、v12/common.py | 历史索引、岭回归与折叠聚类重抽 |

除注明的路径外，表内代码都位于 InputAtlas/v13。实验脚本是研究快照，使用历史 TAPE Remote Homology 数据与冻结 ESM-2 缓存。它们依赖此前各版的索引、特征、预测及 FoldStudy 目录，部分模块导入时会读取缓存或初始化 GPU。服务器环境另有 PyTorch、Transformers、pandas、SciPy 等依赖。仅克隆此库无法重跑完整实验。

在隔离的可写实验目录中运行，保持各版相对路径。不要在历史归档上原地执行会写入结果的脚本。重排只用于检查模型在同一原域上的读出变化，不提供换序后真实分子的实验标签。结果只涉及历史结构分类探索。

## 版本规则

main 只保存经筛选的源代码、轻量数学证书和测试。两台计算节点共用同一个远端和提交编号。并行修改用不同分支，先检查差异，再合并。归档代码、训练记录、预测、模型、数据集、个人配置及独立确认资料均不随 main 发布。禁止批量强制加入被忽略的文件。新版本先明确允许的代码路径，再单独选择要提交的文件。
