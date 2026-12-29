![ProtPrism — How much context survives pooling?](assets/protprism.svg)

<p align="center">
  <a href="#results">Results</a> · <a href="#experiment">Experiment</a> · <a href="#reproduce">Run the checks</a> · <a href="#中文速读">中文速读</a>
</p>

**Two ways of moving residues by one third of a domain length produced a gap of 65 correct fold predictions.** ProtPrism studies which parts of a protein representation survive a change in context, and which parts a classifier can actually use.

| Encoder | Benchmark | Historical domains | Fold classes |
|:--|:--|--:|--:|
| Frozen ESM-2 650M | TAPE Remote Homology | 16,292 | 1,195 |

## Results

### A local count can hide a long-range change

![Cyclic shift and block shuffle have nearly equal mean displacement, but keep 86.02% and 11.13% of directed gap-16 pairs. Their top-1 counts are 963 and 898.](assets/displacement.svg)

Shuffling intact 16-residue blocks preserved **94.76% of directed neighbor pairs**. Yet any two residues 16 positions apart necessarily lie in different blocks. Only 11.13% of those pairs kept their original signed separation. A cyclic shift preserved 86.02%.

On the Superfamily split, the cyclic view corrected 84 errors and introduced 19 relative to the block shuffle. The net gap was **+5.18 percentage points** (95% paired fold-bootstrap interval **+3.25 to +7.54**). The two transformations matched average movement closely. They also changed boundaries and run lengths, so this comparison cannot isolate a causal role for gap 16.

### Where the model reads matters

Each row below counts correct top-1 predictions on **the same 1,254 Superfamily domains**. The encoder stays frozen. Each system fits its own ridge classifier.

| Available features | Layer 24 | Layer 33 |
|:--|--:|--:|
| Mean alone | 992 | 897 |
| Mean + native positional readout | **1,042** | **985** |
| Mean + cyclic shift by ~21%, restored to original positions | 1,018 | 963 |
| Mean + shuffled blocks, restored to original positions | 993 | 898 |

Adding the native positional readout helped more at layer 33 (+88) than at layer 24 (+50). The layer-24 system still finished 57 domains ahead. **The size of a feature's gain and the quality of the resulting system answer different questions.**

### The classifier can reverse a comparison

In two equal-sized regions we exchanged four consecutive blocks or four alternating blocks, then repeated each experiment with the complementary mask. Every position inside the regions moved once and stayed once. Averaging the two readouts **after encoding the original sequence** gave identical predictions across all four layouts tested at layer 33.

Re-encoding the reordered inputs changed the result. For layer 24, the difference between consecutive and alternating swaps depended on the classifier protocol.

| Layer 24 · original positions | Consecutive | Alternating | Difference |
|:--|--:|--:|--:|
| Keep the native classifier and scaling | 1,013 | 1,006 | +7 |
| Refit, retain native column scales | 1,007 | 1,012 | −5 |
| Refit, standardize each layout separately | 1,002 | 1,025 | −23 |

A single scale factor per layout reproduced **all 2,508** predictions in the final row. The primary layer-33 contrast was less decisive (+8 domains, 95% interval −0.65 to +2.07 percentage points).

## Experiment

We retain the natural sequence mean throughout. For the second channel, each residue vector is centered against occurrences of the same amino acid in that domain. We read the residuals with the first cosine mode.

```math
D = \frac{\sqrt{2}}{L} \sum_{i=0}^{L-1} \cos\left(\frac{\pi(i+1/2)}{L}\right) (x_i-\bar{x}_{a_i})
```

A constant offset shared by all occurrences of a letter cancels. Contextual differences between those occurrences can still influence the readout.

| Question | Source |
|:--|:--|
| How are positions and complementary swaps defined? | [Layout and weights](InputAtlas/v13/design.py) · [Invariant checks](tests/test_design.py) |
| What changes if we reorder before encoding? | [Re-encoding](InputAtlas/v13/extract.py) · [Moving cached rows](InputAtlas/v13/post.py) · [Residue comparison](InputAtlas/v13/sitecontrast.py) |
| How are intervals and predictions compared? | [Rotation controls](InputAtlas/v13/rot_eval.py) · [Paired bootstrap](InputAtlas/v8/base.py) · [Classifier](InputAtlas/v12/common.py) |
| How much depends on the downstream model? | [Head exchange](InputAtlas/v13/exchange.py) · [Scale controls](InputAtlas/v13/scale_cross.py) |

<details>
<summary><strong>Evaluation protocol and limits</strong></summary>

- Historical splits contain 12,312 training, 736 validation, 1,272 Family, 1,254 Superfamily and 718 Fold domains. The results above refer to Superfamily.
- The native mean and positional channels have 1,280 dimensions each. Unless specified, we standardize with training statistics and fit a ridge classifier with penalty 0.1 on mean squared loss and an unpenalized intercept.
- Intervals resample true fold classes in pairs 5,000 times with fixed trained models. They do not estimate uncertainty from retraining. These are exploratory comparisons on a reused benchmark. The independent confirmation set remains sealed.
- All labels refer to the original domains. Reordered inputs are diagnostic views. These results provide no experimental labels for reordered proteins and no evidence of improved catalytic activity.

</details>

## Reproduce

**Two checks run without a GPU, model download or benchmark data.** From the repository root in a Python environment, run the following commands.

```bash
python -m pip install numpy mpmath
python -B -m unittest discover -s tests
python -B InputAtlas/v13/math/bounds_verify.py
```

The first checks paired movement and the readout identity. The second verifies finite-precision collision witnesses for fixed DCT-II modes on length-128 one-hot sequences with known composition. Under independent correct rounding of exact coefficients, the certified necessary counts are **8 / 10 / 15** for binary64 / binary32 / binary16. These are lower bounds. [Verifier](InputAtlas/v13/math/bounds_verify.py) · [Witnesses](InputAtlas/v13/math/bounds_pairs.csv)

**Full benchmark runs** require the historical FoldStudy layout, model weights, previous-version indices, features and prediction caches. They also use PyTorch, Transformers, pandas and SciPy. Some modules load caches or initialize a GPU at import time. Run them in a separate writable experiment directory. This repository contains selected research code and small mathematical certificates. A fresh clone alone cannot regenerate the benchmark tables.

## 中文速读

**移动距离接近，模型看到的上下文仍可能差很多。** 在同一批 1,254 个跨超家族评价域上，循环移动与整块换序的平均位移都约为域长的三分之一。两者保留原有 16 位有向间距的比例分别为 86.02% 和 11.13%，末层分类相差 65 个正确预测。

**位置通道的增益和完整系统的表现要分开看。** 末层加入位置通道多判对 88 个，中间层多判对 50 个，但中间层最终仍领先 57 个。第 24 层的互补交换实验还表明，是否重新训练分类头、如何缩放通道，都能改变两种布局的相对表现。

以上为历史折叠分类探索。独立确认库仍封存。代码和小型数学证书可公开复核，原始数据、权重和历史缓存未随仓库发布。
