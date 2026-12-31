# 法律声明 / Legal Notice

## 1. 版权与许可

本仓库中的 `component_parser.py` 源码由作者（GitHub：`tjf-ysy`）独立编写，采用 **MIT License** 开源，允许自由使用、复制、修改、分发，须保留本声明与版权信息。

```
MIT License
Copyright (c) 2026 tjf-ysy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. 模型与训练数据说明

- 两个模型（长文本分句、句子成分标注）均为**线性链 CRF**，其前向算法、后向算法、Viterbi 解码与 Adam 优化器均由作者手写实现，**未使用任何第三方预训练模型、在线 API 或现成 NLP 成品**；唯一第三方依赖为通用数值计算库 `numpy`。
- `model.json` 仅包含模型数值权重（特征索引与参数矩阵），**不包含任何小说原文、段落或可还原的语料文本**。
- 训练所用的标注规范与种子语料为作者自行编写；部分语料取自作者本人原创作品《脑机》的句子，仅用于训练统计参数，未随本仓库分发任何原文内容。

## 3. 使用限制与免责

- 本项目为技术演示与娱乐用途，分句与成分分析结果基于统计模型，**不保证语言学上的绝对准确**，请勿将其用于医疗、法律、金融等高风险决策场景。
- 「成分搅乱」功能仅用于文本娱乐与整活，请勿用于生成侮辱、骚扰、诽谤或误导性内容；使用者须自行承担不当使用产生的责任。
- 与作者其他作品相关的名称、设定与商标权利归各自权利人所有，本许可不授予任何商标或角色形象使用权。

## 4. 联系

问题与建议请通过 GitHub Issues 联系 `tjf-ysy`。
