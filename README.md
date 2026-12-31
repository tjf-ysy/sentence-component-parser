# component_parser

一个纯手写、零第三方模型依赖的中文/英文句子处理小库，只有两个核心文件：

- `component_parser.py` —— 全部代码（线性链 CRF 的前向/后向/Viterbi/Adam 均为手写实现，仅依赖 `numpy`）
- `model.json` —— 两个模型的权重（分句模型 + 句子成分模型）

## 它能做什么

1. **长文本分句**：把一大段文本切成按顺序排列的句子；
2. **句子成分分析**：输入一句话，返回按顺序排好的最小成分单位列表（方位介词、方位词、动词、名词、助词……）；
3. **句子成分搅乱**（娱乐玩法）：把成分打乱顺序后拼回去，适合玩梗、抬杠、整活。

## 安装

只需要 `numpy`：

```bash
pip install numpy
```

把 `component_parser.py` 和 `model.json` 放在同一个目录，直接导入即可。

## 用法

```python
import component_parser as cp

# 1. 长文本分句
cp.split_sentences("他走进房间。桌子上放着一本书。窗外下着雨。")
# -> ['他走进房间。', '桌子上放着一本书。', '窗外下着雨。']

# 2. 句子成分分析
cp.analyze("穿白大褂的")
# -> [Unit(text='穿', tag='VERB', name='动词'),
#     Unit(text='白大褂', tag='NOUN', name='名词'),
#     Unit(text='的', tag='PART', name='助词')]

cp.analyze("在桌子上面放着一本书")
# -> 在(方位介词) | 桌子(名词) | 上面(方位词) | 放(动词) | 着(助词) | 一(数词量词) | 本(数词量词) | 书(名词)

# 3. 成分搅乱（可当回怼/整活玩具）
cp.scramble("别人骂我扎皮吧")
cp.retort("穿白大褂的医生站在门旁")   # 成分倒序
```

`Unit` 支持 `u.text / u.tag / u.name`、`u.as_dict()` 和 `for text, tag, name in u` 解包。
`cp.TAGS` 是全部成分标签对照表，`cp.tag_name("PREP_LOC")` 可查中文名。

## 标签一览

| 标签 | 中文 | 标签 | 中文 |
|---|---|---|---|
| `PREP_LOC` | 方位介词 | `LOC_N` | 方位词 |
| `VERB` | 动词 | `NOUN` | 名词 |
| `ADJ` | 形容词 | `PART` | 助词 |
| `PRON` | 代词限定词 | `ADV` | 副词 |
| `PREP` | 介词 | `NUM` | 数词量词 |
| `CONJ` | 连词 | `DET` | 冠词 |
| `PUNCT` | 标点 | `OTHER` | 其他 |

## 关于

模型为作者独立手写、从零训练，未使用任何第三方预训练模型或 NLP 成品。
配套项目：长篇原创小说《脑机》及其本地索引检索程序 → [tjf-ysy/tjf-ysy-novel-app](https://github.com/tjf-ysy/tjf-ysy-novel-app)

许可与免责见 [LEGAL_NOTICE.md](LEGAL_NOTICE.md)。
