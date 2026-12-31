"""component_parser —— 细粒度句子成分分析与长文本分句（纯 numpy 手写 CRF）。

两个模型（权重同在 model.json）：
  1. 成分模型：输入一句话，返回按顺序排好的最小成分单位列表；
  2. 分句模型：把一整段长文本切成多个句子。

快速上手：
    import component_parser as cp

    cp.split_sentences("第一句。第二句！第三句？")   # -> ["第一句。", "第二句！", "第三句？"]
    cp.analyze("穿白大褂的")                          # -> [Unit('穿','VERB','动词'), ...]
    cp.scramble("别人骂我扎皮吧")                     # 把成分乱搅后回回去
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__version__ = "1.0.0"
MODEL_PATH = Path(__file__).resolve().parent / "model.json"

# --------------------------------------------------------------------------- 标注规范
TAGS: dict[str, str] = {
    "PREP_LOC": "方位介词", "LOC_N": "方位词", "VERB": "动词", "NOUN": "名词",
    "ADJ": "形容词", "PART": "助词", "PRON": "代词限定词", "ADV": "副词",
    "PREP": "介词", "NUM": "数词量词", "CONJ": "连词", "PUNCT": "标点",
    "DET": "冠词", "OTHER": "其他",
}
LEXICONS: dict[str, list[str]] = {
    "PREP_LOC": [
        "在", "从", "到", "向", "往", "朝", "沿着", "顺着", "穿过", "于", "自",
        "in", "on", "at", "under", "over", "above", "below", "behind", "near",
        "into", "onto", "from", "to", "through", "beside", "between", "inside",
    ],
    "LOC_N": [
        "上面", "下面", "里面", "外面", "前面", "后面", "中间", "旁边", "左边", "右边",
        "上", "下", "里", "外", "前", "后", "中", "旁", "底", "顶", "内", "侧",
        "上方", "下方", "内部", "外部", "左侧", "右侧", "附近", "对面",
    ],
    "PART": ["的", "地", "得", "着", "了", "过", "之", "所"],
    "PRON": [
        "我", "你", "他", "她", "它", "我们", "你们", "他们", "别人", "大家", "这", "那", "这个", "那个",
        "这些", "那些", "谁", "什么", "哪", "哪里", "自己", "这儿", "那儿",
        "i", "you", "he", "she", "it", "we", "they", "this", "that", "these", "those",
        "who", "what", "my", "your", "his", "her", "our", "their",
    ],
    "DET": ["a", "an", "the", "每", "各", "某"],
    "ADV": [
        "很", "非常", "正在", "已经", "曾经", "不", "没", "没有", "都", "也", "还",
        "就", "才", "马上", "立刻", "忽然", "突然", "轻轻地", "slowly",
        "very", "now", "already", "not", "also", "still", "just", "quickly",
        "often", "always", "never", "here", "there",
    ],
    "PREP": [
        "把", "被", "给", "用", "对", "以", "跟", "向", "替", "为", "关于", "通过", "按照",
        "with", "by", "for", "about", "of", "as", "like", "without", "using",
    ],
    "CONJ": [
        "和", "与", "并", "而且", "但是", "但", "因为", "所以", "如果", "虽然", "或者",
        "然后", "接着", "而", "且", "以及", "and", "but", "or", "because", "so", "if",
        "although", "then",
    ],
    "NUM": [
        "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "两", "几", "半",
        "个", "本", "只", "件", "条", "张", "把", "杯", "位", "名", "台", "辆", "次",
        "a", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    ],
    "VERB": [
        "穿", "脱", "放", "拿", "站", "坐", "躺", "走", "跑", "看", "听", "说", "写", "读", "骂", "回",
        "吃", "喝", "开", "关", "是", "有", "在", "做", "去", "来", "给", "找", "带", "拎",
        "推", "拉", "提", "挂", "摆", "收", "洗", "擦", "画", "想", "知道", "觉得", "进",
        "出", "上", "下", "起", "睡", "醒", "工作", "休息", "治疗", "检查", "抬", "指",
        "wear", "wears", "wearing", "put", "puts", "placing", "place", "stand", "stands", "sitting",
        "sit", "sits", "lie", "lies", "walk", "walks", "look", "looks", "see", "sees", "say", "says",
        "write", "writes", "read", "reads", "eat", "eats", "drink", "drinks", "open", "opened",
        "close", "closed", "is", "are", "am", "was", "were", "has", "have", "had", "do",
        "does", "did", "go", "goes", "come", "comes", "give", "gives", "take", "takes",
        "hold", "holds", "carry", "carries", "work", "works", "sleep", "sleeps",
    ],
    "NOUN": [
        "白大褂", "医生", "护士", "桌子", "椅子", "床", "书", "本子", "笔", "杯子", "电脑",
        "房间", "医院", "学校", "教室", "走廊", "门", "窗", "墙", "地板", "天花板", "灯",
        "衣服", "帽子", "鞋", "包", "手", "头", "脸", "眼睛", "人", "孩子", "男人", "女人",
        "老师", "学生", "病人", "手术", "药", "水", "咖啡", "茶", "饭", "食物", "猫", "狗",
        "车", "城市", "街道", "楼", "架子", "柜子", "盒子", "纸", "照片", "手机", "钥匙",
        "doctor", "nurse", "table", "desk", "chair", "bed", "book", "pen", "cup", "computer",
        "room", "hospital", "school", "classroom", "door", "window", "wall", "floor", "light",
        "coat", "white coat", "shirt", "hat", "shoe", "bag", "hand", "head", "eye", "person",
        "man", "woman", "child", "teacher", "student", "patient", "medicine", "water", "coffee",
        "cat", "dog", "car", "city", "street", "shelf", "box", "paper", "photo", "phone", "key",
    ],
    "ADJ": [
        "白", "黑", "红", "黄", "蓝", "绿", "大", "小", "高", "矮", "长", "短", "新", "旧",
        "干净", "整齐", "安静", "亮", "暗", "冷", "热", "快", "慢", "漂亮", "认真", "清楚",
        "white", "black", "red", "yellow", "blue", "green", "big", "small", "tall", "short",
        "new", "old", "clean", "quiet", "bright", "dark", "cold", "hot", "beautiful", "clear",
    ],
    "PUNCT": ["。", "，", "、", "！", "？", "；", "：", "“", "”", "（", "）", ".", ",", "!", "?", ";", ":"],
}
LEXICON_MAP: dict[str, set[str]] = {}
for _tag, _words in LEXICONS.items():
    for _w in _words:
        LEXICON_MAP.setdefault(_w.strip().lower(), set()).add(_tag)
MAX_LEX_LEN = max(len(w) for w in LEXICON_MAP)


def tag_name(code: str) -> str:
    return TAGS.get(code, code)


def units_to_bio(units: list[tuple[str, str]]) -> list[str]:
    bio: list[str] = []
    for text, tag in units:
        for i, _ in enumerate(text):
            bio.append(("B-" if i == 0 else "I-") + tag)
    return bio


def bio_to_units(chars: list[str], bio: list[str]) -> list[tuple[str, str]]:
    units, buf, cur = [], [], None
    for ch, label in zip(chars, bio):
        if label == "O":
            if buf and cur:
                units.append(("".join(buf), cur))
            buf, cur = [], None
            continue
        prefix, _, tag = label.partition("-")
        if prefix == "B" or (prefix == "I" and tag != cur):
            if buf and cur:
                units.append(("".join(buf), cur))
            buf, cur = [ch], tag
        elif prefix == "I":
            buf.append(ch)
        else:
            if buf and cur:
                units.append(("".join(buf), cur))
            buf, cur = [ch], tag
    if buf and cur:
        units.append(("".join(buf), cur))
    return units


# --------------------------------------------------------------------------- CRF 核心
def char_type(ch: str) -> str:
    if ch.isspace():
        return "SPACE"
    if "\u4e00" <= ch <= "\u9fff":
        return "HAN"
    if ch.isdigit():
        return "DIGIT"
    if ch.isascii() and ch.isalpha():
        return "ALPHA"
    return "PUNCT"


def features(text: str) -> list[list[str]]:
    chars = list(text)
    n = len(chars)
    types = [char_type(c) for c in chars]
    lower = [c.lower() for c in chars]
    asciiset = set("abcdefghijklmnopqrstuvwxyz0123456789'")
    word_start: dict[int, tuple[int, str]] = {}
    word_end: dict[int, tuple[int, str]] = {}
    i = 0
    while i < n:
        if types[i] == "ALPHA" or (types[i] == "DIGIT" and i > 0 and types[i - 1] == "ALPHA"):
            j = i
            while j < n and (types[j] == "ALPHA" or (types[j] == "DIGIT" and j > i) or lower[j] in ("'", "-")):
                j += 1
            w = "".join(lower[i:j])
            word_start[i] = (j - i, w)
            word_end[j - 1] = (j - i, w)
            i = j
        else:
            i += 1
    out: list[list[str]] = []
    for i, ch in enumerate(chars):
        c = lower[i]
        p1 = lower[i - 1] if i > 0 else "<BOS>"
        p2 = lower[i - 2] if i > 1 else "<BOS>"
        n1 = lower[i + 1] if i + 1 < n else "<EOS>"
        n2 = lower[i + 2] if i + 2 < n else "<EOS>"
        f = [
            "BIAS", f"c={c}", f"c-1={p1}", f"c+1={n1}", f"c-2={p2}", f"c+2={n2}",
            f"c-1+c={p1}{c}", f"c+c+1={c}{n1}", f"c-2+c-1={p2}{p1}", f"c+1+c+2={n1}{n2}",
            f"tri={p1}{c}{n1}", f"t={types[i]}",
            f"t-1={types[i - 1] if i > 0 else 'BOS'}",
            f"t+1={types[i + 1] if i + 1 < n else 'EOS'}",
            f"tri-t={types[i - 1] if i > 0 else 'BOS'},{types[i]},{types[i + 1] if i + 1 < n else 'EOS'}",
        ]
        if i == 0:
            f.append("BOS")
        if i == n - 1:
            f.append("EOS")
        for code in LEXICON_MAP.get(c, ()):
            f.append(f"lex1={code}")
        for wlen in range(2, MAX_LEX_LEN + 1):
            if i + wlen <= n:
                w = "".join(lower[i:i + wlen])
                if w in LEXICON_MAP:
                    f.append(f"lexS={w}")
            if i - wlen + 1 >= 0:
                w = "".join(lower[i - wlen + 1:i + 1])
                if w in LEXICON_MAP:
                    f.append(f"lexE={w}")
        if i in word_start:
            wlen, w = word_start[i]
            f.append(f"wS={w}")
            f.append(f"wlen={min(wlen, 6)}")
        if i in word_end:
            _, w = word_end[i]
            f.append(f"wE={w}")
        elif types[i] in ("ALPHA", "DIGIT") and c in asciiset:
            f.append("inword=1")
        out.append(f)
    return out


class LinearChainCRF:
    def __init__(self, labels: list[str], feat_index: dict[str, int]):
        self.labels = labels
        self.feat_index = feat_index
        l = len(labels)
        self.W = np.zeros((len(feat_index), l), dtype=np.float64)
        self.A = np.zeros((l, l), dtype=np.float64)
        self.start = np.zeros(l, dtype=np.float64)
        self.end = np.zeros(l, dtype=np.float64)

    @classmethod
    def from_dict(cls, d: dict) -> "LinearChainCRF":
        obj = cls(d["labels"], d["feat_index"])
        obj.W = np.asarray(d["W"], dtype=np.float64)
        obj.A = np.asarray(d["A"], dtype=np.float64)
        obj.start = np.asarray(d["start"], dtype=np.float64)
        obj.end = np.asarray(d["end"], dtype=np.float64)
        return obj

    def viterbi(self, text: str) -> list[str]:
        if not text:
            return []
        idx = self.feat_index
        fi = [[idx[f] for f in fs if f in idx] for fs in features(text)]
        t, l = len(fi), len(self.labels)
        delta = np.full((t, l), -1e12)
        back = np.zeros((t, l), dtype=np.int32)
        emit0 = np.zeros(l)
        for i in fi[0]:
            emit0 += self.W[i]
        delta[0] = self.start + emit0
        for k in range(1, t):
            emit_k = np.zeros(l)
            for i in fi[k]:
                emit_k += self.W[i]
            scores = delta[k - 1][:, None] + self.A
            back[k] = np.argmax(scores, axis=0)
            delta[k] = scores[back[k], np.arange(l)] + emit_k
        path = [0] * t
        path[-1] = int(np.argmax(delta[-1] + self.end))
        for k in range(t - 1, 0, -1):
            path[k - 1] = int(back[k, path[k]])
        return [self.labels[p] for p in path]

    def predict(self, text: str) -> list[tuple[str, str]]:
        return bio_to_units(list(text), self.viterbi(text))


def _load_bundle(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or MODEL_PATH).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- 成分模型
@dataclass(frozen=True)
class Unit:
    text: str
    tag: str
    name: str

    def as_dict(self) -> dict[str, str]:
        return {"text": self.text, "tag": self.tag, "name": self.name}

    def __iter__(self):
        return iter((self.text, self.tag, self.name))

    def __str__(self) -> str:
        return f"{self.text}({self.name})"


class Parser:
    def __init__(self, model_path: str | Path | None = None):
        self.model = LinearChainCRF.from_dict(_load_bundle(model_path)["component"])

    def parse(self, text: str) -> list[Unit]:
        return [Unit(w, t, tag_name(t)) for w, t in self.model.predict(text)]

    def parse_many(self, texts: list[str]) -> list[list[Unit]]:
        return [self.parse(t) for t in texts]

    def texts(self, text: str) -> list[str]:
        return [u.text for u in self.parse(text)]

    def tags(self, text: str) -> list[str]:
        return [u.tag for u in self.parse(text)]

    def to_dicts(self, text: str) -> list[dict[str, str]]:
        return [u.as_dict() for u in self.parse(text)]

    def to_json(self, text: str, ensure_ascii: bool = False) -> str:
        return json.dumps(self.to_dicts(text), ensure_ascii=ensure_ascii)


# --------------------------------------------------------------------------- 分句模型
BOS, INS, OUT = "B-SENT", "I-SENT", "O"


def bio_to_sentences(text: str, bio: list[str]) -> list[str]:
    sents, cur, started = [], [], False
    for ch, lab in zip(text, bio):
        if lab == BOS:
            if started and cur:
                s = "".join(cur).strip()
                if s:
                    sents.append(s)
            cur, started = [ch], True
        elif started:
            cur.append(ch)
    if started and cur:
        s = "".join(cur).strip()
        if s:
            sents.append(s)
    return sents


class SentenceSplitter:
    def __init__(self, model_path: str | Path | None = None):
        self.model = LinearChainCRF.from_dict(_load_bundle(model_path)["split"])

    def split(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        return bio_to_sentences(text, self.model.viterbi(text))


# --------------------------------------------------------------------------- 搅乱器（娱乐玩法）
MODES = ("shuffle", "reverse", "rotate", "swap", "pairs")


def _default_units(text: str) -> list[Unit]:
    return _default_parser.parse(text)


def _reorder(items: list[Unit], mode: str, rng: random.Random) -> list[Unit]:
    n = len(items)
    if n <= 1:
        return list(items)
    a = list(items)
    if mode == "shuffle":
        rng.shuffle(a)
    elif mode == "reverse":
        a.reverse()
    elif mode == "rotate":
        k = rng.randint(1, n - 1)
        a = a[k:] + a[:k]
    elif mode == "swap":
        for _ in range(max(1, n // 2)):
            i, j = rng.sample(range(n), 2)
            a[i], a[j] = a[j], a[i]
    elif mode == "pairs":
        i = 0
        while i + 1 < n:
            a[i], a[i + 1] = a[i + 1], a[i]
            i += 2
    else:
        raise ValueError(f"未知模式 {mode}，可选：{', '.join(MODES)}")
    return a


def scramble(text: str, mode: str = "shuffle", seed: int | None = None,
             keep_punct: bool = True, keep_space: bool | None = None) -> str:
    if not text or not text.strip():
        return text
    units = _default_units(text)
    if not units:
        return text
    rng = random.Random(seed)
    spaced = (" " in text) if keep_space is None else keep_space
    items = [u for u in units if u.tag != "PUNCT"] if keep_punct else list(units)
    tail = [u for u in units if u.tag == "PUNCT"] if keep_punct else []
    mixed = _reorder(items, mode, rng)
    if mixed == items and len(items) > 1:
        mixed = _reorder(items, "rotate", rng)
    return (" " if spaced else "").join(u.text for u in mixed + tail)


def retort(text: str, seed: int | None = None) -> str:
    return scramble(text, mode="reverse", seed=seed)


# --------------------------------------------------------------------------- 单例便捷函数
_default_parser: Parser | None = None
_default_splitter: SentenceSplitter | None = None


def analyze(text: str) -> list[Unit]:
    global _default_parser
    if _default_parser is None:
        _default_parser = Parser()
    return _default_parser.parse(text)


def split_sentences(text: str) -> list[str]:
    global _default_splitter
    if _default_splitter is None:
        _default_splitter = SentenceSplitter()
    return _default_splitter.split(text)


__all__ = [
    "Unit", "Parser", "analyze", "SentenceSplitter", "split_sentences",
    "LinearChainCRF", "scramble", "retort", "MODES", "TAGS", "LEXICONS",
    "tag_name", "MODEL_PATH", "__version__",
]
