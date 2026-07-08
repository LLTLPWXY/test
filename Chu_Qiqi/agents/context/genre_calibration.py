from dataclasses import dataclass

from .book_knowledge import Genre


@dataclass
class GenrePrior:
    bias_toward: str
    expressiveness: str
    keyword_weight: float
    imagery_weight: float
    note: str


GENRE_PRIORS: dict[Genre, GenrePrior] = {
    Genre.PHILOSOPHY: GenrePrior(
        bias_toward="neutral",
        expressiveness="含蓄/说理/反讽/超然——显性情感词极少，情感隐含于逻辑推演和境界评判中",
        keyword_weight=0.3,
        imagery_weight=0.7,
        note="哲学文本中'乐'可能是'知足之乐'(neutral)而非'欢愉'(positive)；'悲'可能是'悲天悯人'(sad)而非'绝望'(negative)",
    ),
    Genre.NOVEL: GenrePrior(
        bias_toward="variable",
        expressiveness="叙事/对话/描写/心理——情感通过人物行为、对话和情节自然地传递",
        keyword_weight=0.7,
        imagery_weight=0.3,
        note="小说的情感嵌在叙事中，显性情感词较为可信；注意区分叙述者情感与人物情感",
    ),
    Genre.OPERA: GenrePrior(
        bias_toward="intense",
        expressiveness="诗化抒情/夸张铺陈——情感表达直接且强烈，意象多为修辞装饰而非情感载体",
        keyword_weight=0.9,
        imagery_weight=0.1,
        note="戏曲情感高度外化，唱词直接传达情绪；意象（明月、花影）多为程式化符号",
    ),
    Genre.DIVINATION: GenrePrior(
        bias_toward="neutral",
        expressiveness="象征/隐喻/多义——语言高度象征，一字多解，情感依赖于解读框架",
        keyword_weight=0.1,
        imagery_weight=0.9,
        note="'吉'不直接等于 positive（更多是'条件成熟、顺势而为'）；'凶'不直接等于 negative（警示性语言，引导避凶趋吉）",
    ),
}
