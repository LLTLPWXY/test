from dataclasses import dataclass, field
from enum import Enum


class Genre(str, Enum):
    NOVEL = "小说"
    PHILOSOPHY = "哲学"
    OPERA = "戏曲"
    DIVINATION = "卜筮"


@dataclass
class BookMeta:
    work_name_cn: str
    work_name_en: str
    genre: Genre
    era: str
    author: str
    philosophical_stance: str
    emotional_tenor: str
    common_imageries: list[str] = field(default_factory=list)
    sentiment_notes: str = ""
    key: str = ""


BOOK_KNOWLEDGE: dict[str, BookMeta] = {
    "hongloumeng": BookMeta(
        work_name_cn="红楼梦",
        work_name_en="Dream of the Red Chamber",
        genre=Genre.NOVEL,
        era="清代",
        author="曹雪芹",
        philosophical_stance="佛道思想渗透，批判封建礼教，以'梦'喻人生虚幻",
        emotional_tenor="悲凉为底色，盛衰对比中偶有温情，整体倾向哀婉",
        common_imageries=["落花", "流水", "秋雨", "镜花水月", "玉石", "梦", "雪"],
        sentiment_notes="人物命运多悲剧，neutral/negative 为主；宴会赏花等场景偶有 positive",
        key="hongloumeng",
    ),
    "sanguo": BookMeta(
        work_name_cn="三国演义",
        work_name_en="Romance of the Three Kingdoms",
        genre=Genre.NOVEL,
        era="元末明初",
        author="罗贯中",
        philosophical_stance="忠义为本，历史循环论，英雄主义",
        emotional_tenor="慷慨悲壮，战乱流离中见忠义气节",
        common_imageries=["金戈", "铁马", "烽火", "赤壁", "桃园", "长坂坡"],
        sentiment_notes="战争场景 negative/neutral；英雄气概 positive；政治谋略 neutral",
        key="sanguo",
    ),
    "shuihu": BookMeta(
        work_name_cn="水浒传",
        work_name_en="Water Margin",
        genre=Genre.NOVEL,
        era="元末明初",
        author="施耐庵",
        philosophical_stance="官逼民反，替天行道，侠义精神",
        emotional_tenor="豪迈中带悲愤，反抗与压迫交替",
        common_imageries=["梁山", "酒", "刀枪", "山林", "聚义厅"],
        sentiment_notes="官逼民反场景 negative/angry；兄弟聚义 positive；落草为寇 sad",
        key="shuihu",
    ),
    "xiyouji": BookMeta(
        work_name_cn="西游记",
        work_name_en="Journey to the West",
        genre=Genre.NOVEL,
        era="明代",
        author="吴承恩",
        philosophical_stance="佛道融合，修心证道，以神话喻修行",
        emotional_tenor="奇幻幽默为主，间有修行苦难之叹",
        common_imageries=["悟空", "八十一难", "西天", "花果山", "紧箍咒"],
        sentiment_notes="降妖除魔场景 tense/fearful；师徒情深 positive；修行苦旅 neutral/sad",
        key="xiyouji",
    ),
    "xixiangji": BookMeta(
        work_name_cn="西厢记",
        work_name_en="Romance of the Western Chamber",
        genre=Genre.OPERA,
        era="元代",
        author="王实甫",
        philosophical_stance="反礼教，歌颂自由爱情，尊重人性",
        emotional_tenor="浪漫炽烈，相思离别交替，结局圆满",
        common_imageries=["明月", "花影", "琴声", "红娘", "书信"],
        sentiment_notes="爱情场景 happy/positive；相思 sad；离别 fearful/sad",
        key="xixiangji",
    ),
    "lunyu": BookMeta(
        work_name_cn="论语",
        work_name_en="The Analects",
        genre=Genre.PHILOSOPHY,
        era="春秋战国",
        author="孔子及其弟子",
        philosophical_stance="儒家核心：仁、义、礼、智、信，内圣外王",
        emotional_tenor="平和敦厚，以理节情，喜怒哀乐发而皆中节",
        common_imageries=["君子", "小人", "礼乐", "仁义", "松柏"],
        sentiment_notes="论道 neutral；褒扬君子 positive；感叹世道 sad/negative",
        key="lunyu",
    ),
    "laozi": BookMeta(
        work_name_cn="老子",
        work_name_en="Tao Te Ching",
        genre=Genre.PHILOSOPHY,
        era="春秋战国",
        author="老子 (李耳)",
        philosophical_stance="道法自然，无为而治，柔弱胜刚强，反者道之动",
        emotional_tenor="超然淡泊，以'虚静'为根，反世俗价值的情感取向",
        common_imageries=["水", "谷", "婴儿", "玄牝", "道", "无为"],
        sentiment_notes="'无为''柔弱'趋向 neutral；'小国寡民'理想 positive；批判乱世 sad",
        key="laozi",
    ),
    "yijing": BookMeta(
        work_name_cn="易经",
        work_name_en="I Ching / Book of Changes",
        genre=Genre.DIVINATION,
        era="西周至春秋",
        author="伏羲、文王、孔子（传统说法）",
        philosophical_stance="阴阳辩证，变易不息，天人感应",
        emotional_tenor="象征性语言，极简极奥，情感附生于爻辞之象",
        common_imageries=["龙", "乾", "坤", "九", "六", "元亨利贞", "吉凶悔吝"],
        sentiment_notes="'吉'不直接=positive（更多是'顺势而为'）；'凶'不直接=negative（警示而非绝望）",
        key="yijing",
    ),
    "caigentan": BookMeta(
        work_name_cn="菜根谭",
        work_name_en="Vegetable Roots Discourse",
        genre=Genre.PHILOSOPHY,
        era="明代",
        author="洪应明",
        philosophical_stance="儒释道三家融合，以内省修身为主，看透世态",
        emotional_tenor="世态炎凉中的豁达，看破红尘后的淡泊，偶有愤世之叹",
        common_imageries=["菜根", "松柏", "流水", "清风", "明月", "浮云"],
        sentiment_notes="愤世嫉俗 negative/sad；豁达淡泊 neutral；修身自得 positive",
        key="caigentan",
    ),
    "wangyangming": BookMeta(
        work_name_cn="王阳明/传习录",
        work_name_en="Instructions for Practical Living",
        genre=Genre.PHILOSOPHY,
        era="明代",
        author="王阳明及其弟子",
        philosophical_stance="心学：致良知，知行合一，心即理",
        emotional_tenor="自信笃定，以心证道，偶尔忧世",
        common_imageries=["心", "良知", "格物", "知行", "天理"],
        sentiment_notes="论心性 neutral；致良知 positive；忧虑世事 sad",
        key="wangyangming",
    ),
    "daxue": BookMeta(
        work_name_cn="大学",
        work_name_en="The Great Learning",
        genre=Genre.PHILOSOPHY,
        era="春秋战国",
        author="曾子（儒家经典）",
        philosophical_stance="儒家修身治国：明明德，亲民，止于至善",
        emotional_tenor="庄重严肃，以弘道为己任",
        common_imageries=["明德", "亲民", "至善", "格物", "修身", "齐家", "治国", "平天下"],
        sentiment_notes="论道 neutral；宏愿 positive；警醒世风 sad",
        key="daxue",
    ),
}


for key in BOOK_KNOWLEDGE:
    BOOK_KNOWLEDGE[key].key = key
