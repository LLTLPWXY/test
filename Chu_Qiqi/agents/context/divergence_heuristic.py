BOOK_DIVERGENCE_RATE: dict[str, float] = {
    "caigentan": 0.23,
    "laozi": 0.18,
    "yijing": 0.19,
    "wangyangming": 0.16,
    "daxue": 0.12,
    "lunyu": 0.14,
    "shuihu": 0.15,
    "sanguo": 0.13,
    "xixiangji": 0.14,
    "hongloumeng": 0.11,
    "xiyouji": 0.10,
}


def prefilter_pair(zh_text: str, en_text: str, source_book: str) -> tuple[bool, list[str]]:
    signals = []
    if zh_text and en_text:
        ratio = len(en_text) / max(len(zh_text), 1)
        if ratio > 2.5 or ratio < 0.8:
            signals.append("translation_skew")
    rate = BOOK_DIVERGENCE_RATE.get(source_book, 0.15)
    if rate > 0.18:
        signals.append("high_div_book")
    return len(signals) >= 1, signals
