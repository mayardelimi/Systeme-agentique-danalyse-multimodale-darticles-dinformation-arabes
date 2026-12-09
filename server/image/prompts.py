"""Prompts CLIP par catégorie. Mêmes labels que le classifieur de texte."""

CATEGORY_PROMPTS = {
    "sports": [
        "a photo of football players on a pitch",
        "an athlete competing in a stadium",
        "a basketball or tennis match",
        "a runner on a track",
        "صورة لاعبين في ملعب رياضي",
    ],
    "finance": [
        "a photo of a stock market screen",
        "banknotes and coins",
        "a business meeting in an office",
        "a graph of stock prices and economic growth",
        "a bank building or a financial district",
        "money, a calculator and documents",
        "صورة بورصة وأسواق مالية",
    ],
    "medical": [
        "a doctor in a hospital",
        "medical equipment and syringes",
        "a nurse caring for a patient",
        "a laboratory with test tubes and a microscope",
        "صورة مستشفى وأطباء",
    ],
    "politics": [
        "politicians at a podium",
        "a parliament session",
        "national flags at a summit",
        "a president shaking hands with a leader",
        "صورة مؤتمر سياسي",
    ],
    "religion": [
        "a mosque and worshippers praying",
        "the Quran and prayer",
        "pilgrims around the Kaaba",
        "صورة مسجد ومصلين",
    ],
    "culture": [
        "an art exhibition or museum",
        "a traditional festival or concert",
        "actors on a theatre stage",
        "a painting or a sculpture",
        "a historical monument or an ancient site",
        "books in a library",
        "صورة مهرجان ثقافي",
    ],
    "tech": [
        "a smartphone or computer",
        "a robot or electronic circuit",
        "a laptop with code on the screen",
        "a smartphone screen showing an app",
        "a data center with servers",
        "artificial intelligence and a futuristic digital concept",
        "صورة هاتف وتقنية",
    ],
}

# Classes génériques : si elles dominent, la cohérence sera « indéterminée ».
# Prompts volontairement précis : ne PAS y mettre "landscape" ou "stock photo",
# ils attirent des photos de stades, de monuments, etc.
GENERIC_PROMPTS = {
    "generic:portrait": [
        "a close-up portrait of a person's face",
        "a passport style headshot",
    ],
    "generic:logo": [
        "a logo on a plain white background",
        "a flat vector graphic icon",
    ],
    "generic:archive": [
        "an old black and white photograph",
        "a blurry old scanned photo",
    ],
    "generic:document": [
        "a scanned page of a printed document",
        "a page of printed text on white paper",
    ],
}

ALL_PROMPTS = {**CATEGORY_PROMPTS, **GENERIC_PROMPTS}
