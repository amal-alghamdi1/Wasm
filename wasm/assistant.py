"""المساعد الذكي لدليل الزائر والنحال.


يشتغل بطريقتين:
1. إذا فيه مفتاح Gemini في إعدادات Streamlit (secrets) يستخدم نموذج لغوي.
2. إذا ما فيه، يدور على أقرب سؤال في ملف data/faq.csv.
"""
from __future__ import annotations

import difflib
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

SYSTEM_PROMPT = (
    "أنت مساعد تطبيق «وَسم» لنحالي وزوار منطقة الباحة في السعودية. "
    "رد بالعربي بلهجة سعودية بسيطة وباختصار (3 جمل تقريبًا). "
    "إذا السؤال طبي أو خطير انصح بالجهة المختصة. إذا ما تعرف الجواب قل ما أعرف. "
    "هذي معلومات من التطبيق تقدر تعتمد عليها:\n{context}"
)


def load_faq() -> pd.DataFrame:
    return pd.read_csv(DATA / "faq.csv")


def _norm(word: str) -> str:
    """توحيد الكتابة: الهمزات والتاء المربوطة والألف المقصورة و«ال» التعريف."""
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ة", "ه"), ("ى", "ي")):
        word = word.replace(a, b)
    if word.startswith("ال") and len(word) > 4:
        word = word[2:]
    return word


def faq_answer(question: str, faq: pd.DataFrame) -> str:
    words = [_norm(w) for w in question.replace("؟", " ").split() if len(w) > 1]
    best_score, best_answer = 0.0, None
    for _, row in faq.iterrows():
        keys = [_norm(k) for k in str(row["keywords"]).split()]
        score = 0.0
        for w in words:
            m = difflib.get_close_matches(w, keys, n=1, cutoff=0.75)
            if m:
                score += 1
        if score > best_score:
            best_score, best_answer = score, row["answer"]
    if best_answer is None:
        return "ما لقيت جواب لهالسؤال. جرب تسأل عن أنواع العسل أو الفاروا أو متى ينقل النحال أو زيارة المناحل."
    return best_answer


def build_context(apiaries: pd.DataFrame, calendar: pd.DataFrame) -> str:
    lines = ["مواسم الإزهار (مبدئية):"]
    for _, r in calendar.iterrows():
        lines.append(f"- {r['tree']} في {r['sector']}: الأشهر {r['months']}")
    lines.append("المناحل في الخريطة (بيانات تجريبية):")
    for _, r in apiaries.iterrows():
        lines.append(f"- {r['name']} ({r['sector']}): عسل {r['honey']}، الموسم {r['season']}، يستقبل زوار: {r['visits']}")
    return "\n".join(lines)


def llm_answer(question: str, context: str, api_key: str, model: str = "gemini-2.0-flash") -> str:
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT.format(context=context)}]},
        "contents": [{"role": "user", "parts": [{"text": question}]}],
    }
    r = requests.post(GEMINI_URL.format(model=model), params={"key": api_key}, json=body, timeout=30)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def answer(question: str, faq: pd.DataFrame, context: str, api_key: str | None, model: str) -> tuple[str, str]:
    """يرجع (الجواب، المصدر)."""
    if api_key:
        try:
            return llm_answer(question, context, api_key, model), "نموذج لغوي"
        except Exception:
            pass  # إذا فشل نرجع للأسئلة الجاهزة
    return faq_answer(question, faq), "الأسئلة الشائعة"
