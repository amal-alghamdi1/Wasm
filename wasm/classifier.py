"""ميزة «افحص خليتك»: تحمّل النموذج المدرَّب في Colab وتفحص صورة النحل.

"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "bee_model.keras"
LABELS_PATH = MODEL_DIR / "labels.json"


def model_available() -> bool:
    return MODEL_PATH.exists() and LABELS_PATH.exists()


def load_model():
    """يرجع (النموذج، الإعدادات). يحتاج tensorflow."""
    import tensorflow as tf  # نستورده هنا عشان التطبيق يشتغل حتى لو ما فيه نموذج

    model = tf.keras.models.load_model(MODEL_PATH)
    cfg = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return model, cfg


def predict(model, cfg: dict, image: Image.Image) -> dict:
    """يرجع احتمال وجود الفاروا ونتيجة مفهومة."""
    h, w = cfg.get("img_size", [224, 224])
    img = image.convert("RGB").resize((w, h))
    x = np.asarray(img, dtype="float32")[None, ...]  # النموذج نفسه يسوي التطبيع
    p_varroa = float(model.predict(x, verbose=0).ravel()[0])
    threshold = float(cfg.get("threshold", 0.5))
    infected = p_varroa >= threshold
    return {
        "p_varroa": p_varroa,
        "infected": infected,
        "label": cfg["classes"][1] if infected else cfg["classes"][0],
    }


ADVICE_INFECTED = [
    "افحص باقي البراويز في نفس الخلية، وشوف إذا فيه نقط بنية على ظهر النحل أو أجنحة مشوهة.",
    "اعزل الخلية المشتبه فيها عن باقي الخلايا قدر الإمكان.",
    "تواصل مع مرشد زراعي أو جمعية النحالين في الباحة عشان العلاج المناسب.",
    "عِد الفحص بعد أسبوع وسجل النتيجة.",
]
ADVICE_HEALTHY = [
    "ما ظهرت علامات فاروا في هالصورة.",
    "كرر الفحص كل أسبوعين، وصور أكثر من برواز عشان تكون النتيجة أدق.",
]
