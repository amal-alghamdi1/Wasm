"""ميزة «متى أنقل»: تجمع توقعات الطقس مع تقويم الإزهار وتطلع توصية للنحال.

"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# حدود الطقس (عدّلوها بعد كلام النحالين)
COLD_RISK_C = 10      # أقل حرارة تحت هذا = خطر برد على النحل
COLD_DANGER_C = 6     # أقل حرارة تحت هذا = خطر شديد
HEAT_RISK_C = 40      # أعلى حرارة فوق هذا = خطر حر
WIND_RISK_KMH = 40    # رياح أقوى من هذا تأثر على طيران النحل
HEAVY_RAIN_MM = 20    # مطر يومي أكثر من هذا = يوم صعب


def load_locations() -> pd.DataFrame:
    return pd.read_csv(DATA / "locations.csv")


def load_calendar() -> pd.DataFrame:
    cal = pd.read_csv(DATA / "flowering_calendar.csv")
    cal["months"] = cal["months"].astype(str).apply(lambda s: [int(m) for m in s.split("|") if m])
    return cal


def blooming_now(calendar: pd.DataFrame, sector: str, month: int) -> list[str]:
    """الأشجار اللي تزهر في هذا القطاع وهذا الشهر."""
    rows = calendar[(calendar["sector"] == sector) & calendar["months"].apply(lambda ms: month in ms)]
    return rows["tree"].tolist()


def fetch_forecast(lat: float, lon: float, days: int = 7) -> pd.DataFrame:
    """يسحب توقعات الطقس اليومية من Open-Meteo (مجاني وبدون مفتاح)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_min,temperature_2m_max,precipitation_sum,wind_speed_10m_max",
        "timezone": "Asia/Riyadh",
        "forecast_days": days,
    }
    r = requests.get(OPEN_METEO_URL, params=params, timeout=15)
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "tmin": d["temperature_2m_min"],
        "tmax": d["temperature_2m_max"],
        "rain": d["precipitation_sum"],
        "wind": d["wind_speed_10m_max"],
    })


def sample_forecast(sector: str, days: int = 7, start: dt.date | None = None) -> pd.DataFrame:
    """توقعات تجريبية تُستخدم إذا ما فيه إنترنت وقت العرض. ليست بيانات حقيقية."""
    start = start or dt.date.today()
    winter = start.month in (11, 12, 1, 2, 3)
    if sector == "سراة":
        base_min, base_max = (7.0, 19.0) if winter else (16.0, 28.0)
    else:
        base_min, base_max = (19.0, 30.0) if winter else (27.0, 39.0)
    rows = []
    for i in range(days):
        dip = -3.0 if i in (3, 4) else 0.0  # موجة برد تجريبية في منتصف الأسبوع
        rows.append({
            "date": pd.Timestamp(start + dt.timedelta(days=i)),
            "tmin": base_min + dip + (i % 2) * 0.5,
            "tmax": base_max + dip,
            "rain": 0.0,
            "wind": 18.0,
        })
    return pd.DataFrame(rows)


@dataclass
class SiteAssessment:
    name: str
    sector: str
    min_temp: float
    max_temp: float
    blooming: list[str]
    score: float
    risks: list[str] = field(default_factory=list)


def assess_site(row: pd.Series, forecast: pd.DataFrame, calendar: pd.DataFrame, month: int) -> SiteAssessment:
    tmin = float(forecast["tmin"].min())
    tmax = float(forecast["tmax"].max())
    bloom = blooming_now(calendar, row["sector"], month)

    score = 0.0
    risks: list[str] = []
    # الزهر أهم شي: كل شجرة تزهر تزيد الدرجة
    score += 3.0 * len(bloom)
    if not bloom:
        risks.append("ما فيه إزهار معروف هالشهر")
    # البرد
    if tmin < COLD_DANGER_C:
        score -= 6
        risks.append(f"برد شديد متوقع ({tmin:.0f}°م)")
    elif tmin < COLD_RISK_C:
        score -= 3
        risks.append(f"برد متوقع ({tmin:.0f}°م)")
    # الحر
    if tmax > HEAT_RISK_C:
        score -= 3
        risks.append(f"حر شديد متوقع ({tmax:.0f}°م)")
    # الرياح والمطر الغزير
    windy = int((forecast["wind"] > WIND_RISK_KMH).sum())
    if windy:
        score -= 0.5 * windy
        risks.append(f"رياح قوية في {windy} أيام")
    heavy = int((forecast["rain"] > HEAVY_RAIN_MM).sum())
    if heavy:
        score -= 0.5 * heavy
        risks.append(f"مطر غزير في {heavy} أيام")

    return SiteAssessment(row["name"], row["sector"], tmin, tmax, bloom, round(score, 1), risks)


@dataclass
class Recommendation:
    action: str          # "ابق" أو "انقل"
    target: str | None
    reasons: list[str]
    table: pd.DataFrame


def recommend(current_site: str, assessments: list[SiteAssessment]) -> Recommendation:
    by_name = {a.name: a for a in assessments}
    cur = by_name[current_site]
    best = max(assessments, key=lambda a: a.score)

    table = pd.DataFrame([{
        "الموقع": a.name,
        "القطاع": a.sector,
        "أقل حرارة (°م)": round(a.min_temp, 1),
        "أعلى حرارة (°م)": round(a.max_temp, 1),
        "يزهر الآن": "، ".join(a.blooming) or "—",
        "المخاطر": "، ".join(a.risks) or "—",
        "الدرجة": a.score,
    } for a in sorted(assessments, key=lambda a: a.score, reverse=True)])

    cur_in_danger = cur.min_temp < COLD_RISK_C or not cur.blooming
    if cur_in_danger and best.name != cur.name and best.score - cur.score >= 2:
        reasons = []
        if cur.min_temp < COLD_RISK_C:
            reasons.append(f"أقل حرارة متوقعة في {cur.name} هالأسبوع {cur.min_temp:.0f}°م، وهذا برد يضر النحل.")
        if not cur.blooming:
            reasons.append(f"ما فيه إزهار معروف في {cur.sector} هالشهر، فالنحل ما بيلقى غذاء كافي.")
        if best.blooming:
            reasons.append(f"في {best.name} يزهر الآن: {'، '.join(best.blooming)}.")
        reasons.append(f"أقل حرارة متوقعة في {best.name} {best.min_temp:.0f}°م.")
        return Recommendation("انقل", best.name, reasons, table)

    reasons = [f"الطقس في {cur.name} مناسب هالأسبوع (أقل حرارة {cur.min_temp:.0f}°م)."]
    if cur.blooming:
        reasons.append(f"ويزهر عندك الآن: {'، '.join(cur.blooming)}.")
    if cur.risks:
        reasons.append("انتبه: " + "، ".join(cur.risks) + ".")
    return Recommendation("ابق", None, reasons, table)
