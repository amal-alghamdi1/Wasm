"""وَسم: الوقاية والسلامة للمناحل — النموذج الأولي لهاكاثون ذكاء الباحة.

للتشغيل على الجهاز:
    pip install -r requirements.txt
    streamlit run app.py
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image

from wasm import assistant, classifier, relocation

st.set_page_config(page_title="وَسم | الوقاية والسلامة للمناحل", page_icon="🐝", layout="wide")

# اتجاه الصفحة من اليمين لليسار
st.markdown(
    """
    <style>
    .stApp, .block-container, [data-testid="stSidebar"] { direction: rtl; text-align: right; }
    [data-testid="stMetricValue"], [data-testid="stTable"] { direction: rtl; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_static():
    return (
        relocation.load_locations(),
        relocation.load_calendar(),
        pd.read_csv("data/apiaries.csv"),
        assistant.load_faq(),
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_forecast(lat: float, lon: float, sector: str):
    """يرجع (التوقعات، هل هي حقيقية)."""
    try:
        return relocation.fetch_forecast(lat, lon), True
    except Exception:
        return relocation.sample_forecast(sector), False


@st.cache_resource(show_spinner="نحمّل نموذج الفحص...")
def get_model():
    return classifier.load_model()


locations, calendar, apiaries, faq = load_static()

st.title("🐝 وَسم")
st.caption("الوقاية والسلامة للمناحل — منطقة الباحة")

tab_move, tab_check, tab_visit = st.tabs(["متى أنقل", "افحص خليتك", "دليل الزائر"])

# ───────────────────────── متى أنقل ─────────────────────────
with tab_move:
    st.subheader("متى أنقل خلاياي ولوين؟")
    c1, c2 = st.columns(2)
    current = c1.selectbox("وين خلاياك الحين؟", locations["name"].tolist())
    month = c2.selectbox(
        "الشهر",
        list(range(1, 13)),
        index=dt.date.today().month - 1,
        format_func=lambda m: ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو",
                               "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"][m - 1],
    )

    if st.button("اعطني التوصية", type="primary"):
        assessments, temps, all_live = [], [], True
        with st.spinner("نسحب توقعات الطقس للسراة وتهامة..."):
            for _, row in locations.iterrows():
                fc, live = get_forecast(row["lat"], row["lon"], row["sector"])
                all_live &= live
                assessments.append(relocation.assess_site(row, fc, calendar, month))
                temps.append(fc.assign(الموقع=row["name"]))

        rec = relocation.recommend(current, assessments)
        if rec.action == "انقل":
            st.error(f"ننصحك تنقل خلاياك إلى **{rec.target}**")
        else:
            st.success(f"ننصحك تبقى في **{current}** هالأسبوع")
        for r in rec.reasons:
            st.write("• " + r)

        if not all_live:
            st.warning("ما قدرنا نوصل لتوقعات الطقس، فالأرقام هنا تجريبية للعرض فقط.")

        st.markdown("#### أقل حرارة متوقعة في الأيام الجاية")
        chart = pd.concat(temps).pivot(index="date", columns="الموقع", values="tmin")
        st.line_chart(chart)

        st.markdown("#### مقارنة المواقع")
        st.dataframe(rec.table, hide_index=True, use_container_width=True)
        st.caption("تقويم الإزهار مبدئي ويتحدث بعد مقابلات النحالين. مصدر الطقس: Open-Meteo.")

# ───────────────────────── افحص خليتك ─────────────────────────
with tab_check:
    st.subheader("افحص خليتك من صورة")
    st.write("صوّر النحل على البرواز من قريب وبإضاءة واضحة، وارفع الصورة.")
    up = st.file_uploader("صورة النحل", type=["jpg", "jpeg", "png"])

    if not classifier.model_available():
        st.info("نموذج الفحص لسا ما انرفع. بعد التدريب في Colab ارفعوا `bee_model.keras` و `labels.json` في مجلد `model`.")
    elif up is not None:
        img = Image.open(up)
        st.image(img, width=320)
        try:
            model, cfg = get_model()
            res = classifier.predict(model, cfg, img)
            pct = res["p_varroa"] * 100
            if res["infected"]:
                st.error(f"فيه احتمال وجود فاروا: {pct:.0f}%")
                advice = classifier.ADVICE_INFECTED
            else:
                st.success(f"الصورة سليمة غالبًا (احتمال الفاروا {pct:.0f}%)")
                advice = classifier.ADVICE_HEALTHY
            st.markdown("**وش تسوي الحين:**")
            for a in advice:
                st.write("• " + a)
            st.caption("هذا فحص مبدئي يساعد النحال، وما يغني عن رأي المختص.")
        except Exception as e:
            st.error(f"صار خطأ في تحميل النموذج: {e}")

# ───────────────────────── دليل الزائر ─────────────────────────
with tab_visit:
    st.subheader("اكتشف مناحل الباحة وعسلها")
    month_now = dt.date.today().month
    bloom_rows = calendar[calendar["months"].apply(lambda ms: month_now in ms)]
    if len(bloom_rows):
        st.write("**يزهر هالشهر:** " + "، ".join(f"{r.tree} في {r.sector}" for r in bloom_rows.itertuples()))

    f1, f2 = st.columns(2)
    honey = f1.multiselect("نوع العسل", sorted(apiaries["honey"].unique()), default=sorted(apiaries["honey"].unique()))
    only_visits = f2.checkbox("بس المناحل اللي تستقبل زوار")
    view = apiaries[apiaries["honey"].isin(honey)]
    if only_visits:
        view = view[view["visits"] == "نعم"]

    view = view.assign(color=view["near_park"].map({"نعم": [220, 80, 40, 200], "لا": [245, 170, 20, 200]}))
    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(latitude=19.85, longitude=41.35, zoom=8.3),
        layers=[pdk.Layer("ScatterplotLayer", data=view, get_position="[lon, lat]",
                          get_fill_color="color", get_radius=1500, pickable=True)],
        tooltip={"text": "{name}\nعسل {honey}\nالموسم: {season}\nيستقبل زوار: {visits}"},
    ))
    st.caption("البرتقالي الغامق = منحل قريب من متنزه. البيانات الحالية تجريبية.")

    near = view[view["near_park"] == "نعم"]
    if len(near):
        st.warning("⚠️ مناحل قريبة من متنزهات: " + "، ".join(near["name"]) +
                   ". انتبهوا للأطفال ولا تقربون من الخلايا.")

    st.markdown("#### اسأل عن عسل الباحة")
    q = st.text_input("سؤالك", placeholder="مثلًا: وش الفرق بين عسل السدر والسمر؟")
    if q:
        try:  # إذا ما فيه ملف secrets، Streamlit يطلع خطأ، فنتجاهله
            key = st.secrets.get("GEMINI_API_KEY")
            model_name = st.secrets.get("GEMINI_MODEL", "gemini-2.5-flash")
        except Exception:
            key, model_name = None, ""
        ctx = assistant.build_context(apiaries, calendar)
        ans, src = assistant.answer(q, faq, ctx, key, model_name)
        st.write(ans)
        st.caption(f"المصدر: {src}")
