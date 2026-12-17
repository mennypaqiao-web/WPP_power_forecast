import io
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from icing import (
    SITE_TZ,
    IcingParams,
    air_density,
    apply_icing,
    check_weather,
    fetch_open_meteo,
    icing_alerts,
    icing_model,
    icing_summary,
    wind_at_hub,
)

st.set_page_config(page_title="Прогноз мощности ВЭС", page_icon="⚡", layout="wide")
st.title("⚡ Прогноз мощности ветряной электростанции")
st.write(
    """
    Прогноз выработки ВЭС на 5 суток по прогнозу погоды Open-Meteo и кривой мощности
    ВЭУ, с прогнозом обледенения лопастей и сигналами о его ожидаемом начале.
    """
)

MODELS = {
    "Лучший доступный (best_match)": "best_match",
    "ECMWF IFS": "ecmwf_ifs025",
    "DWD ICON": "icon_seamless",
    "NOAA GFS": "gfs_seamless",
}
HUB_HEIGHT = 105  # м, высота ступицы ВЭУ GW 171/6250H на ВЭС «Хромтау»
LEVEL_BOX = {1: st.info, 2: st.warning, 3: st.error}
T = "Время (UTC+5)"


# ---------------------------------------------------------------------------
# Расчётные функции
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner="Загрузка прогноза погоды…")
def get_weather(lat, lon, model, hour_key):
    # hour_key — чтобы кэш обновлялся не реже раза в час
    return fetch_open_meteo(lat, lon, days=6, model=model)


def load_power_table_from_df(df_raw):
    header_row_index = -1
    for i, row in df_raw.iterrows():
        if any(pd.notna(c) and str(c).strip() == "Скорость ветра (м/с)" for c in row):
            header_row_index = i
            break
    if header_row_index == -1:
        raise ValueError("Не удалось найти строку с заголовками 'Скорость ветра (м/с)' в файле.")

    header_row = df_raw.iloc[header_row_index]
    parts = []
    for col_idx in range(len(header_row)):
        if pd.notna(header_row.iloc[col_idx]) and str(header_row.iloc[col_idx]).strip() == "Скорость ветра (м/с)":
            if (
                col_idx + 1 < len(df_raw.columns)
                and pd.notna(header_row.iloc[col_idx + 1])
                and str(header_row.iloc[col_idx + 1]).strip() == "Мощность (кВт)"
            ):
                t = df_raw.iloc[header_row_index + 1:, [col_idx, col_idx + 1]].copy()
                t.columns = ["Скорость ветра (м/с)", "Мощность (кВт)"]
                parts.append(t)
    if not parts:
        raise ValueError("Не удалось найти ни одной пары столбцов 'Скорость ветра (м/с)' и 'Мощность (кВт)'.")

    df = pd.concat(parts, ignore_index=True)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna().sort_values("Скорость ветра (м/с)").reset_index(drop=True)


def calculate_power(wind, power_df, wind_actual=None):
    """
    Мощность одной ВЭУ по кривой.
    wind — ветер для чтения кривой (с поправкой на плотность),
    wind_actual — фактический ветер: по нему проверяются пуск и останов
    ВЭУ (вне диапазона таблицы — 0). ВЭУ отключается по реальному ветру,
    а не по пересчитанному.
    """
    v = power_df["Скорость ветра (м/с)"].to_numpy()
    p = power_df["Мощность (кВт)"].to_numpy()
    w = np.asarray(wind, dtype=float)
    wa = w if wind_actual is None else np.asarray(wind_actual, dtype=float)
    out = np.interp(w, v, p)
    out[(wa < v.min()) | (wa > v.max()) | ~np.isfinite(w) | ~np.isfinite(wa)] = 0.0
    return out


def to_excel_bytes(df, alerts, use_icing):
    exp = df.copy()
    exp[T] = exp[T].dt.tz_localize(None)
    agg = dict(
        Средний_ветер_м_с=("Ветер_ступица_м_с", "mean"),
        Выработка_без_льда_МВт_ч=("Общая_мощность_кВт", lambda s: s.sum() / 1000),
    )
    if use_icing:
        agg["Выработка_с_учётом_льда_МВт_ч"] = ("Мощность_с_учётом_льда_кВт", lambda s: s.sum() / 1000)
        agg["Машино_часы_остановов_по_льду"] = ("Доля_ВЭУ_в_останове", lambda s: s.sum() * n_avail)
    daily = exp.groupby(exp[T].dt.date).agg(**agg).reset_index().rename(columns={T: "Дата"})

    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        exp.to_excel(w, index=False, sheet_name="Почасовой прогноз")
        daily.to_excel(w, index=False, sheet_name="Итоги по дням")
        if use_icing and not alerts.empty:
            a = alerts.copy()
            for c in ("start", "end"):
                a[c] = a[c].dt.tz_localize(None)
            a = a.rename(columns={
                "level_name": "Уровень", "start": "Начало", "end": "Конец", "duration_h": "Длительность, ч",
                "lead_h": "Через, ч", "confidence": "Достоверность", "cause": "Причина",
                "signature": "Метеопризнаки", "max_stopped_turbines": "Макс. ВЭУ в останове",
                "turbine_stop_hours": "Машино-часы", "loss_mwh": "Потери, МВт·ч", "message": "Сообщение",
            }).drop(columns=["level", "peak_class"])
            a.to_excel(w, index=False, sheet_name="Сигналы обледенения")
    return out.getvalue()


def chart_title(text, sub=""):
    """Название диаграммы внутри графика — сохраняется и при скачивании PNG/SVG."""
    return alt.TitleParams(text=text, subtitle=sub, anchor="start", fontSize=16,
                           subtitleFontSize=12, subtitleColor="gray", offset=10)


def time_axis():
    return alt.X(f"{T}:T", title="Дата", axis=alt.Axis(format="%d.%m %H:%M", labelAngle=-45))


# ---------------------------------------------------------------------------
# Интерфейс
# ---------------------------------------------------------------------------
st.sidebar.header("Настройки")
lat = st.sidebar.number_input("Широта (LAT)", value=50.334336, format="%.6f")
lon = st.sidebar.number_input("Долгота (LON)", value=58.612371, format="%.6f")
n_gen = st.sidebar.number_input("Количество ВЭУ", value=24, min_value=1)
n_avail = int(n_gen)
hub_h = HUB_HEIGHT
st.sidebar.caption(f"Высота ступицы GW 171/6250H: {HUB_HEIGHT} м (ветер, температура и влажность "
                   "пересчитываются на эту высоту)")
model_name = st.sidebar.selectbox("Метеомодель", list(MODELS))
use_density = st.sidebar.checkbox("Поправка на плотность воздуха", value=True,
                                  help="Кривая мощности задана для одной плотности. Зимой воздух плотнее — "
                                       "ВЭУ даёт больше при том же ветре, летом — меньше (IEC 61400-12-1)")
rho_ref = st.sidebar.number_input("Плотность воздуха для кривой, кг/м³", value=1.203, format="%.3f",
                                  help="Из заголовка таблицы кривой мощности")
uploaded_file = st.sidebar.file_uploader("Excel-файл с кривой мощности", type=["xlsx"])

st.sidebar.header("Обледенение")
use_icing = st.sidebar.checkbox("Учитывать обледенение", value=True)
ICE_NOW = {"Нет": 0.0,
           "Слабый — ВЭУ немного ниже кривой": 0.15,
           "Умеренный — ВЭУ заметно ниже кривой": 0.35,
           "Сильный — при слабом ветре почти ноль (как 14.12)": 0.8}
ice_now = st.sidebar.selectbox(
    "Лёд на лопастях сейчас", list(ICE_NOW),
    help="Модель не видит лёд, который уже нарос. Оцените по SCADA: остановы по датчику льда "
         "и мощность работающих ВЭУ против кривой. Пример 14.12: 22 ВЭУ дают 0,5 МВт при 5,6 м/с "
         "вместо ~25 МВт по кривой — это сильный.")
with st.sidebar.expander("Параметры модели обледенения"):
    st.caption("Стартовые значения. Уточняются калибровкой по журналу простоев.")
    rh_thr = st.slider("Порог влажности на высоте ротора, % (надо льдом)", 85, 100, 95,
                       help="В мороз влажность пересчитывается относительно льда: "
                            "76 % при −18 °C ≈ 91 % надо льдом")
    t_max = st.slider("Верхняя граница температуры, °C", -2.0, 2.0, 0.5, 0.5)
    ice_dv = st.slider("Сдвиг кривой при сильном льде, м/с", 0.0, 6.0, 3.0, 0.5,
                       help="ВЭУ со льдом работает так, будто ветер слабее на эту величину. "
                            "Оценка по 14.12: 0,5 МВт на 22 ВЭУ при 5,6 м/с → около 3 м/с")
    stop_share = st.slider("Доля ВЭУ, которую останавливает датчик льда, %", 0, 100, 10,
                           help="При сильном льде. 14.12 — 1 из 23 работающих (≈4 %)") / 100
    stop_on_ice = st.checkbox("Остановы ВЭУ по датчику льда", value=True)

if st.sidebar.button("Запустить прогноз", type="primary"):
    if not uploaded_file:
        st.error("Загрузите файл с кривой мощности!")
        st.stop()
    try:
        power_table_df = load_power_table_from_df(pd.read_excel(uploaded_file, header=None))

        now = pd.Timestamp.now(tz=SITE_TZ).floor("h")
        wx = get_weather(lat, lon, MODELS[model_name], now.strftime("%Y%m%d%H"))
        wx = wx.copy()
        wx.index = wx.index.tz_localize(SITE_TZ)
        wx = wx[(wx.index >= now) & (wx.index < now + pd.Timedelta(days=5))]

        if wx.empty:
            raise ValueError("Open-Meteo не вернул данных на ближайшие 5 суток")
        wx_check = check_weather(wx)
        bad = wx_check[(wx_check["Критична"] == "да") & (wx_check["Пропуски, %"] > 0)]

        v_hub = wind_at_hub(wx, hub_h)
        rho = air_density(wx, hub_h)
        # эквивалентный ветер для кривой при эталонной плотности (IEC 61400-12-1)
        v_curve = v_hub * (rho / rho_ref) ** (1 / 3) if use_density else v_hub
        if v_curve.isna().any():
            v_curve = v_curve.fillna(v_hub)
        p_one = calculate_power(v_curve, power_table_df, wind_actual=v_hub)
        from icing import rh_at_hub, temp_at_hub
        df = pd.DataFrame({
            T: wx.index,
            "Ветер_ступица_м_с": v_hub.round(2).to_numpy(),
            "Плотность_воздуха_кг_м3": rho.round(3).to_numpy(),
            "Температура_ступица_C": temp_at_hub(wx, hub_h).round(1).to_numpy(),
            "Влажность_ступица_%": rh_at_hub(wx, hub_h).round(0).to_numpy(),
            "Низкая_облачность_%": wx["cloud_cover_low"].round(0).to_numpy() if "cloud_cover_low" in wx else np.nan,
            "Мощность_кВт": p_one.round(1),
            "Общая_мощность_кВт": (p_one * n_avail).round(1),
        })

        alerts = pd.DataFrame()
        if use_icing:
            params = IcingParams(hub_height=hub_h, initial_ice=ICE_NOW[ice_now], rh_threshold=rh_thr, t_max=t_max, ice_dv_max=ice_dv, stop_max_share=stop_share,
                                 stop_on_ice=stop_on_ice, wind_unit="ms")
            ic = icing_model(wx, params)
            # ВЭУ со льдом: кривая сдвинута на ice_dv м/с (пуск/останов — по фактическому ветру)
            v_iced = (v_curve - ic["ice_dv"]).clip(lower=0)
            p_iced = calculate_power(v_iced, power_table_df, wind_actual=v_hub)
            clean_mw = p_one * n_avail / 1000
            iced_mw = p_iced * n_avail * (1 - ic["stopped_share"].to_numpy()) / 1000
            pw = pd.DataFrame({"power_clean_mw": clean_mw, "power_icing_mw": iced_mw,
                               "icing_loss_mw": clean_mw - iced_mw}, index=wx.index)
            alerts = icing_alerts(ic, pw, now=now, n_turbines=n_avail)
            df["Условия_обледенения"] = ic["event_type"].map(
                {"in_cloud": "облако", "fog": "туман", "rime_fog": "изморозь",
                 "freezing_rain": "ледяной дождь", "": ""}).fillna("").to_numpy()
            df["Ледовая_нагрузка"] = ic["ice_load"].round(3).to_numpy()
            df["Обледенение"] = ic["icing_class"].to_numpy()
            df["Сдвиг_кривой_м_с"] = ic["ice_dv"].round(2).to_numpy()
            df["Доля_ВЭУ_в_останове"] = ic["stopped_share"].round(3).to_numpy()
            df["Мощность_с_учётом_льда_кВт"] = (pw["power_icing_mw"] * 1000).round(1).to_numpy()

        # ---- Проверка метеоданных
        with st.expander("🔎 Проверка метеоданных Open-Meteo"
                         + (" — есть пропуски!" if len(bad) else " — все критичные данные получены"),
                         expanded=bool(len(bad))):
            if len(bad):
                st.warning("Пропуски в критичных переменных: " + ", ".join(bad["Переменная"])
                           + ". Попробуйте другую метеомодель.")
            st.dataframe(wx_check, hide_index=True, width="stretch")
            st.caption(f"Прогноз: {wx.index[0]:%d.%m %H:%M} – {wx.index[-1]:%d.%m %H:%M}, {len(wx)} ч. "
                       f"Плотность воздуха на ступице: {rho.min():.3f}–{rho.max():.3f} кг/м³ "
                       f"(кривая задана для {rho_ref:.3f}).")

        # ---- Сигналы обледенения
        if use_icing:
            st.subheader("❄️ Сигналы обледенения")
            if alerts.empty:
                st.success("Обледенение в ближайшие 5 суток не ожидается.")
            else:
                for _, a in alerts.sort_values("start").iterrows():
                    LEVEL_BOX[a["level"]](f"**{a['message']}**  \nПризнаки: {a['signature']}")

        # ---- Итоги
        e_clean = df["Общая_мощность_кВт"].sum() / 1000
        c = st.columns(4 if use_icing else 2)
        c[0].metric("Выработка без учёта льда, МВт·ч", f"{e_clean:,.0f}".replace(",", " "))
        c[1].metric("Средний ветер на ступице, м/с", f"{df['Ветер_ступица_м_с'].mean():.1f}")
        if use_icing:
            s = icing_summary(pw, ic, n_avail)
            c[2].metric("С учётом обледенения, МВт·ч", f"{s['energy_icing_mwh']:,.0f}".replace(",", " "),
                        f"−{s['loss_mwh']:,.0f}".replace(",", " ") if s["loss_mwh"] >= 0.5 else None)
            c[3].metric("Потери от льда, %", f"{s['loss_mwh'] / max(s['energy_clean_mwh'], 1e-9) * 100:.0f}")

        # ---- Графики
        period = f"{df[T].iloc[0]:%d.%m.%Y %H:%M} – {df[T].iloc[-1]:%d.%m.%Y %H:%M}"
        sub = f"ВЭС «Хромтау», {n_gen} ВЭУ · {period} · метеомодель: {model_name}"
        col1, col2 = st.columns(2)
        with col1:
            st.altair_chart(alt.Chart(df).mark_line(color="#2b6cb0").encode(
                x=time_axis(), y=alt.Y("Ветер_ступица_м_с:Q", title="м/с")).properties(
                height=300, title=chart_title(f"Скорость ветра на высоте ступицы {hub_h} м", sub)),
                width="stretch")
        with col2:
            cols = ["Общая_мощность_кВт"] + (["Мощность_с_учётом_льда_кВт"] if use_icing else [])
            long = df.melt(id_vars=[T], value_vars=cols, var_name="Ряд", value_name="кВт")
            long["Ряд"] = long["Ряд"].map({"Общая_мощность_кВт": "Без учёта льда",
                                            "Мощность_с_учётом_льда_кВт": "С учётом обледенения"})
            st.altair_chart(alt.Chart(long).mark_line().encode(
                x=time_axis(), y=alt.Y("кВт:Q", title="кВт"),
                color=alt.Color("Ряд:N", legend=alt.Legend(orient="bottom", title=None),
                                scale=alt.Scale(range=["#2f855a", "#c53030"]))).properties(
                height=300, title=chart_title("Прогноз мощности ВЭС, кВт", sub)),
                width="stretch")

        if use_icing:
            base = alt.Chart(df).encode(x=time_axis())
            ice = base.mark_area(color="#90cdf4", opacity=0.7).encode(
                y=alt.Y("Ледовая_нагрузка:Q", title="Ледовая нагрузка (0–1)", scale=alt.Scale(domain=[0, 1])))
            temp = base.mark_line(color="#4a5568", strokeDash=[4, 3]).encode(
                y=alt.Y("Температура_ступица_C:Q", title="Температура, °C"))
            st.altair_chart(alt.layer(ice, temp).resolve_scale(y="independent").properties(
                height=250, title=chart_title("Ледовая нагрузка (заливка, 0–1) и температура на ступице (пунктир, °C)",
                                              sub)),
                            width="stretch")

            st.caption(f"Лёд нарастает, когда влажность выше порога ({rh_thr} %), ротор в облаке или тумане "
                       f"и температура на ступице от −20 до +{t_max:g} °C (ниже −10 °C нарастание слабее). "
                       "Порог сравнивается с влажностью надо льдом — в мороз она выше показанной. "
                       "Красные точки — часы, когда условия обледенения выполнены.")
            hb = alt.Chart(df).encode(x=time_axis())
            cloud = hb.mark_area(color="#cbd5e0", opacity=0.5).encode(
                y=alt.Y("Низкая_облачность_%:Q", title="%", scale=alt.Scale(domain=[0, 100])),
                tooltip=[alt.Tooltip(f"{T}:T", format="%d.%m %H:%M"), "Низкая_облачность_%:Q"])
            rh_line = hb.mark_line(color="#2c7a7b", strokeWidth=2).encode(
                y=alt.Y("Влажность_ступица_%:Q"),
                tooltip=[alt.Tooltip(f"{T}:T", format="%d.%m %H:%M"), "Влажность_ступица_%:Q",
                         "Температура_ступица_C:Q", "Низкая_облачность_%:Q", "Условия_обледенения:N"])
            ev_pts = hb.transform_filter(alt.datum["Условия_обледенения"] != "").mark_circle(
                color="#c53030", size=45).encode(y="Влажность_ступица_%:Q")
            thr = alt.Chart(pd.DataFrame({"y": [rh_thr]})).mark_rule(
                color="#c53030", strokeDash=[6, 4]).encode(y="y:Q")
            st.altair_chart(alt.layer(cloud, rh_line, ev_pts, thr).properties(
                height=250, title=chart_title("Влажность и низкая облачность на высоте ротора", sub)),
                width="stretch")
            st.caption("Линия — влажность на ступице, серая заливка — низкая облачность, "
                       "красный пунктир — порог влажности.")

        # ---- Таблица и выгрузка
        st.subheader("Почасовой прогноз")
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button(
            "Скачать прогноз за 5 дней в Excel",
            data=to_excel_bytes(df, alerts, use_icing),
            file_name=f"forecast_5day_{now:%Y%m%d_%H}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        with st.expander("Кривая мощности ВЭУ"):
            st.altair_chart(alt.Chart(power_table_df).mark_line(point=True).encode(
                x=alt.X("Скорость ветра (м/с):Q"), y=alt.Y("Мощность (кВт):Q")).properties(
                height=300, title=chart_title("Кривая мощности ВЭУ GW 171/6250H",
                                              f"Плотность воздуха {rho_ref:.3f} кг/м³")),
                width="stretch")

    except Exception as e:
        st.error(f"Ошибка: {e}")

st.caption("Погодные данные: [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).")




