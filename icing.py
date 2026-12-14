"""
Модуль прогноза обледенения ВЭУ для wpppower.

Идея (упрощённая схема по мотивам IEA Wind Task 19 / модели Маккона):
1. По каждому часу проверяем метеоусловия обледенения на высоте ступицы:
   температура около/ниже нуля + насыщенный воздух (облако/туман на высоте
   ротора) или переохлаждённые осадки.
2. Оцениваем скорость нарастания льда (зависит от водности воздуха и ветра).
3. Ведём накопленную «ледовую нагрузку» 0..1 час за часом: лёд нарастает
   во время события и сходит только при плюсовой температуре или сублимации.
   Поэтому потери продолжаются и ПОСЛЕ окончания метеособытия, как в жизни.
4. Переводим ледовую нагрузку в коэффициент мощности: частичное снижение
   выработки, а при сильном обледенении — остановка ВЭУ (по датчику льда).

Все коэффициенты в IcingParams — стартовые эвристики. Их нужно
откалибровать по истории SCADA (см. calibrate_hint в конце файла).

Вход: DataFrame с почасовыми данными (индекс — время). Поддерживаются
названия переменных Open-Meteo; если нужной переменной нет, берётся запасная.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

# Переменные Open-Meteo, которые нужно добавить в запрос hourly=...
ICING_HOURLY_VARS = [
    # температура: у земли и на высотах 80/120/180 м -> пересчёт на ступицу
    "temperature_2m", "temperature_80m", "temperature_120m", "temperature_180m",
    # влажность: у земли и на изобарах вокруг высоты ротора -> пересчёт на ступицу
    "relative_humidity_2m", "relative_humidity_1000hPa", "relative_humidity_975hPa",
    "relative_humidity_950hPa", "relative_humidity_925hPa",
    "dew_point_2m",
    "surface_pressure",        # давление у земли: высота ротора в гПа и плотность воздуха
    "cloud_cover_low",
    "visibility",
    "precipitation",
    "weather_code",
    "wind_speed_120m",
    "shortwave_radiation",     # солнце: сход льда днём даже в мороз
]

# Что нужно для расчёта выработки (ветер на высотах + плотность воздуха)
POWER_HOURLY_VARS = [
    "wind_speed_10m", "wind_speed_80m", "wind_speed_120m", "wind_speed_180m",
    "wind_direction_120m", "wind_gusts_10m",
    "temperature_2m", "temperature_80m", "temperature_120m", "temperature_180m",
    "surface_pressure", "relative_humidity_2m",
]

# Коды погоды WMO, прямо указывающие на обледенение
RIME_FOG_CODES = {48}               # туман с отложением изморози
FREEZING_PRECIP_CODES = {56, 57, 66, 67}  # переохлаждённая морось / ледяной дождь


@dataclass
class IcingParams:
    # Окно температур, при котором возможно обледенение, °C
    # Ниже −10 °C водность облаков падает, нарастание ослабевает (см. cold_factor)
    t_min: float = -20.0
    # Лёд, уже имеющийся на лопастях к началу прогноза (0..1)
    initial_ice: float = 0.0
    # Сравнивать влажность с насыщением надо льдом (в мороз это ниже, чем над водой)
    rh_over_ice: bool = True
    # Высота ступицы, м — для пересчёта T и влажности на высоту ротора
    hub_height: float = 105.0   # GW 171/6250H, ВЭС «Хромтау»
    t_max: float = 0.5
    # Порог влажности на высоте ротора, %
    rh_threshold: float = 95.0
    # Низкая облачность, % — облако может «садиться» на ротор
    low_cloud_threshold: float = 80.0
    # Видимость, м — туман
    fog_visibility: float = 1000.0

    # Водность воздуха (LWC), г/м3, для разных типов событий
    lwc_fog: float = 0.15
    lwc_cloud: float = 0.25
    # Скорость нарастания: ice += k_accr * LWC * V (V в м/с) за час
    k_accr: float = 0.04
    # Ледяной дождь — сразу сильное нарастание за час
    freezing_rain_rate: float = 0.25

    # Сход льда
    melt_t: float = 0.5           # таяние — только выше этой температуры (не зависит от t_max)
    melt_base: float = 0.10       # при T > melt_t, за час
    melt_per_degree: float = 0.05 # + за каждый градус выше нуля
    sublimation: float = 0.05     # сухой воздух около −2 °C, за час; в сильный мороз медленнее
    # Солнце: сход льда за час при 500 Вт/м2 и около −2 °C; в сильный мороз и
    # при слабом солнце — пропорционально меньше
    sun_shed: float = 0.08

    # Влияние на мощность.
    # 1) Работающая ВЭУ со льдом ведёт себя так, будто ветер слабее на dv м/с:
    #    кривая мощности сдвигается вправо. Сдвиг растёт с ледовой нагрузкой и
    #    достигает ice_dv_max при ice_load >= severity_full. Так получается почти
    #    полная потеря при слабом ветре и небольшая — при сильном.
    #    Оценка по 14.12.2026: 0,5 МВт на 22 ВЭУ при 5,6 м/с и −18 °C -> dv ≈ 3 м/с.
    ice_dv_max: float = 3.0
    severity_full: float = 0.5
    # 2) Датчик льда останавливает лишь часть машин (14.12 — 1 из 23):
    #    доля растёт от 0 при stop_start до stop_max_share при stop_full.
    stop_start: float = 0.6
    stop_full: float = 1.0
    stop_max_share: float = 0.10
    stop_on_ice: bool = True
    # Упрощённый множитель мощности для расчётов без кривой (apply_icing)
    max_partial_loss: float = 0.6
    # Единицы ветра во входных данных: "kmh" (по умолчанию в Open-Meteo) или "ms"
    wind_unit: str = "kmh"


def _col(df: pd.DataFrame, *names, default=np.nan) -> pd.Series:
    """Первая существующая колонка из списка, иначе константа."""
    for n in names:
        if n in df.columns:
            return df[n].astype(float)
    return pd.Series(default, index=df.index, dtype=float)


def _interp_rows(df: pd.DataFrame, cols_x: list, x_target, log_x=False) -> pd.Series:
    """Построчная интерполяция по доступным (не NaN) уровням."""
    cols = [(x, c) for x, c in cols_x if c in df.columns]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    xs = np.array([x for x, _ in cols], dtype=float)
    vals = df[[c for _, c in cols]].to_numpy(dtype=float)
    tgt = np.broadcast_to(np.asarray(x_target, dtype=float), (len(df),))
    if log_x:
        xs, tgt = np.log(xs), np.log(tgt)
    out = np.full(len(df), np.nan)
    for i, row in enumerate(vals):
        ok = np.isfinite(row)
        if ok.sum() == 1:
            out[i] = row[ok][0]
        elif ok.sum() > 1:
            order = np.argsort(xs[ok])
            out[i] = np.interp(tgt[i], xs[ok][order], row[ok][order])
    return pd.Series(out, index=df.index)


def temp_at_hub(df: pd.DataFrame, hub_height: float) -> pd.Series:
    """T на ступице: по уровням 2/80/120/180 м (учитывает зимние инверсии)."""
    levels = [(2, "temperature_2m"), (80, "temperature_80m"),
              (120, "temperature_120m"), (180, "temperature_180m")]
    t = _interp_rows(df, levels, hub_height)
    # запасной вариант — стандартный градиент −0,65 °C/100 м от 2 м
    return t.fillna(_col(df, "temperature_2m") - 0.0065 * (hub_height - 2))


def hub_pressure(df: pd.DataFrame, hub_height: float) -> pd.Series:
    """Давление на высоте ступицы, гПа (барометрическая формула)."""
    return _col(df, "surface_pressure") * np.exp(-hub_height / 8400.0)


def rh_at_hub(df: pd.DataFrame, hub_height: float) -> pd.Series:
    """Влажность на ступице: интерполяция между изобарами по давлению ступицы."""
    levels = [(p, f"relative_humidity_{p}hPa") for p in (1000, 975, 950, 925)]
    p_hub = hub_pressure(df, hub_height)
    rh = _interp_rows(df, levels, p_hub.fillna(950.0), log_x=True)
    return rh.fillna(_col(df, "relative_humidity_2m"))


def air_density(df: pd.DataFrame, hub_height: float) -> pd.Series:
    """
    Плотность влажного воздуха на ступице, кг/м3:
    rho = (p_d / (R_d*T)) + (e / (R_v*T)).
    """
    T = temp_at_hub(df, hub_height) + 273.15
    p = hub_pressure(df, hub_height) * 100.0
    rh = _col(df, "relative_humidity_2m").fillna(80.0).clip(0, 100)
    tc = T - 273.15
    es = 610.94 * np.exp(17.625 * tc / (tc + 243.04))  # давление насыщения, Па
    e = rh / 100.0 * es
    return (p - e) / (287.05 * T) + e / (461.5 * T)


def rh_ice_factor(t_c: float) -> float:
    """Отношение давления насыщения над водой к давлению над льдом (Магнус)."""
    if t_c >= 0:
        return 1.0
    ew = 6.112 * np.exp(17.62 * t_c / (243.12 + t_c))
    ei = 6.112 * np.exp(22.46 * t_c / (272.62 + t_c))
    return float(ew / ei)


def hub_conditions(df: pd.DataFrame, wind_unit: str = "kmh",
                   hub_height: float = 105.0) -> pd.DataFrame:
    """Оценка T, RH и ветра на высоте ступицы с запасными вариантами."""
    t_hub = temp_at_hub(df, hub_height)
    rh_hub = rh_at_hub(df, hub_height)

    v_hub = _col(df, "wind_speed_hub")
    if v_hub.isna().all():
        v_hub = _col(df, "wind_speed_120m", "wind_speed_100m", "wind_speed_80m", "wind_speed_10m")
        # Open-Meteo по умолчанию отдаёт ветер в км/ч; если в запросе
        # wind_speed_unit=ms — передайте IcingParams(wind_unit="ms")
        if wind_unit == "kmh":
            v_hub = v_hub / 3.6

    return pd.DataFrame({
        "t_hub": t_hub,
        "rh_hub": rh_hub,
        "v_hub": v_hub,
        "low_cloud": _col(df, "cloud_cover_low", default=0.0).fillna(0.0),
        "visibility": _col(df, "visibility", default=1e5).fillna(1e5),
        "precip": _col(df, "precipitation", default=0.0).fillna(0.0),
        "wcode": _col(df, "weather_code", default=0.0).fillna(0.0).astype(int),
        "sw": _col(df, "shortwave_radiation", default=0.0).fillna(0.0),
    }, index=df.index)


def icing_model(df: pd.DataFrame, p: IcingParams = IcingParams()) -> pd.DataFrame:
    """
    Возвращает DataFrame с колонками:
      icing_event   — метеоусловия обледенения в этот час (bool)
      event_type    — 'rime_fog' / 'freezing_rain' / 'in_cloud' / 'fog' / ''
      accretion     — нарастание за час (доля ледовой нагрузки)
      ice_load      — накопленная ледовая нагрузка 0..1
      icing_class   — 'нет' / 'слабое' / 'умеренное' / 'сильное'
      ice_severity  — тяжесть льда для работающих ВЭУ (0..1)
      ice_dv        — сдвиг кривой мощности, м/с (на сколько «слабее» ветер для ВЭУ со льдом)
      stopped_share — доля ВЭУ, остановленных датчиком льда (0..1)
      power_factor  — множитель к мощности по кривой (0..1)
    """
    h = hub_conditions(df, p.wind_unit, p.hub_height)
    n = len(h)
    ice = float(np.clip(p.initial_ice, 0.0, 1.0))
    out = {k: [] for k in ["ice_severity", "ice_dv", "stopped_share", "icing_event", "event_type", "accretion", "ice_load",
                           "icing_class", "power_factor"]}

    for i in range(n):
        r = h.iloc[i]
        t, rh_w, v = r.t_hub, r.rh_hub, max(r.v_hub if pd.notna(r.v_hub) else 0.0, 3.0)
        in_t_window = p.t_min <= t <= p.t_max
        # влажность относительно льда: при −18 °C 76 % над водой ≈ 91 % надо льдом
        rh = rh_w * rh_ice_factor(t) if (p.rh_over_ice and pd.notna(rh_w)) else rh_w
        rh = min(rh, 100.0) if pd.notna(rh) else rh
        # чем холоднее, тем меньше переохлаждённой воды в облаке
        cold = float(np.clip((t + 25.0) / 15.0, 0.2, 1.0))

        etype, accr = "", 0.0
        if in_t_window:
            if r.wcode in FREEZING_PRECIP_CODES or (r.precip > 0 and -3 <= t <= 0.5 and rh >= 90):
                etype = "freezing_rain"
                accr = p.freezing_rain_rate * min(1.0, 0.5 + r.precip)
            elif r.wcode in RIME_FOG_CODES:
                etype = "rime_fog"
                accr = p.k_accr * p.lwc_cloud * v * cold
            elif rh >= p.rh_threshold and r.low_cloud >= p.low_cloud_threshold:
                etype = "in_cloud"
                accr = p.k_accr * p.lwc_cloud * v * cold
            elif r.wcode == 45 or (rh >= p.rh_threshold and r.visibility <= p.fog_visibility):
                etype = "fog"
                accr = p.k_accr * p.lwc_fog * v * cold

        # Нарастание
        ice += accr
        # Сход льда
        if t > p.melt_t:
            ice -= p.melt_base + p.melt_per_degree * (t - p.melt_t)
        else:
            if not etype and pd.notna(rh) and rh < 90:
                # в сильный мороз лёд испаряется очень медленно: при −18 °C ≈ в 3 раза медленнее
                ice -= p.sublimation * float(np.clip((t + 25.0) / 23.0, 0.1, 1.0))
            if not etype and r.sw > 20:
                # солнце нагревает лёд на лопастях: сход идёт и в мороз, но тем слабее,
                # чем холоднее (при −18 °C — около 20 % от эффекта при −2 °C)
                ice -= p.sun_shed * min(r.sw / 500.0, 1.5) * float(np.clip((t + 20.0) / 18.0, 0.2, 1.0))
        ice = float(np.clip(ice, 0.0, 1.0))

        # Класс и коэффициент мощности
        if ice < 0.05:
            cls = "нет"
        elif ice < 0.25:
            cls = "слабое"
        elif ice < 0.6:
            cls = "умеренное"
        else:
            cls = "сильное"

        sev = float(min(ice / p.severity_full, 1.0)) if ice >= 0.05 else 0.0
        share = 0.0
        if p.stop_on_ice:
            share = p.stop_max_share * float(np.clip((ice - p.stop_start) / (p.stop_full - p.stop_start), 0, 1))
        pf = (1.0 - share) * (1.0 - p.max_partial_loss * sev)

        out["ice_severity"].append(round(sev, 4))
        out["ice_dv"].append(round(p.ice_dv_max * sev, 3))
        out["stopped_share"].append(round(share, 4))
        out["icing_event"].append(bool(etype))
        out["event_type"].append(etype)
        out["accretion"].append(round(accr, 4))
        out["ice_load"].append(round(ice, 4))
        out["icing_class"].append(cls)
        out["power_factor"].append(round(pf, 4))

    res = pd.DataFrame(out, index=df.index)
    return pd.concat([h[["t_hub", "rh_hub", "v_hub"]], res], axis=1)


def apply_icing(power_mw: pd.Series, icing: pd.DataFrame) -> pd.DataFrame:
    """Скорректированный прогноз: мощность по кривой × коэффициент обледенения."""
    adj = power_mw * icing["power_factor"]
    return pd.DataFrame({
        "power_clean_mw": power_mw,
        "power_icing_mw": adj,
        "icing_loss_mw": power_mw - adj,
    })


def icing_summary(power_df: pd.DataFrame, icing: pd.DataFrame, n_turbines: int = 24) -> dict:
    """Итоги для карточек в интерфейсе (почасовые данные → МВт·ч)."""
    return {
        "energy_clean_mwh": float(power_df["power_clean_mw"].sum()),
        "energy_icing_mwh": float(power_df["power_icing_mw"].sum()),
        "loss_mwh": float(power_df["icing_loss_mw"].sum()),
        "event_hours": int(icing["icing_event"].sum()),
        "iced_hours": int((icing["ice_load"] >= 0.05).sum()),
        "stop_hours": int((icing["power_factor"] == 0).sum()),
        # «машино-часы» остановов по льду — сопоставимо с журналом простоев
        "turbine_stop_hours": float(icing["stopped_share"].sum() * n_turbines),
    }


# ---------------------------------------------------------------------------
# Калибровка по журналу простоев
# ---------------------------------------------------------------------------

# Ориентиры из анализа простоев ВЭС «Хромтау», январь–ноябрь 2026
# (24 ВЭУ): 681 останов по обледенению, 4 922 машино-часа, 7,97 ГВт·ч,
# средний останов ≈ 7,2 ч, ≈ 86 % потерь года — январь и февраль.
REFERENCE_2026 = {
    "stops": 681,
    "turbine_hours": 4922.1,
    "lost_mwh": 7974.7,
    "mean_stop_h": 7.2,
}


def observed_icing_share(stops: pd.DataFrame, index: pd.DatetimeIndex,
                         n_turbines: int = 24,
                         category_col: str = "category",
                         icing_label: str = "Обледенение") -> pd.Series:
    """
    Из журнала простоев (колонки turbine, start, end, category) строит
    почасовую долю ВЭУ, стоявших по обледенению.
    """
    s = stops[stops[category_col] == icing_label]
    share = pd.Series(0.0, index=index)
    step = pd.Timedelta(hours=1)
    for _, r in s.iterrows():
        st, en = pd.Timestamp(r["start"]), pd.Timestamp(r["end"])
        for h in index[(index + step > st) & (index < en)]:
            overlap = (min(h + step, en) - max(h, st)) / step
            share[h] += overlap / n_turbines
    return share.clip(0, 1)


def calibrate(weather: pd.DataFrame, observed_share: pd.Series,
              grid: dict | None = None) -> tuple[IcingParams, pd.DataFrame]:
    """
    Перебор параметров: подбирает те, при которых прогнозная доля остановленных
    ВЭУ лучше всего совпадает с фактом. Критерий — средняя абсолютная ошибка
    по часам + штраф за расхождение суммарных машино-часов.
    Возвращает лучшие параметры и таблицу всех вариантов.
    """
    from itertools import product
    grid = grid or {
        "k_accr": [0.02, 0.03, 0.04, 0.06],
        "rh_threshold": [92.0, 95.0, 97.0],
        "stop_start": [0.2, 0.3, 0.4],
        "stop_full": [0.6, 0.8, 1.0],
        "melt_base": [0.05, 0.10, 0.20],
        # скорость схода льда в сухой мороз: по журналу средний останов ≈ 7 ч,
        # значит лёд не держится сутками — этот параметр важно подобрать
        "sublimation": [0.02, 0.05, 0.10],
    }
    obs = observed_share.reindex(weather.index).fillna(0.0)
    rows, best, best_score = [], None, np.inf
    keys = list(grid)
    for vals in product(*grid.values()):
        kw = dict(zip(keys, vals))
        if kw["stop_full"] <= kw["stop_start"]:
            continue
        p = IcingParams(**kw)
        pred = icing_model(weather, p)["stopped_share"]
        mae = float((pred - obs).abs().mean())
        bias = float(pred.sum() - obs.sum()) / max(obs.sum(), 1.0)
        hit = float(((pred > 0.1) & (obs > 0.1)).sum() / max((obs > 0.1).sum(), 1))
        false_alarm = float(((pred > 0.1) & (obs <= 0.02)).sum() / max((pred > 0.1).sum(), 1))
        score = mae + 0.05 * abs(bias)
        rows.append({**kw, "mae": mae, "bias": bias, "hit_rate": hit,
                     "false_alarm": false_alarm, "score": score})
        if score < best_score:
            best, best_score = p, score
    return best, pd.DataFrame(rows).sort_values("score").reset_index(drop=True)


calibrate_hint = """
Калибровка по истории SCADA (прошлые зимы):
1. Выгрузить почасовые: фактическая мощность, ветер на гондоле, T наружная,
   статусы/аварии ВЭУ (коды ice detection / остановки по обледенению).
2. Посчитать ожидаемую мощность по кривой при фактическом ветре.
3. Час считать «обледенелым», если факт < 0,85 × ожидаемой при T < +1 °C
   и ВЭУ не в ремонте/ограничении диспетчером, или есть код остановки по льду.
4. Скачать архив Open-Meteo (historical-forecast-api) за те же даты,
   прогнать icing_model и подобрать k_accr, rh_threshold, stop_threshold,
   max_partial_loss так, чтобы совпадали часы и потери энергии.
"""


# ---------------------------------------------------------------------------
# Сигналы (предупреждения) об ожидаемом обледенении
# ---------------------------------------------------------------------------

EVENT_NAMES = {
    "freezing_rain": "ледяной дождь / переохлаждённая морось",
    "rime_fog": "туман с изморозью",
    "in_cloud": "ротор в облаке",
    "fog": "туман",
}

LEVELS = {
    1: ("ВНИМАНИЕ", "Условия обледенения, небольшое снижение мощности"),
    2: ("ПРЕДУПРЕЖДЕНИЕ", "ВЭУ со льдом заметно теряют мощность"),
    3: ("ОПАСНО", "Сильное обледенение: при слабом и среднем ветре мощность близка к нулю"),
}


def _confidence(lead_h: float) -> str:
    if lead_h <= 24:
        return "высокая"
    if lead_h <= 72:
        return "средняя"
    return "низкая"


def icing_alerts(icing: pd.DataFrame, power_df: pd.DataFrame | None = None,
                 now: pd.Timestamp | None = None, n_turbines: int = 24,
                 gap_hours: int = 3, min_level: int = 1) -> pd.DataFrame:
    """
    Собирает часы с обледенением (лёд на лопастях или метеоусловия) в эпизоды
    и выдаёт по каждому сигнал.

    Эпизод = подряд идущие часы с ice_load >= 0.05 или icing_event;
    разрывы короче gap_hours склеиваются.

    Колонки результата:
      level, level_name, start, end, duration_h, lead_h, confidence,
      cause (что вызывает), signature (метеопризнаки в пике),
      peak_class, max_stopped_turbines, turbine_stop_hours, loss_mwh, message
    """
    now = pd.Timestamp(now) if now is not None else icing.index[0]
    active = (icing["ice_load"] >= 0.05) | icing["icing_event"]
    if not active.any():
        return pd.DataFrame(columns=["level", "level_name", "start", "end", "message"])

    # группировка в эпизоды с допуском разрывов
    times = icing.index[active]
    groups, cur = [], [times[0]]
    for t in times[1:]:
        if (t - cur[-1]) <= pd.Timedelta(hours=gap_hours):
            cur.append(t)
        else:
            groups.append(cur); cur = [t]
    groups.append(cur)

    rows = []
    for g in groups:
        seg = icing.loc[g[0]:g[-1]]
        peak_t = seg["ice_load"].idxmax()
        pk = seg.loc[peak_t]
        types = [t for t in seg["event_type"].unique() if t]
        max_share = float(seg["stopped_share"].max())
        max_ice = float(seg["ice_load"].max())

        if "freezing_rain" in types or max_ice >= 0.6:
            level = 3
        elif max_ice >= 0.25:
            level = 2
        else:
            level = 1
        if level < min_level:
            continue

        # метеопризнаки в момент наибольшего нарастания
        ev = seg[seg["icing_event"]]
        ref = ev.loc[ev["accretion"].idxmax()] if len(ev) else pk
        signature = (f"T ступицы {ref['t_hub']:.1f} °C, RH {ref['rh_hub']:.0f} %, "
                     f"ветер {ref['v_hub']:.1f} м/с, нарастание {ref['accretion']:.2f}/ч")

        loss = float(power_df.loc[seg.index, "icing_loss_mw"].sum()) if power_df is not None else np.nan
        start, end = seg.index[0], seg.index[-1] + pd.Timedelta(hours=1)
        lead = (start - now) / pd.Timedelta(hours=1)
        name, descr = LEVELS[level]
        cause = ", ".join(EVENT_NAMES[t] for t in types) or "остаточный лёд"
        conf = _confidence(max(lead, 0))
        tsh = float(seg["stopped_share"].sum() * n_turbines)
        max_wtg = int(round(max_share * n_turbines))

        peak_loss_pct = np.nan
        if power_df is not None:
            pc = power_df.loc[seg.index, "power_clean_mw"]
            pl = power_df.loc[seg.index, "icing_loss_mw"]
            m = pc > 0.05 * pc.max() if pc.max() > 0 else pc > 0
            if m.any():
                peak_loss_pct = float((pl[m] / pc[m]).max() * 100)
        msg = (f"{name}: {start:%d.%m %H:%M} – {end:%d.%m %H:%M} "
               f"({len(seg)} ч). {descr}. Причина: {cause}. "
               + (f"Потери мощности до {peak_loss_pct:.0f} %. " if not np.isnan(peak_loss_pct) else "")
               + (f"Датчик льда может остановить до {max_wtg} ВЭУ. " if max_wtg else "")
               + (f"Ожидаемые потери ≈{loss:.0f} МВт·ч. " if not np.isnan(loss) else "")
               + f"Достоверность: {conf}.")

        rows.append({
            "level": level, "level_name": name,
            "start": start, "end": end, "duration_h": len(seg),
            "lead_h": round(lead, 1), "confidence": conf,
            "cause": cause, "signature": signature,
            "peak_class": pk["icing_class"],
            "max_stopped_turbines": max_wtg,
            "peak_loss_pct": round(peak_loss_pct, 0) if not np.isnan(peak_loss_pct) else np.nan,
            "turbine_stop_hours": round(tsh, 1),
            "loss_mwh": round(loss, 1) if not np.isnan(loss) else np.nan,
            "message": msg,
        })
    return pd.DataFrame(rows)


def render_icing_streamlit(icing: pd.DataFrame, power_df: pd.DataFrame,
                           alerts: pd.DataFrame, n_turbines: int = 24):
    """Готовый блок интерфейса для Streamlit."""
    import streamlit as st

    st.subheader("Прогноз обледенения")
    if alerts.empty:
        st.success("Обледенение в горизонте прогноза не ожидается.")
    else:
        for _, a in alerts.sort_values("start").iterrows():
            box = {1: st.info, 2: st.warning, 3: st.error}[a["level"]]
            box(f"**{a['message']}**  \n_Признаки:_ {a['signature']}")

    s = icing_summary(power_df, icing, n_turbines)
    c1, c2, c3 = st.columns(3)
    c1.metric("Выработка с учётом льда, МВт·ч", f"{s['energy_icing_mwh']:,.0f}".replace(",", " "),
              f"−{s['loss_mwh']:,.0f}".replace(",", " "))
    c2.metric("Часы с льдом на лопастях", s["iced_hours"])
    c3.metric("Машино-часы остановов", f"{s['turbine_stop_hours']:.0f}")

    chart = power_df[["power_clean_mw", "power_icing_mw"]].rename(columns={
        "power_clean_mw": "Без учёта льда, МВт", "power_icing_mw": "С учётом льда, МВт"})
    st.line_chart(chart)
    st.area_chart(icing[["ice_load"]].rename(columns={"ice_load": "Ледовая нагрузка (0–1)"}))
    with st.expander("Почасовая таблица"):
        st.dataframe(icing)


# ---------------------------------------------------------------------------
# Загрузка прогноза Open-Meteo (одним запросом — и для выработки, и для льда)
# ---------------------------------------------------------------------------

# Координаты ВЭС «Хромтау» (как в приложении)
SITE_LAT, SITE_LON = 50.334336, 58.612371
SITE_TZ = "Asia/Aqtobe"  # UTC+5


def fetch_open_meteo(lat: float = SITE_LAT, lon: float = SITE_LON,
                     days: int = 5, model: str = "best_match",
                     api_key: str | None = None) -> pd.DataFrame:
    """
    Почасовой прогноз Open-Meteo на `days` суток. Ветер — в м/с
    (поэтому в icing_model передавайте IcingParams(wind_unit="ms")).
    wind_speed_120m можно использовать и для кривой мощности вместо
    пересчёта ветра с 10 м.
    model: "best_match", "ecmwf_ifs025", "icon_seamless", "gfs_seamless" и др.
    api_key: для коммерческой подписки (customer-api.open-meteo.com).
    """
    import requests

    hourly = sorted(set(ICING_HOURLY_VARS + POWER_HOURLY_VARS))
    base = ("https://customer-api.open-meteo.com/v1/forecast" if api_key
            else "https://api.open-meteo.com/v1/forecast")
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": ",".join(hourly),
        "forecast_days": days,
        "wind_speed_unit": "ms",
        "timezone": SITE_TZ,
    }
    if model and model != "best_match":
        params["models"] = model
    if api_key:
        params["apikey"] = api_key
    r = requests.get(base, params=params, timeout=30)
    if r.status_code != 200:
        try:
            reason = r.json().get("reason", r.text)
        except Exception:
            reason = r.text
        raise RuntimeError(f"Open-Meteo вернул ошибку {r.status_code}: {reason}")
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df.pop("time"))
    return df.set_index("time")


def wind_at_hub(wx: pd.DataFrame, hub_height: float) -> pd.Series:
    """
    Ветер на высоте ступицы: интерполяция по логарифму высоты между
    доступными уровнями Open-Meteo 10/80/120/180 м (м/с). Если у модели
    нет какого-то уровня (null), берутся остальные.
    """
    levels = [(h, f"wind_speed_{h}m") for h in (10, 80, 120, 180)]
    if not any(c in wx.columns for _, c in levels):
        raise ValueError("В прогнозе нет скорости ветра на высотах")
    return _interp_rows(wx, levels, hub_height, log_x=True).rename("wind_hub")


def check_weather(wx: pd.DataFrame) -> pd.DataFrame:
    """
    Проверка полноты метеоданных: для каждой нужной переменной — получена ли,
    доля пропусков, диапазон, для чего нужна.
    """
    purpose = {
        "wind_speed_10m": "выработка (ветер, запасной уровень)",
        "wind_speed_80m": "выработка (ветер на ступице)",
        "wind_speed_120m": "выработка (ветер на ступице)",
        "wind_speed_180m": "выработка (ветер на ступице)",
        "wind_direction_120m": "справочно",
        "wind_gusts_10m": "справочно",
        "temperature_2m": "плотность воздуха, обледенение",
        "temperature_80m": "T на ступице",
        "temperature_120m": "T на ступице",
        "temperature_180m": "T на ступице",
        "surface_pressure": "плотность воздуха, высота ротора в гПа",
        "relative_humidity_2m": "плотность воздуха, запасная влажность",
        "relative_humidity_1000hPa": "влажность на ступице",
        "relative_humidity_975hPa": "влажность на ступице",
        "relative_humidity_950hPa": "влажность на ступице",
        "relative_humidity_925hPa": "влажность на ступице",
        "dew_point_2m": "справочно",
        "cloud_cover_low": "обледенение: облако на роторе",
        "visibility": "обледенение: туман",
        "precipitation": "обледенение: ледяной дождь",
        "weather_code": "обледенение: коды 45, 48, 56/57, 66/67",
        "shortwave_radiation": "сход льда от солнца",
    }
    critical = {"wind_speed_120m", "temperature_2m", "surface_pressure",
                "relative_humidity_950hPa", "cloud_cover_low", "weather_code"}
    rows = []
    for v in sorted(set(ICING_HOURLY_VARS + POWER_HOURLY_VARS)):
        if v in wx.columns:
            s = pd.to_numeric(wx[v], errors="coerce")
            miss = float(s.isna().mean() * 100)
            rng = f"{s.min():.1f} … {s.max():.1f}" if s.notna().any() else "—"
            status = "✅" if miss == 0 else ("⚠️" if miss < 100 else "❌ нет данных")
        else:
            miss, rng, status = 100.0, "—", "❌ не получена"
        rows.append({"Переменная": v, "Статус": status, "Пропуски, %": round(miss, 1),
                     "Диапазон": rng, "Назначение": purpose.get(v, ""),
                     "Критична": "да" if v in critical else ""})
    return pd.DataFrame(rows)





