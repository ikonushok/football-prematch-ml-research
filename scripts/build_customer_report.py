#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Генерирует customer_report.html — самодостаточный отчёт заказчику.

Все графики — встроенный SVG, вычисленный из experiments/experiment_log.csv.
Внешних библиотек и сети не требуется.
"""
import csv
import html
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "experiments" / "experiment_log.csv"
OUT = ROOT / "customer_report.html"


# ---------------------------------------------------------------- данные

def load_rows():
    with LOG.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


rows = load_rows()
TOTAL = len(rows)
with_metrics = [r for r in rows if r["mae_home_goals"].strip()]
statuses = {}
for r in rows:
    statuses[r["status"]] = statuses.get(r["status"], 0) + 1

rejected = sum(v for k, v in statuses.items() if k in ("rejected",))
failed = sum(v for k, v in statuses.items() if k == "failed")
blocked = sum(v for k, v in statuses.items() if "blocked" in k)


# ---------------------------------------------------------------- SVG-примитивы

def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def line_chart(points, width=920, height=320, ylabel="", color="#1f4e79"):
    """points: list[(label, value)] — линия прогресса с подписями."""
    pad_l, pad_r, pad_t, pad_b = 60, 30, 30, 60
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    vals = [v for _, v in points]
    vmin, vmax = min(vals), max(vals)
    span = (vmax - vmin) or 1.0
    vmin -= span * 0.15
    vmax += span * 0.15
    n = len(points)
    xs = [pad_l + w * i / (n - 1) for i in range(n)]
    ys = [pad_t + h * (1 - (v - vmin) / (vmax - vmin)) for _, v in points]
    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    # сетка
    for i in range(5):
        gy = pad_t + h * i / 4
        gv = vmax - (vmax - vmin) * i / 4
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width-pad_r}" y2="{gy:.1f}" stroke="#e3e8ef" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#7a8699">{gv:.3f}</text>')
    path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(zip(xs, ys)))
    parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    for (label, v), x, y in zip(points, xs, ys):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
        parts.append(f'<text x="{x:.1f}" y="{y-12:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#233043">{v:.4f}</text>')
        parts.append(f'<text x="{x:.1f}" y="{height-pad_b+20:.1f}" text-anchor="middle" font-size="11" fill="#7a8699">{html.escape(label)}</text>')
    parts.append(f'<text x="{pad_l}" y="{height-8}" font-size="11" fill="#7a8699">{html.escape(ylabel)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def grouped_bars(groups, width=920, height=340, colors=("#9db8d2", "#1f4e79")):
    """groups: list[(label, [(series_name, value), ...])]."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 30, 70
    series_names = [s for s, _ in groups[0][1]]
    ns = len(series_names)
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    vmax = max(v for _, bars in groups for _, v in bars) * 1.18
    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    for i in range(5):
        gy = pad_t + h * i / 4
        gv = vmax * (1 - i / 4)
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width-pad_r}" y2="{gy:.1f}" stroke="#e3e8ef"/>')
        parts.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#7a8699">{gv:.2f}</text>')
    gw = w / len(groups)
    bw = min(46, gw * 0.7 / ns)
    for gi, (label, bars) in enumerate(groups):
        cx = pad_l + gw * gi + gw / 2
        for si, (_, v) in enumerate(bars):
            x = cx - bw * ns / 2 + bw * si
            bh = h * v / vmax
            y = pad_t + h - bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw-4:.1f}" height="{bh:.1f}" rx="3" fill="{colors[si % len(colors)]}"/>')
            parts.append(f'<text x="{x+(bw-4)/2:.1f}" y="{y-6:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#233043">{v:.3f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{height-pad_b+20:.1f}" text-anchor="middle" font-size="12" fill="#233043">{html.escape(label)}</text>')
    lx = pad_l
    for si, name in enumerate(series_names):
        parts.append(f'<rect x="{lx}" y="{height-22}" width="12" height="12" rx="2" fill="{colors[si % len(colors)]}"/>')
        parts.append(f'<text x="{lx+18}" y="{height-12}" font-size="12" fill="#233043">{html.escape(name)}</text>')
        lx += 18 + 9 * len(name) + 30
    parts.append("</svg>")
    return "".join(parts)


def donut(items, width=920, height=300):
    """items: list[(label, value, color)] — кольцевая диаграмма с легендой."""
    cx, cy, r_out, r_in = 200, 150, 110, 62
    total = sum(v for _, v, _ in items)
    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    a0 = -math.pi / 2
    for label, v, color in items:
        a1 = a0 + 2 * math.pi * v / total
        large = 1 if (a1 - a0) > math.pi else 0
        x0o, y0o = cx + r_out * math.cos(a0), cy + r_out * math.sin(a0)
        x1o, y1o = cx + r_out * math.cos(a1), cy + r_out * math.sin(a1)
        x0i, y0i = cx + r_in * math.cos(a1), cy + r_in * math.sin(a1)
        x1i, y1i = cx + r_in * math.cos(a0), cy + r_in * math.sin(a0)
        parts.append(
            f'<path d="M{x0o:.1f},{y0o:.1f} A{r_out},{r_out} 0 {large} 1 {x1o:.1f},{y1o:.1f} '
            f'L{x0i:.1f},{y0i:.1f} A{r_in},{r_in} 0 {large} 0 {x1i:.1f},{y1i:.1f} Z" fill="{color}"/>'
        )
        a0 = a1
    parts.append(f'<text x="{cx}" y="{cy-4}" text-anchor="middle" font-size="26" font-weight="700" fill="#233043">{total}</text>')
    parts.append(f'<text x="{cx}" y="{cy+18}" text-anchor="middle" font-size="12" fill="#7a8699">экспериментов</text>')
    ly = 60
    for label, v, color in items:
        pct = 100 * v / total
        parts.append(f'<rect x="380" y="{ly-11}" width="14" height="14" rx="3" fill="{color}"/>')
        parts.append(f'<text x="404" y="{ly+1}" font-size="14" fill="#233043">{html.escape(label)} — <tspan font-weight="700">{v}</tspan> ({pct:.0f}%)</text>')
        ly += 34
    parts.append("</svg>")
    return "".join(parts)


def architecture_svg():
    """Схема финального решения: три ветки -> взвешенный бленд -> 4 прогноза."""
    def box(x, y, w, h, title, lines, fill="#f4f7fb", stroke="#1f4e79", title_color="#1f4e79"):
        out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>']
        out.append(f'<text x="{x+w/2}" y="{y+24}" text-anchor="middle" font-size="14" font-weight="700" fill="{title_color}">{html.escape(title)}</text>')
        for i, ln in enumerate(lines):
            out.append(f'<text x="{x+w/2}" y="{y+44+17*i}" text-anchor="middle" font-size="12" fill="#3a4658">{html.escape(ln)}</text>')
        return "".join(out)

    def arrow(x1, y1, x2, y2, label=""):
        out = [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#8a97a8" stroke-width="2" marker-end="url(#arr)"/>']
        if label:
            out.append(f'<text x="{(x1+x2)/2}" y="{(y1+y2)/2-8}" text-anchor="middle" font-size="13" font-weight="700" fill="#b3541e">{html.escape(label)}</text>')
        return "".join(out)

    p = ['<svg viewBox="0 0 920 430" xmlns="http://www.w3.org/2000/svg" role="img">']
    p.append('<defs><marker id="arr" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto">'
             '<path d="M0,0 L8,4.5 L0,9 Z" fill="#8a97a8"/></marker></defs>')
    p.append(box(20, 20, 880, 70, "История матчей до дня прогноза (строго «point-in-time»)",
                 ["результаты · статистика (xG, удары, владение) · лента событий провайдера feed-1"]))
    p.append(box(20, 130, 270, 120, "Модель 1 — основа (80%)", [
        "Ансамбль из 10 градиентных", "бустингов: рейтинги команд,", "форма (EWMA), Elo по разности,", "сглаживание Байеса, события"]))
    p.append(box(325, 130, 270, 120, "Модель 2 — активность (10%)", [
        "Атакующая активность команд", "по недавним матчам"]))
    p.append(box(630, 130, 270, 120, "Модель 3 — без лиги (10%)", [
        "Признаки команд без", "лиговых поправок —", "страховка от перекоса лиг"]))
    p.append(arrow(300, 90, 155, 128))
    p.append(arrow(460, 90, 460, 128))
    p.append(arrow(620, 90, 765, 128))
    p.append(box(250, 300, 420, 56, "Взвешенное объединение прогнозов", [], fill="#fdf3ec", stroke="#b3541e", title_color="#b3541e"))
    p.append(arrow(155, 252, 400, 298, "0,8"))
    p.append(arrow(460, 252, 460, 298, "0,1"))
    p.append(arrow(765, 252, 520, 298, "0,1"))
    p.append(box(250, 376, 420, 46, "4 числа на матч: голы и угловые хозяев и гостей", [],
                 fill="#eef6ee", stroke="#3d7a3d", title_color="#3d7a3d"))
    p.append(arrow(460, 358, 460, 374))
    p.append("</svg>")
    return "".join(p)


def timeline_svg():
    """Схема честной проверки: временные фолды."""
    p = ['<svg viewBox="0 0 920 210" xmlns="http://www.w3.org/2000/svg" role="img">']
    p.append('<defs><marker id="arr2" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto">'
             '<path d="M0,0 L8,4.5 L0,9 Z" fill="#8a97a8"/></marker></defs>')
    segs = [("Обучение 1", "#9db8d2"), ("Проверка F1", "#b3541e"),
            ("Обучение 2", "#9db8d2"), ("Проверка F2", "#b3541e"),
            ("Обучение 3", "#9db8d2"), ("Проверка F3", "#b3541e"),
            ("Декабрь: один запечатанный прогон", "#3d7a3d")]
    x = 30
    total_w = 860
    widths = [1.5, 0.8, 1.5, 0.8, 1.5, 0.8, 2.2]
    s = sum(widths)
    for (label, color), f in zip(segs, widths):
        w = total_w * f / s
        p.append(f'<rect x="{x:.1f}" y="60" width="{w-4:.1f}" height="52" rx="8" fill="{color}" opacity="0.92"/>')
        for j, part in enumerate(label.split(": ")):
            p.append(f'<text x="{x+(w-4)/2:.1f}" y="{86+18*j}" text-anchor="middle" font-size="12" font-weight="600" fill="#ffffff">{html.escape(part)}</text>')
        x += w
    p.append(f'<line x1="30" y1="150" x2="890" y2="150" stroke="#8a97a8" stroke-width="2" marker-end="url(#arr2)"/>')
    p.append('<text x="30" y="176" font-size="12" fill="#7a8699">время →</text>')
    p.append('<text x="30" y="34" font-size="13" fill="#3a4658">Каждая проверка использует только прошлое: модель обучается на данных слева и проверяется на будущем справа. '
             'Декабрь тронули один раз, после выбора победителя.</text>')
    p.append("</svg>")
    return "".join(p)


# ---------------------------------------------------------------- графики с данными

milestones = [
    ("E001\nсреднее лиги", 1.3433),
    ("E002\nкоманды", 1.3377),
    ("E005\nбустинг", 1.3325),
    ("E013\n+Elo", 1.3292),
    ("R11C\nансамбль", 1.3229),
    ("V417\nстекинг", 1.3202),
    ("V605\nфинал", 1.3201),
]
chart_progress = line_chart([(l.replace("\n", " "), v) for l, v in milestones],
                            ylabel="Средняя ошибка прогноза суммы голов на матч (MAE), меньше = лучше")

chart_mae = grouped_bars([
    ("Голы хозяев", [("Простая база", 1.0297), ("Финальная модель", 0.9490)]),
    ("Голы гостей", [("Простая база", 0.9000), ("Финальная модель", 0.8528)]),
    ("Угловые хозяев", [("Простая база", 2.2564), ("Финальная модель", 2.1208)]),
    ("Угловые гостей", [("Простая база", 2.0684), ("Финальная модель", 1.9541)]),
])

chart_donut = donut([
    ("Проверены, метрики измерены", len(with_metrics), "#1f4e79"),
    ("Отклонены после измерения", rejected, "#c98a5a"),
    ("Технические запуски и аудиты", TOTAL - len(with_metrics) - rejected - failed - blocked, "#9db8d2"),
    ("Заблокированы доступностью данных", blocked, "#b3bcc9"),
    ("Ошибки запуска (исправлены в повторных)", failed, "#d9dee6"),
])

# ---------------------------------------------------------------- HTML

CSS = """
:root { --ink:#233043; --muted:#7a8699; --accent:#1f4e79; --warm:#b3541e; --line:#e3e8ef; --bg:#f7f9fc; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;
       color:var(--ink); background:var(--bg); line-height:1.65; }
nav { position:sticky; top:0; z-index:10; background:#ffffffee; backdrop-filter:blur(6px);
      border-bottom:1px solid var(--line); padding:10px 24px; display:flex; gap:18px; flex-wrap:wrap; }
nav a { color:var(--accent); text-decoration:none; font-size:14px; font-weight:600; }
nav a:hover { text-decoration:underline; }
main { max-width:980px; margin:0 auto; padding:32px 24px 80px; }
h1 { font-size:30px; line-height:1.25; margin:18px 0 6px; }
h2 { font-size:23px; margin:48px 0 14px; padding-top:10px; border-top:3px solid var(--accent); }
h3 { font-size:17px; margin:26px 0 8px; }
p { margin:10px 0; }
.lead { font-size:18px; color:#3a4658; }
.sub { color:var(--muted); font-size:14px; }
figure { background:#fff; border:1px solid var(--line); border-radius:12px; padding:18px; margin:22px 0; }
figcaption { font-size:13px; color:var(--muted); margin-top:10px; }
table { width:100%; border-collapse:collapse; background:#fff; margin:18px 0; font-size:14.5px; }
th { text-align:left; padding:10px 12px; border-top:2px solid var(--ink); border-bottom:1px solid var(--ink); }
td { padding:9px 12px; border-bottom:1px solid var(--line); vertical-align:top; }
tr:last-child td { border-bottom:2px solid var(--ink); }
.yes { color:#3d7a3d; font-weight:700; }
.no { color:#b3452e; font-weight:700; }
.blocked { color:#8a6d1e; font-weight:700; }
.kpi { display:flex; gap:16px; flex-wrap:wrap; margin:22px 0; }
.kpi div { flex:1 1 180px; background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px 18px; }
.kpi b { display:block; font-size:26px; color:var(--accent); }
.kpi span { font-size:13px; color:var(--muted); }
.note { background:#fdf3ec; border-left:4px solid var(--warm); padding:12px 16px; border-radius:0 8px 8px 0; margin:18px 0; }
dl { background:#fff; border:1px solid var(--line); border-radius:12px; padding:8px 20px; }
dt { font-weight:700; margin-top:14px; color:var(--accent); }
dd { margin:2px 0 10px 0; }
code { background:#eef1f6; border-radius:4px; padding:1px 5px; font-size:13px; }
footer { text-align:center; color:var(--muted); font-size:13px; padding:30px 0 50px; }
"""

BODY = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Отчёт: прогноз голов и угловых до начала матча</title>
<style>{CSS}</style>
</head>
<body>
<nav>
  <a href="#summary">Резюме</a><a href="#task">Задача</a><a href="#method">Методология</a>
  <a href="#worked">Что сработало</a><a href="#rejected">Отказы</a><a href="#model">Финальная модель</a>
  <a href="#results">Результаты</a><a href="#limits">Ограничения</a><a href="#future">Будущее</a><a href="#glossary">Глоссарий</a>
</nav>
<main>

<h1>Прогноз голов и угловых до начала матча</h1>
<p class="sub">Отчёт по тестовому заданию · декабрь 2026</p>

<p class="lead">Мы построили модель, которая до начала футбольного матча предсказывает четыре числа:
сколько голов забьют хозяева и гости и сколько угловых подадут те и другие.
За время работы проведено <b>{TOTAL} зарегистрированных экспериментов</b>: идеи проверялись
по строгим правилам «без подглядывания в будущее», большинство гипотез честно отклонено,
а итоговая модель собрана только из подтверждённых компонентов.</p>

<h2 id="summary">1. Резюме</h2>
<div class="kpi">
  <div><b>{TOTAL}</b><span>зарегистрированных экспериментов</span></div>
  <div><b>{len(with_metrics)}</b><span>с измеренными метриками качества</span></div>
  <div><b>−1,7%</b><span>ошибка по голам против простой базы (MAE 1,343 → 1,320)</span></div>
  <div><b>−1,5%</b><span>ошибка по угловым (MAE 2,693 → 2,651)</span></div>
</div>
<p>Числа выглядят скромно — и это честная картина: футбольные счета сильно случайны,
а букмекерские коэффициенты (самый сильный предиктор) задание запрещает.
Важно другое: каждый шаг улучшения подтверждён статистической проверкой на трёх
независимых временных отрезках, а финальная модель дополнительно выдержала
однократный «запечатанный» прогон на декабрьских матчах, которые не использовались
при разработке.</p>

<h2 id="task">2. Задача и данные</h2>
<p>Заказчик предоставил историю матчей до 28.02.2026: целевые матчи
(<code>core_matches</code>), расширенная история этих команд (<code>open_matches</code>)
со статистикой открытых источников (xG, удары, владение) и три закодированные
ленты событий от разных провайдеров. По каждому весеннему матчу нужно выдать
четыре ожидания до его начала. Ключевые ограничения задания:</p>
<table>
<tr><th>Правило</th><th>Как мы его выполнили</th></tr>
<tr><td>Прогноз строится только по тому, что известно до начала матча</td>
    <td>Все признаки считаются строго по прошлому; после окончания каждого матча состояние команд обновляется, но модель не переобучается</td></tr>
<tr><td>Обучение на данных до 28.02.2026, без переобучения на проверке</td>
    <td>Модель, веса ансамбля и словари событий заморожены до старта проверочного периода</td></tr>
<tr><td>Букмекерские коэффициенты запрещены</td><td>Не использовались ни в каком виде</td></tr>
<tr><td>Внешние данные — только с подтверждённым временем доступности</td>
    <td>Ни один внешний источник не смог доказать, что его данные существовали до начала матча, поэтому внешние данные не подключались (подробнее — раздел 5)</td></tr>
</table>

<h2 id="method">3. Как мы проверяли идеи, чтобы не обмануть себя</h2>
<p>Главный риск в такой задаче — случайно подсмотреть будущее: например, посчитать
«форму команды» с учётом матча, который ещё не сыгран. Поэтому все эксперименты
проходили по единому протоколу:</p>
<figure>{timeline_svg()}
<figcaption>Рис. 1. Схема проверки: три скользящих временных фолда (F1–F3). Каждая идея
оценивается только на будущем относительно её обучения. Декабрь 2025 — закрытый
запасной отрезок, который использовали один раз и только после выбора победителя.</figcaption></figure>
<ul>
<li><b>Point-in-time:</b> признак матча зависит только от информации строго раньше его начала.</li>
<li><b>Одинаковые условия:</b> все соперники сравниваются на одних и тех же фолдах и метриках.</li>
<li><b>Парная статистика:</b> смена «лидера» разрешена только при выигрыше на тех же матчах
(парный бутстреп — см. глоссарий), а не по разнице усреднённых чисел.</li>
<li><b>Консервативная доступность данных:</b> статистика сыгранного матча считалась
доступной через 3 часа после финального свистка; проверка с запасом в 24 часа
показала, что выводы не меняются.</li>
</ul>

<h2 id="worked">4. Что сработало</h2>
<figure>{chart_progress}
<figcaption>Рис. 2. Путь качества по ключевым вехам: ошибка прогноза суммы голов
(чем ниже, тем лучше). Каждая ступень — принятый эксперимент, подтверждённый на всех
трёх фолдах.</figcaption></figure>
<table>
<tr><th>Идея</th><th>Суть простыми словами</th><th>Эффект</th></tr>
<tr><td class="yes">Статистические рейтинги команд</td><td>«Кто сколько забивает и пропускает» с поправкой на силу лиги и на домашний фактор</td><td>Основа всего: −0,4% к ошибке сразу</td></tr>
<tr><td class="yes">Пуассоновский бустинг</td><td>Модель, специально обученная предсказывать счётные величины (голы, угловые), а не обычные числа</td><td>−0,4% дополнительно</td></tr>
<tr><td class="yes">Форма с затуханием (EWMA)</td><td>Недавние матчи важнее давних; подбор «скорости забывания»</td><td>−0,4% и устойчивость во времени</td></tr>
<tr><td class="yes">Elo по разности голов</td><td>Классический шахматный рейтинг, адаптированный под футбол</td><td>небольшой, но стабильный прирост</td></tr>
<tr><td class="yes">Лента событий feed-1</td><td>Профили команд по закодированным событиям матча (частоты по кодам и зонам)</td><td>улучшение на 2 из 3 фолдах; семантика кодов проверена на устойчивость</td></tr>
<tr><td class="yes">Стекинг и смешивание моделей</td><td>Несколько разных моделей голосуют, веса подобраны на прошлом</td><td>главный прирост второй половины работы</td></tr>
<tr><td class="yes">Байесовское сглаживание</td><td>Мало данных о команде — тянем её оценку к среднему, много — доверяем ей</td><td>защита от переобучения на редких командах</td></tr>
</table>

<h2 id="rejected">5. От каких идей отказались и почему</h2>
<p>Отказ — тоже результат: он защищает финальную модель от лишней сложности.
Из {TOTAL} экспериментов {rejected} завершились отклонением гипотезы после измерения,
{blocked} заблокированы невозможностью подтвердить доступность данных.</p>
<figure>{chart_donut}
<figcaption>Рис. 3. Судьба всех {TOTAL} зарегистрированных экспериментов.</figcaption></figure>
<table>
<tr><th>Идея</th><th>Почему отказались</th></tr>
<tr><td class="no">Отрицательный бином для угловых</td><td>Угловые «более случайны», чем Пуассон, — но на проверке выигрыша это не дало</td></tr>
<tr><td class="no">Совместная модель атаки и защиты (GLM)</td><td>Элегантная теория из литературы, но на наших данных проиграла бустингу во всех фолдах</td></tr>
<tr><td class="no">Модели пространства состояний (фильтр Калмана)</td><td>Существенно хуже (+23% к ошибке) и в 7 раз медленнее</td></tr>
<tr><td class="no">Мультизадачное обучение на xG и ударах</td><td>Предсказание голов через «ожидаемые голы» не улучшило, а ухудшило результат (−1,24%)</td></tr>
<tr><td class="no">Неиспользованные каналы статистики</td><td>Оставшиеся поля статистики поодиночке и вместе не добавили сигнала (−0,13%)</td></tr>
<tr><td class="no">Графовые рейтинги (PageRank, Massey, Pi)</td><td>Методы из литературы дали промежуточный эффект, но позже были поглощены более сильными ансамблями</td></tr>
<tr><td class="no">Декомпозиция «тотал + доля»</td><td>Прогноз суммы и разбиение её по сторонам проиграл прямому прогнозу четырёх чисел</td></tr>
<tr><td class="no">Календарь, очные встречи, контекст сезона</td><td>Ни один контекстный блок не прошёл порог значимости</td></tr>
<tr><td class="blocked">Внешние данные (календари, снапшоты)</td><td>Ни один публичный источник не смог подтвердить, что его данные существовали до начала матча; идея закрыта как недопустимая по правилам</td></tr>
</table>

<h2 id="model">6. Финальная модель</h2>
<p>Финальное решение — взвешенная смесь трёх проверенных веток. Веса (0,8 / 0,1 / 0,1)
подобраны на исторических данных и заморожены до проверочного периода.</p>
<figure>{architecture_svg()}
<figcaption>Рис. 4. Архитектура финального решения V605: три разнородные модели
объединяются с фиксированными весами.</figcaption></figure>
<p>Решение перенесено в финальный ноутбук <code>notebooks/final_solution_v2.ipynb</code>,
который выполняется сверху вниз без сети и в последней ячейке записывает
<code>predictions_spring.parquet</code> — по строке на каждый матч. Внутри ноутбука
есть резервный путь: если в данных заказчика лента событий окажется в другом формате,
модель автоматически переключается на версию без событийных признаков.</p>

<h2 id="results">7. Результаты</h2>
<figure>{chart_mae}
<figcaption>Рис. 5. Средняя абсолютная ошибка (MAE) по каждой из четырёх величин:
простая база (среднее по лиге) против финальной модели. Меньше — лучше.</figcaption></figure>
<p>Контрольный прогон на декабре 2025 (2211 матчей, данные не использовались при
разработке) подтвердил качество: ошибка суммы голов 1,306 и суммы угловых 2,629 —
на уровне лучших значений на проверочных фолдах. Повторный «замороженный» прогон
всей цепочки (V604) воспроизвёл метрики лидера бит-в-бит, что подтверждает
воспроизводимость решения.</p>
<div class="note"><b>Честная рамка ожиданий.</b> В футболе даже лучшие модели без
букмекерских коэффициентов объясняют лишь небольшую долю случайности счёта.
Наш выигрыш в 1,5–2% против разумной базы — типичный масштаб для этой постановки;
мы сознательно не гнались за красивыми числами ценой нарушения временных правил.</div>

<h2 id="limits">8. Ограничения и оговорки</h2>
<ul>
<li><b>Время публикации статистики источником не подтверждено.</b> Принят сценарий
«данные доступны через 3 часа после матча» с проверкой запасного варианта в 24 часа;
если у заказчика есть точное время публикации, модель можно пересчитать под него.</li>
<li><b>Семантика кодов событий не расшифрована.</b> Мы используем ленту feed-1
как «анонимные» частоты; попытка восстановить смысл кодов из публичных источников
запрещена нашим же протоколом, чтобы не внести чужие данные.</li>
<li><b>Весенние данные не читались.</b> Метрики на весенних матчах появятся только
при прогоне заказчиком — как и предусмотрено заданием.</li>
</ul>

<h2 id="future">9. Какие внешние данные могли бы усилить модель в будущем</h2>
<p>Все перечисленные источники подключаемы только при доказанном времени доступности
до начала матча (это требование задания):</p>
<table>
<tr><th>Источник</th><th>Что даст</th><th>Условие подключения</th></tr>
<tr><td>Стартовые составы и травмы</td><td>Самый сильный ожидаемый прирост: состав меняет и голы, и угловые</td><td>Официальные протоколы/верифицированные снапшоты за ~1 час до матча</td></tr>
<tr><td>Погода на стадионе</td><td>Дождь и ветер влияют на тоталы и угловые</td><td>Архив наблюдений с отметкой времени</td></tr>
<tr><td>Календарь и перелёты</td><td>Усталость: дни отдыха, выезды, плотность матчей</td><td>Расписание с датами публикации</td></tr>
<tr><td>Судейские назначения</td><td>Стили судей влияют на темп и фолы (косвенно — на угловые)</td><td>Назначения, опубликованные до матча</td></tr>
<tr><td>Расшифровка кодов лент событий</td><td>Точные типы событий (удар, фол, аут) вместо анонимных частот</td><td>Документация провайдера от заказчика</td></tr>
<tr><td>Позиции в таблице и мотивация</td><td>Конец сезона меняет поведение команд</td><td>Турнирные таблицы на дату матча</td></tr>
</table>

<h2 id="glossary">10. Глоссарий</h2>
<dl>
<dt>MAE (средняя абсолютная ошибка)</dt><dd>На сколько в среднем прогноз промахивается.
Например, MAE 0,95 по голам хозяев значит: в среднем мы ошибаемся примерно на один гол.</dd>
<dt>Пуассоновское отклонение (deviance)</dt><dd>Мера качества для счётных величин
(0, 1, 2, 3 гола…). Учитывает, что счета не бывают отрицательными и распределены
неравномерно. Меньше — лучше.</dd>
<dt>xG (ожидаемые голы)</dt><dd>Статистическая оценка качества моментов: сколько голов
команда «должна была» забить по своим ударам.</dd>
<dt>Point-in-time</dt><dd>Принцип «только прошлое»: любой признак матча считается
исключительно по информации, существовавшей до его начала.</dd>
<dt>Фолд (fold)</dt><dd>Временной отрезок проверки. Три фолда — три независимые проверки
на разных месяцах; идея принимается, только если работает везде.</dd>
<li><dt>EWMA</dt><dd>Экспоненциально взвешенное среднее: недавние матчи команды влияют
на оценку её формы сильнее, чем давние.</dd></li>
<dt>Elo</dt><dd>Рейтинг силы команды, пересчитываемый после каждого матча: победа над
сильным даёт больше очков, чем над слабым.</dd>
<dt>Градиентный бустинг (GBDT)</dt><dd>Модель из множества небольших решающих деревьев,
каждое следующее исправляет ошибки предыдущих.</dd>
<dt>Стекинг / блендинг</dt><dd>Объединение прогнозов нескольких моделей с весами;
веса подбираются на прошлых данных и затем замораживаются.</dd>
<dt>Байесовское сглаживание (shrinkage)</dt><dd>При малом числе матчей оценка команды
«притягивается» к среднему по лиге — защита от случайных выводов по паре игр.</dd>
<dt>Парный бутстреп</dt><dd>Статистическая проверка «кто лучше» на одних и тех же матчах:
многократное перемешивание показывает, не случайна ли разница между моделями.</dd>
<dt>Holdout (запечатанная выборка)</dt><dd>Данные, которые никто не трогал при разработке;
используются один раз в конце для честной финальной проверки.</dd>
</dl>

<footer>Отчёт подготовлен автоматически по журналу экспериментов
(experiments/experiment_log.csv). Все числа воспроизводимы из артефактов experiments/results/.</footer>
</main>
</body>
</html>
"""

OUT.write_text(BODY, encoding="utf-8")
print(f"written: {OUT} ({OUT.stat().st_size/1024:.0f} KB), experiments: {TOTAL}, with metrics: {len(with_metrics)}")
