import os
import time
import re
import math
import glob
import pickle
import itertools
from datetime import datetime, timezone, timedelta
import streamlit as st
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# ==========================================
# ページ設定（スマホ画面最適化）
# ==========================================
st.set_page_config(
    page_title="BOAT AI PRO",
    page_icon="🚤",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# カスタムCSS（スマホ向けダーク＆カードUI）
st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 600px; }
    .race-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
    }
    .badge-ev {
        background-color: #1f6feb;
        color: white;
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 0.85rem;
    }
    .badge-hot {
        background-color: #da3633;
        color: white;
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 0.85rem;
    }
    .waku-1 { background:#ffffff; color:#000; padding:2px 7px; border-radius:4px; font-weight:bold; }
    .waku-2 { background:#222222; color:#fff; border:1px solid #555; padding:2px 7px; border-radius:4px; font-weight:bold; }
    .waku-3 { background:#d93829; color:#fff; padding:2px 7px; border-radius:4px; font-weight:bold; }
    .waku-4 { background:#2563eb; color:#fff; padding:2px 7px; border-radius:4px; font-weight:bold; }
    .waku-5 { background:#eab308; color:#000; padding:2px 7px; border-radius:4px; font-weight:bold; }
    .waku-6 { background:#16a34a; color:#fff; padding:2px 7px; border-radius:4px; font-weight:bold; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 全24場データベース
# ==========================================
VENUE_DATA = {
    "住之江": {"code": "12", "water": "淡水", "in1": 57.5, "sashi": 1.15, "makuri": 1.00, "tenji_w": 1.1, "note": "イン鉄板級。対抗は2コース差しと3コースまくり差し"},
    "大村": {"code": "24", "water": "海水", "in1": 64.5, "sashi": 0.95, "makuri": 0.90, "tenji_w": 1.0, "note": "イン聖地。基本は1号艇頭固定で2・3着のヒモ選び"},
    "徳山": {"code": "18", "water": "海水", "in1": 64.0, "sashi": 0.95, "makuri": 0.95, "tenji_w": 1.0, "note": "全国トップクラスのイン王国。逆転は2コース差しまで"},
    "芦屋": {"code": "21", "water": "淡水", "in1": 61.5, "sashi": 1.00, "makuri": 1.00, "tenji_w": 1.0, "note": "イン超強力。モーニングは1号艇中心で堅い決着"},
    "下関": {"code": "19", "water": "海水", "in1": 60.5, "sashi": 1.00, "makuri": 1.05, "tenji_w": 1.1, "note": "通年ナイターでイン強固。展示気配が良い艇をヒモに"},
    "尼崎": {"code": "13", "water": "淡水", "in1": 58.0, "sashi": 1.10, "makuri": 1.05, "tenji_w": 1.1, "note": "イン信頼度高い。センター勢の攻めを受け止めやすい"},
    "常滑": {"code": "08", "water": "海水", "in1": 57.5, "sashi": 1.05, "makuri": 1.05, "tenji_w": 1.1, "note": "イン強め。伊勢湾からの向かい風が強い日はダッシュ警戒"},
    "児島": {"code": "16", "water": "海水", "in1": 56.5, "sashi": 1.10, "makuri": 1.10, "tenji_w": 1.1, "note": "イン優勢。潮位が高い時間帯はインが流れやすくなる"},
    "津": {"code": "09", "water": "汽水", "in1": 56.5, "sashi": 1.10, "makuri": 1.05, "tenji_w": 1.1, "note": "イン堅調だが2コース差しも決まる。風向きの変化に注意"},
    "丸亀": {"code": "15", "water": "海水", "in1": 56.0, "sashi": 1.10, "makuri": 1.15, "tenji_w": 1.2, "note": "ナイターはイン強いが、干満差と風次第でセンター一撃"},
    "唐津": {"code": "23", "water": "淡水", "in1": 56.0, "sashi": 1.10, "makuri": 1.15, "tenji_w": 1.2, "note": "イン優勢だが水面広く3・4コースのまくり差しも届く"},
    "蒲郡": {"code": "07", "water": "汽水", "in1": 55.5, "sashi": 1.10, "makuri": 1.15, "tenji_w": 1.2, "note": "ナイターはインやや強め。モーター機力差が素直に出る"},
    "宮島": {"code": "17", "water": "海水", "in1": 55.5, "sashi": 1.10, "makuri": 1.15, "tenji_w": 1.2, "note": "満潮時はうねり発生でイン苦戦、干潮時はスピード戦"},
    "三国": {"code": "10", "water": "淡水", "in1": 55.0, "sashi": 1.15, "makuri": 1.05, "tenji_w": 1.1, "note": "インと2コースの差しが中心。機力差がはっきり出る"},
    "若松": {"code": "20", "water": "海水", "in1": 55.0, "sashi": 1.10, "makuri": 1.15, "tenji_w": 1.2, "note": "ナイターはイン有利だが、風が強い日はセンター勢台頭"},
    "浜名湖": {"code": "06", "water": "汽水", "in1": 51.5, "sashi": 1.15, "makuri": 1.20, "tenji_w": 1.2, "note": "水面広く全速戦。センターのまくり差しが決まりやすい"},
    "びわこ": {"code": "11", "water": "淡水", "in1": 51.5, "sashi": 1.15, "makuri": 1.15, "tenji_w": 1.2, "note": "うねりが出るとインが流れやすく2・3コースにチャンス"},
    "福岡": {"code": "22", "water": "汽水", "in1": 51.5, "sashi": 1.25, "makuri": 1.10, "tenji_w": 1.1, "note": "独特のうねりあり。インが膨らむと2・3コース差し"},
    "多摩川": {"code": "05", "water": "淡水", "in1": 51.0, "sashi": 1.15, "makuri": 1.20, "tenji_w": 1.3, "note": "日本一の静水面。スピード戦になりやすく展示重要"},
    "鳴門": {"code": "14", "water": "海水", "in1": 50.0, "sashi": 1.15, "makuri": 1.25, "tenji_w": 1.2, "note": "インやや弱め。1Mの振り幅大きくまくり・まくり差し多発"},
    "桐生": {"code": "01", "water": "淡水", "in1": 49.5, "sashi": 1.15, "makuri": 1.10, "tenji_w": 1.1, "note": "イン弱め。センター勢のまくり・差しが決まりやすい"},
    "平和島": {"code": "04", "water": "海水", "in1": 46.0, "sashi": 1.20, "makuri": 1.25, "tenji_w": 1.3, "note": "イン受難。展示タイムの良さとセンター勢の攻めが直結"},
    "江戸川": {"code": "03", "water": "汽水", "in1": 45.0, "sashi": 1.30, "makuri": 1.15, "tenji_w": 1.0, "note": "波・潮流の影響大。イン信頼度は低く2・3コース差し有効"},
    "戸田": {"code": "02", "water": "淡水", "in1": 44.5, "sashi": 1.10, "makuri": 1.35, "tenji_w": 1.3, "note": "全国屈指のイン受難水面。3・4コースのまくり一撃注意"}
}

DATA_DIR = "boatrace_data"
os.makedirs(DATA_DIR, exist_ok=True)
MODEL_PATH = os.path.join(DATA_DIR, "boatrace_lgb_model.pkl")

def get_jst_today():
    jst = timezone(timedelta(hours=9))
    return datetime.now(jst).strftime("%Y%m%d")

def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None

# ==========================================
# データ取得＆推論ロジック
# ==========================================
def fetch_3rentan_odds(session, jcd, race_no, date_str):
    url = f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={race_no}&jcd={jcd}&hd={date_str}"
    res = session.get(url, timeout=10)
    res.encoding = res.apparent_encoding
    soup = BeautifulSoup(res.text, "html.parser")
    odds_cells = soup.select("td.oddsPoint")
    if len(odds_cells) < 120:
        return {}
    odds_map = {}
    second_third_pairs = [
        list(itertools.permutations([x for x in range(1, 7) if x != f], 2))
        for f in range(1, 7)
    ]
    for row_idx in range(20):
        for col_idx in range(6):
            cell_idx = row_idx * 6 + col_idx
            if cell_idx < len(odds_cells):
                try:
                    val = float(odds_cells[cell_idx].text.strip())
                    b1 = col_idx + 1
                    b2, b3 = second_third_pairs[col_idx][row_idx]
                    odds_map[f"{b1}-{b2}-{b3}"] = val
                except ValueError:
                    pass
    return odds_map

def calc_probs(racers, model_bundle):
    if model_bundle is not None:
        df_feat = pd.DataFrame([r["features"] for r in racers])
        X = df_feat[model_bundle["feature_cols"]]
        p_win = model_bundle["model_win"].predict_proba(X)[:, 1]
        p_top3 = model_bundle["model_top3"].predict_proba(X)[:, 1]

        w1 = {racers[i]["waku"]: float(p_win[i]) for i in range(6)}
        s1 = sum(w1.values()) or 1.0
        w1 = {k: v / s1 for k, v in w1.items()}
        w23 = {racers[i]["waku"]: float(p_win[i] * 0.4 + p_top3[i] * 0.6) for i in range(6)}

        for i in range(6):
            racers[i]["win_prob"] = round(w1[racers[i]["waku"]] * 100, 1)
            racers[i]["top3_prob"] = round(p_top3[i] * 100, 1)

        probs = {}
        for b1, b2, b3 in itertools.permutations(range(1, 7), 3):
            p1 = w1[b1]
            rem1 = sum(w23[x] for x in range(1, 7) if x != b1) or 1.0
            p2 = w23[b2] / rem1
            rem2 = sum(w23[x] for x in range(1, 7) if x not in (b1, b2)) or 1.0
            p3 = w23[b3] / rem2
            probs[f"{b1}-{b2}-{b3}"] = p1 * p2 * p3
        return probs
    else:
        scores = {r["waku"]: r["base_score"] for r in racers}
        max_s = max(scores.values())
        weights = {w: math.exp((s - max_s) * 0.085) for w, s in scores.items()}
        total_w = sum(weights.values())
        for r in racers:
            r["win_prob"] = round((weights[r["waku"]] / total_w) * 100, 1)
            r["top3_prob"] = min(95.0, round(r["win_prob"] * 2.3, 1))
        probs = {}
        for b1, b2, b3 in itertools.permutations(range(1, 7), 3):
            p1 = weights[b1] / total_w
            rem1 = total_w - weights[b1]
            p2 = weights[b2] / rem1
            rem2 = rem1 - weights[b2]
            p3 = weights[b3] / rem2
            probs[f"{b1}-{b2}-{b3}"] = p1 * p2 * p3
        return probs

def fetch_and_analyze_race(session, venue_name, race_no, date_str, model_bundle, min_ev=1.05):
    v = VENUE_DATA[venue_name]
    jcd = v["code"]

    url_list = f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={race_no}&jcd={jcd}&hd={date_str}"
    res_list = session.get(url_list, timeout=10)
    res_list.encoding = res_list.apparent_encoding
    soup_list = BeautifulSoup(res_list.text, "html.parser")
    tbodies = soup_list.select("div.table1 table tbody.is-fs12")
    if len(tbodies) < 6:
        return None, []

    racers = []
    for i in range(6):
        tb = tbodies[i]
        name_el = tb.select_one("div.is-fs18.is-fBold a")
        name = re.sub(r"\s+", "", name_el.text) if name_el else f"{i+1}号艇"
        rank_el = tb.select_one("div.is-fs11 span")
        rank = rank_el.text.strip() if rank_el else "B1"

        tds = tb.select("td.is-lineH2")
        st_lines = [s.strip() for s in tds[0].stripped_strings] if len(tds) > 0 else []
        avg_st = float(st_lines[-1]) if st_lines and re.match(r"^\d\.\d+$", st_lines[-1]) else 0.17
        nat_lines = [s.strip() for s in tds[1].stripped_strings] if len(tds) > 1 else []
        win_rate = float(nat_lines[0]) if nat_lines and re.match(r"^\d+\.\d+$", nat_lines[0]) else 5.00
        mot_lines = [s.strip() for s in tds[3].stripped_strings] if len(tds) > 3 else []
        motor_2ren = float(mot_lines[1]) if len(mot_lines) > 1 and re.match(r"^\d+\.\d+$", mot_lines[1]) else 30.0

        racers.append({
            "waku": i + 1, "name": name, "rank": rank,
            "win_rate": win_rate, "avg_st": avg_st, "motor": motor_2ren,
            "tenji": None, "course": i + 1
        })

    time.sleep(0.5)
    url_before = f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={race_no}&jcd={jcd}&hd={date_str}"
    res_before = session.get(url_before, timeout=10)
    res_before.encoding = res_before.apparent_encoding
    soup_before = BeautifulSoup(res_before.text, "html.parser")

    before_tbodies = soup_before.select("div.grid_unit table tbody.is-fs12")
    has_tenji = False
    for i in range(min(6, len(before_tbodies))):
        tds = before_tbodies[i].select("td")
        if len(tds) >= 5:
            tenji_txt = tds[4].text.strip()
            if re.match(r"^\d\.\d+$", tenji_txt):
                racers[i]["tenji"] = float(tenji_txt)
                has_tenji = True

    for idx, row in enumerate(soup_before.select("div.table1 table tbody tr")[:6]):
        waku_el = row.select_one("span.table1_boatImage1Number")
        if waku_el and waku_el.text.strip().isdigit():
            racers[int(waku_el.text.strip()) - 1]["course"] = idx + 1

    wind, wave = 2, 2
    for item in soup_before.select("div.weather1_bodyUnit"):
        label = item.select_one("span.weather1_bodyUnitLabelTitle")
        data = item.select_one("span.weather1_bodyUnitLabelData")
        if label and data:
            if "風速" in label.text:
                m = re.search(r"(\d+)", data.text)
                if m: wind = int(m.group(1))
            elif "波高" in label.text:
                m = re.search(r"(\d+)", data.text)
                if m: wave = int(m.group(1))

    time.sleep(0.5)
    odds_map = fetch_3rentan_odds(session, jcd, race_no, date_str)

    valid_tenji = [r["tenji"] for r in racers if r["tenji"] is not None]
    avg_tenji = sum(valid_tenji) / len(valid_tenji) if valid_tenji else 6.80
    rank_map = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}

    csv_rows = []
    for r in racers:
        c = r["course"]
        in_factor = v["in1"] / 55.0
        base_pts = {1: 48 * in_factor, 2: 20, 3: 17, 4: 15, 5: 9, 6: 6}.get(c, 10)
        skill_pts = r["win_rate"] * 3.2
        motor_pts = (r["motor"] - 30.0) * 0.45
        st_pts = (0.17 - r["avg_st"]) * 60.0
        tenji_diff = (avg_tenji - r["tenji"]) if r["tenji"] is not None else 0.0
        tenji_pts = tenji_diff * 110.0 * v["tenji_w"]
        style_pts = 0
        if c == 2:
            style_pts += (v["sashi"] - 1.0) * 18.0
        elif c in [3, 4]:
            style_pts += (v["makuri"] - 1.0) * 20.0
            if wind >= 4: style_pts += 4.5
        if r["waku"] == 1 and c >= 2:
            base_pts -= 12.0

        r["base_score"] = round(base_pts + skill_pts + motor_pts + st_pts + tenji_pts + style_pts, 1)
        feat = {
            "date": date_str, "venue": venue_name, "jcd": jcd, "race_no": race_no,
            "waku": r["waku"], "course": c, "course_diff": r["waku"] - c,
            "racer_name": r["name"], "rank": r["rank"], "rank_num": rank_map.get(r["rank"], 2),
            "win_rate": r["win_rate"], "avg_st": r["avg_st"], "motor_2ren": r["motor"],
            "tenji_time": r["tenji"] if r["tenji"] is not None else np.nan,
            "tenji_diff_from_avg": round(tenji_diff, 3),
            "venue_in1_rate": v["in1"], "venue_sashi_idx": v["sashi"],
            "venue_makuri_idx": v["makuri"], "wind_speed": wind,
            "in_venue_interaction": (1 if c == 1 else 0) * v["in1"],
            "center_makuri_interaction": (1 if c in [3, 4] else 0) * v["makuri"],
            "ai_score": r["base_score"]
        }
        r["features"] = feat
        csv_rows.append(feat)

    probs = calc_probs(racers, model_bundle)
    ev_picks = []
    if odds_map:
        for combo, prob in probs.items():
            odds = odds_map.get(combo, 0.0)
            if odds > 0 and prob >= 0.015:
                ev = prob * odds
                if ev >= min_ev:
                    ev_picks.append({
                        "combo": combo, "prob": round(prob * 100, 1),
                        "odds": odds, "ev": round(ev, 2)
                    })
        ev_picks.sort(key=lambda x: x["ev"], reverse=True)

    ranked = sorted(racers, key=lambda x: x["win_prob"], reverse=True)
    return {
        "rno": race_no, "racers": racers, "ranked": ranked,
        "r1": racers[0], "rival": ranked[1] if ranked[0]["waku"] == 1 else ranked[0],
        "has_tenji": has_tenji, "has_odds": bool(odds_map),
        "wind": wind, "wave": wave, "ev_picks": ev_picks[:6]
    }, csv_rows

# ==========================================
# メインUI構築
# ==========================================
model_bundle = load_model()
st.title("🚤 BOAT AI PRO")
if model_bundle:
    st.caption(f"🧠 LightGBM学習済AI稼働中（{model_bundle.get('trained_races', 0)}R学習済）")
else:
    st.caption("⚡ 全24場特性 × 展示タイム期待値エンジン稼働中")

# 共通操作パネル（場名・日付）
col1, col2 = st.columns([1.2, 1])
with col1:
    selected_venue = st.selectbox("開催場を選択", list(VENUE_DATA.keys()), index=0)
with col2:
    target_date = st.text_input("日付 (YYYYMMDD)", value=get_jst_today())

v_info = VENUE_DATA[selected_venue]
st.info(f"**{selected_venue}**（{v_info['water']} / イン1着率 **{v_info['in1']}%**）: {v_info['note']}")

tab1, tab2, tab3 = st.tabs(["🎯 期待値スキャン", "🔍 1R詳細分析", "🏁 結果回収＆AI学習"])

# ------------------------------------------
# TAB 1: 全レース期待値スキャン
# ------------------------------------------
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        budget = st.number_input("1R予算 (円)", min_value=500, max_value=50000, value=2000, step=500)
    with c2:
        min_ev = st.slider("期待値フィルター", 1.00, 1.50, 1.05, 0.05)

    scan_mode = st.radio("スキャン範囲", ["全12レース", "後半7R〜12Rのみ（高速）"], horizontal=True)
    race_range = range(1, 13) if scan_mode == "全12レース" else range(7, 13)

    if st.button("🚀 期待値プラスの買い目を自動抽出", type="primary", use_container_width=True):
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0"})
        progress = st.progress(0)
        status_txt = st.empty()

        results, all_csv = [], []
        total_r = len(race_range)
        for idx, rno in enumerate(race_range):
            status_txt.text(f"📡 {selected_venue} {rno}R の出走表・展示・オッズを取得中...")
            try:
                res, csv_rows = fetch_and_analyze_race(session, selected_venue, rno, target_date, model_bundle, min_ev)
                if res:
                    results.append(res)
                    all_csv.extend(csv_rows)
            except Exception:
                pass
            progress.progress((idx + 1) / total_r)

        status_txt.empty()
        progress.empty()

        if not results:
            st.warning("本日の開催データが見つかりませんでした（非開催または発売前）。")
        else:
            # 特徴量CSV保存
            df_save = pd.DataFrame(all_csv)
            feat_path = os.path.join(DATA_DIR, f"features_{selected_venue}_{target_date}.csv")
            df_save.to_csv(feat_path, index=False, encoding="utf-8-sig")

            ev_races = [r for r in results if r["ev_picks"]]
            ev_races.sort(key=lambda x: x["ev_picks"][0]["ev"], reverse=True)

            if not ev_races:
                st.info("現在発売中のレースで期待値基準を超える買い目はありません。展示タイム発表後に再スキャンしてください。")
            else:
                st.success(f"期待値 {min_ev} 以上の狙い目レースが **{len(ev_races)}件** 見つかりました！")
                for r in ev_races:
                    t_badge = "展示反映済" if r["has_tenji"] else "展示前"
                    with st.container():
                        st.markdown(f"""
                        <div class="race-card">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <span style="font-size:1.15rem; font-weight:bold;">🎯 {selected_venue} {r['rno']}R</span>
                                <span class="badge-ev">{t_badge} / 1号艇勝率 {r['r1']['win_prob']}%</span>
                            </div>
                            <div style="font-size:0.85rem; color:#8b949e; margin:6px 0;">
                                ◎ 1号艇: {r['r1']['name']}({r['r1']['rank']}) ｜ 対抗: {r['rival']['waku']}号艇 {r['rival']['name']}({r['rival']['rank']})
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        picks = r["ev_picks"][:4]
                        total_w = sum(p["ev"] / p["odds"] for p in picks)
                        rows_disp = []
                        for p in picks:
                            alloc = max(100, int(round((budget * ((p["ev"] / p["odds"]) / total_w)) / 100.0)) * 100)
                            rows_disp.append({
                                "買い目": p["combo"],
                                "AI確率": f"{p['prob']}%",
                                "オッズ": f"{p['odds']}倍",
                                "期待値": f"{p['ev']}",
                                "配分": f"{alloc}円",
                                "払戻目安": f"{int(alloc * p['odds']):,}円"
                            })
                        st.dataframe(pd.DataFrame(rows_disp), hide_index=True, use_container_width=True)

# ------------------------------------------
# TAB 2: 1レース詳細分析（ピンポイント）
# ------------------------------------------
with tab2:
    target_rno = st.selectbox("レース番号を選択", list(range(1, 13)), index=11)
    if st.button("🔍 このレースの出走表・展示・展開を詳しく見る", use_container_width=True):
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0"})
        with st.spinner(f"{selected_venue} {target_rno}R を取得中..."):
            res, _ = fetch_and_analyze_race(session, selected_venue, target_rno, target_date, model_bundle, min_ev=1.0)
        if not res:
            st.warning("レースデータが見つかりませんでした。")
        else:
            st.write(f"**気象**: 風速 {res['wind']}m / 波高 {res['wave']}cm ｜ **展示**: {'発表済' if res['has_tenji'] else '未発表'}")
            table_data = []
            for r in res["racers"]:
                table_data.append({
                    "枠": r["waku"],
                    "選手名": f"{r['name']} ({r['rank']})",
                    "勝率": r["win_rate"],
                    "モータ": f"{r['motor']}%",
                    "展示": f"{r['tenji']:.2f}" if r["tenji"] else "-",
                    "進入": f"{r['course']}C",
                    "1着AI率": f"{r['win_prob']}%"
                })
            st.dataframe(pd.DataFrame(table_data), hide_index=True, use_container_width=True)

            if res["ev_picks"]:
                st.subheader("💰 期待値上位買い目")
                st.dataframe(pd.DataFrame(res["ev_picks"]), hide_index=True, use_container_width=True)

# ------------------------------------------
# TAB 3: 夜の結果回収＆AI再学習
# ------------------------------------------
with tab3:
    st.write("レース終了後に確定着順と払戻金を自動取得し、AIモデルの学習データを蓄積します。")
    if st.button("🏁 本日のレース結果を回収して正解データを作成", use_container_width=True):
        feat_path = os.path.join(DATA_DIR, f"features_{selected_venue}_{target_date}.csv")
        if not os.path.exists(feat_path):
            st.error("先に「期待値スキャン」を実行してレースデータを取得してください。")
        else:
            df = pd.read_csv(feat_path)
            jcd = VENUE_DATA[selected_venue]["code"]
            session = requests.Session()
            session.headers.update({"User-Agent": "Mozilla/5.0"})
            results_dict = {}

            with st.spinner("確定着順・払戻金を取得中..."):
                for rno in sorted(df["race_no"].unique()):
                    url = f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={rno}&jcd={jcd}&hd={target_date}"
                    resp = session.get(url, timeout=10)
                    resp.encoding = resp.apparent_encoding
                    soup = BeautifulSoup(resp.text, "html.parser")
                    rank_map = {}
                    for row in soup.select("div.table1 table tbody tr"):
                        tds = row.select("td")
                        if len(tds) >= 2:
                            rt = tds[0].text.strip()
                            we = tds[1].select_one("span.table1_boatImage1Number")
                            if rt.isdigit() and we and we.text.strip().isdigit():
                                rank_map[int(we.text.strip())] = int(rt)
                    if len(rank_map) >= 3:
                        results_dict[rno] = rank_map
                    time.sleep(0.5)

            if not results_dict:
                st.warning("まだ確定済みのレース結果がありません。")
            else:
                f_ranks, t_win, t_top3 = [], [], []
                for _, row in df.iterrows():
                    rm = results_dict.get(row["race_no"])
                    if rm:
                        rk = rm.get(row["waku"], 6)
                        f_ranks.append(rk)
                        t_win.append(1 if rk == 1 else 0)
                        t_top3.append(1 if rk <= 3 else 0)
                    else:
                        f_ranks.append(None); t_win.append(None); t_top3.append(None)

                df["finish_rank"] = f_ranks
                df["target_win"] = t_win
                df["target_top3"] = t_top3
                train_df = df.dropna(subset=["finish_rank"]).copy()
                train_path = os.path.join(DATA_DIR, f"train_{selected_venue}_{target_date}.csv")
                train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
                st.success(f"✅ {len(results_dict)}レース分の確定結果を保存しました！")

    st.divider()
    if st.button("🧠 蓄積データでAI（LightGBM）を再学習する", type="primary", use_container_width=True):
        files = sorted(glob.glob(os.path.join(DATA_DIR, "train_*.csv")))
        if not files:
            st.warning("学習用CSVがまだありません。")
        else:
            df_all = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            df_all = df_all.drop_duplicates(subset=["date", "jcd", "race_no", "waku"]).reset_index(drop=True)
            if len(df_all) < 30:
                st.warning(f"現在 {len(df_all)//6} レース分です。5レース分以上貯めてから学習してください。")
            else:
                FEATURE_COLS = [
                    "waku", "course", "course_diff", "rank_num", "win_rate", "avg_st",
                    "motor_2ren", "tenji_time", "tenji_diff_from_avg",
                    "venue_in1_rate", "venue_sashi_idx", "venue_makuri_idx",
                    "wind_speed", "in_venue_interaction", "center_makuri_interaction"
                ]
                X = df_all[FEATURE_COLS]
                y_win = df_all["target_win"].astype(int)
                y_top3 = df_all["target_top3"].astype(int)

                X_tr, X_va, yw_tr, yw_va, yt_tr, yt_va = train_test_split(
                    X, y_win, y_top3, test_size=0.2, random_state=42, stratify=y_win
                )
                params = {
                    "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03,
                    "num_leaves": 15, "min_child_samples": 10, "random_state": 42, "verbose": -1
                }
                m_win = lgb.LGBMClassifier(**params, n_estimators=300)
                m_win.fit(X_tr, yw_tr, eval_set=[(X_va, yw_va)], callbacks=[lgb.early_stopping(30, verbose=False)])
                m_top3 = lgb.LGBMClassifier(**params, n_estimators=300)
                m_top3.fit(X_tr, yt_tr, eval_set=[(X_va, yt_va)], callbacks=[lgb.early_stopping(30, verbose=False)])

                auc_w = roc_auc_score(yw_va, m_win.predict_proba(X_va)[:, 1])
                with open(MODEL_PATH, "wb") as f:
                    pickle.dump({
                        "model_win": m_win, "model_top3": m_top3,
                        "feature_cols": FEATURE_COLS, "trained_races": len(df_all) // 6
                    }, f)
                st.success(f"🎉 AIモデル更新完了！（学習レース数: {len(df_all)//6}R / 1着予測AUC: {auc_w:.3f}）")
