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
import gspread
from google.oauth2.service_account import Credentials

# ==========================================
# ページ設定（スマホ画面最適化）
# ==========================================
st.set_page_config(
    page_title="競艇AI予想ダッシュボード",
    page_icon="🚤",
    layout="wide",
    initial_sidebar_state="collapsed"
)

JST = timezone(timedelta(hours=9))
SPREADSHEET_NAME = "BOAT_AI_DB"

# ==========================================
# Google Sheets 接続・読み書き機能（エラー診断付）
# ==========================================
def connect_spreadsheet():
    try:
        if "gcp_service_account" in st.secrets:
            creds_dict = dict(st.secrets["gcp_service_account"])
        elif "private_key" in st.secrets:
            creds_dict = dict(st.secrets)
        else:
            return None, "Secretsに [gcp_service_account] が保存されていません（Save押し忘れ確認）"

        if "private_key" in creds_dict:
            creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")

        scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive"
        ]
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        client = gspread.authorize(creds)
        sh = client.open(SPREADSHEET_NAME)
        return sh, "OK"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

def load_sheet_df(tab_name):
    sh, _ = connect_spreadsheet()
    if sh is None:
        return pd.DataFrame()
    try:
        ws = sh.worksheet(tab_name)
        records = ws.get_all_records()
        return pd.DataFrame(records)
    except Exception:
        return pd.DataFrame()

def save_sheet_df(tab_name, new_df, key_cols=None):
    sh, msg = connect_spreadsheet()
    if sh is None or new_df.empty:
        if sh is None:
            st.error(f"DB未接続のため保存できません: {msg}")
        return False
    try:
        ws = sh.worksheet(tab_name)
        existing_records = ws.get_all_records()
        if existing_records:
            old_df = pd.DataFrame(existing_records)
            combined = pd.concat([old_df, new_df], ignore_index=True)
            if key_cols and all(c in combined.columns for c in key_cols):
                for c in key_cols:
                    combined[c] = combined[c].astype(str)
                combined = combined.drop_duplicates(subset=key_cols, keep="last")
        else:
            combined = new_df.copy()

        combined = combined.fillna("")
        ws.clear()
        ws.update([combined.columns.values.tolist()] + combined.values.tolist())
        return True
    except Exception as e:
        st.error(f"スプレッドシート保存エラー ({tab_name}): {e}")
        return False

# ==========================================
# 全24場 特徴量マスタ（ボーターズ流攻略データ）
# ==========================================
VENUE_CODES = {
    "01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島",
    "05": "多摩川", "06": "浜名湖", "07": "蒲郡", "08": "常滑",
    "09": "津", "10": "三国", "11": "びわこ", "12": "住之江",
    "13": "尼崎", "14": "鳴門", "15": "丸亀", "16": "児島",
    "17": "宮島", "18": "徳山", "19": "下関", "20": "若松",
    "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村"
}

VENUE_FEATURES = {
    "01": {"water": 0, "in1": 0.54, "sashi": 0.20, "makuri": 0.16, "out_ren": 0.14, "swing": 1, "straight": 1},
    "02": {"water": 0, "in1": 0.44, "sashi": 0.24, "makuri": 0.22, "out_ren": 0.20, "swing": 2, "straight": 0},
    "03": {"water": 2, "in1": 0.46, "sashi": 0.25, "makuri": 0.18, "out_ren": 0.19, "swing": 2, "straight": 0},
    "04": {"water": 1, "in1": 0.46, "sashi": 0.23, "makuri": 0.21, "out_ren": 0.20, "swing": 2, "straight": 0},
    "05": {"water": 0, "in1": 0.52, "sashi": 0.21, "makuri": 0.17, "out_ren": 0.16, "swing": 0, "straight": 1},
    "06": {"water": 2, "in1": 0.52, "sashi": 0.21, "makuri": 0.17, "out_ren": 0.16, "swing": 0, "straight": 1},
    "07": {"water": 2, "in1": 0.56, "sashi": 0.20, "makuri": 0.15, "out_ren": 0.14, "swing": 0, "straight": 1},
    "08": {"water": 1, "in1": 0.56, "sashi": 0.20, "makuri": 0.14, "out_ren": 0.14, "swing": 0, "straight": 1},
    "09": {"water": 2, "in1": 0.57, "sashi": 0.19, "makuri": 0.15, "out_ren": 0.13, "swing": 0, "straight": 1},
    "10": {"water": 0, "in1": 0.55, "sashi": 0.20, "makuri": 0.16, "out_ren": 0.14, "swing": 1, "straight": 1},
    "11": {"water": 0, "in1": 0.52, "sashi": 0.21, "makuri": 0.17, "out_ren": 0.16, "swing": 1, "straight": 0},
    "12": {"water": 0, "in1": 0.58, "sashi": 0.20, "makuri": 0.13, "out_ren": 0.13, "swing": 0, "straight": 1},
    "13": {"water": 0, "in1": 0.57, "sashi": 0.19, "makuri": 0.15, "out_ren": 0.14, "swing": 0, "straight": 1},
    "14": {"water": 1, "in1": 0.49, "sashi": 0.22, "makuri": 0.19, "out_ren": 0.18, "swing": 2, "straight": 0},
    "15": {"water": 1, "in1": 0.56, "sashi": 0.20, "makuri": 0.15, "out_ren": 0.14, "swing": 0, "straight": 1},
    "16": {"water": 1, "in1": 0.55, "sashi": 0.20, "makuri": 0.15, "out_ren": 0.14, "swing": 1, "straight": 1},
    "17": {"water": 1, "in1": 0.55, "sashi": 0.20, "makuri": 0.15, "out_ren": 0.14, "swing": 1, "straight": 1},
    "18": {"water": 1, "in1": 0.63, "sashi": 0.17, "makuri": 0.12, "out_ren": 0.11, "swing": 0, "straight": 1},
    "19": {"water": 1, "in1": 0.59, "sashi": 0.19, "makuri": 0.14, "out_ren": 0.13, "swing": 0, "straight": 1},
    "20": {"water": 1, "in1": 0.56, "sashi": 0.20, "makuri": 0.15, "out_ren": 0.14, "swing": 0, "straight": 1},
    "21": {"water": 0, "in1": 0.61, "sashi": 0.18, "makuri": 0.13, "out_ren": 0.12, "swing": 0, "straight": 1},
    "22": {"water": 2, "in1": 0.51, "sashi": 0.24, "makuri": 0.15, "out_ren": 0.16, "swing": 2, "straight": 0},
    "23": {"water": 0, "in1": 0.57, "sashi": 0.19, "makuri": 0.15, "out_ren": 0.13, "swing": 0, "straight": 1},
    "24": {"water": 1, "in1": 0.64, "sashi": 0.17, "makuri": 0.11, "out_ren": 0.10, "swing": 0, "straight": 1},
}

# ==========================================
# スクレイピング & 特徴量生成関数
# ==========================================
HEADERS = {"User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/120.0.0.0 Mobile Safari/537.36"}

def fetch_soup(url):
    try:
        res = requests.get(url, headers=HEADERS, timeout=12)
        if res.status_code == 200:
            res.encoding = res.apparent_encoding
            return BeautifulSoup(res.text, "html.parser")
    except Exception:
        pass
    return None

def parse_float(text, default=np.nan):
    if not text:
        return default
    m = re.search(r"-?\d+\.\d+|-?\d+", str(text).replace(",", ""))
    return float(m.group()) if m else default

def grade_to_num(g):
    return {"A1": 4, "A2": 3, "B1": 2, "B2": 1}.get(str(g).strip(), 2)

def get_race_data(jcd, rno, hd):
    url_list = f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={rno}&jcd={jcd}&hd={hd}"
    url_before = f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd}&hd={hd}"

    soup_list = fetch_soup(url_list)
    if not soup_list:
        return pd.DataFrame()

    rows = []
    tbodies = soup_list.select("div.table1 table tbody.is-fs12")
    for idx, tb in enumerate(tbodies[:6], start=1):
        tds = tb.find_all("td")
        if len(tds) < 8:
            continue
        racer_info = tds[2].get_text(" ", strip=True)
        m_id = re.search(r"(\d{4})", racer_info)
        racer_id = m_id.group(1) if m_id else f"000{idx}"
        m_grade = re.search(r"(A1|A2|B1|B2)", racer_info)
        grade = m_grade.group(1) if m_grade else "B1"

        lines = [l.strip() for l in tds[2].stripped_strings]
        name = lines[2] if len(lines) >= 3 else f"選手{idx}"

        nat_vals = [parse_float(x) for x in tds[4].stripped_strings]
        nat_win = nat_vals[0] if len(nat_vals) > 0 else 5.0
        nat_2ren = nat_vals[1] if len(nat_vals) > 1 else 30.0

        loc_vals = [parse_float(x) for x in tds[5].stripped_strings]
        loc_win = loc_vals[0] if len(loc_vals) > 0 else nat_win
        loc_2ren = loc_vals[1] if len(loc_vals) > 1 else nat_2ren

        mot_vals = [parse_float(x) for x in tds[6].stripped_strings]
        motor_no = int(mot_vals[0]) if len(mot_vals) > 0 and not np.isnan(mot_vals[0]) else 0
        motor_2ren = mot_vals[1] if len(mot_vals) > 1 else 30.0

        boat_vals = [parse_float(x) for x in tds[7].stripped_strings]
        boat_2ren = boat_vals[1] if len(boat_vals) > 1 else 30.0

        rows.append({
            "date": str(hd),
            "jcd": str(jcd).zfill(2),
            "venue": VENUE_CODES.get(str(jcd).zfill(2), ""),
            "rno": int(rno),
            "waku": idx,
            "racer_id": str(racer_id),
            "name": name,
            "grade": grade,
            "grade_num": grade_to_num(grade),
            "nat_win": nat_win,
            "nat_2ren": nat_2ren,
            "loc_win": loc_win,
            "loc_2ren": loc_2ren,
            "motor_no": motor_no,
            "motor_2ren": motor_2ren,
            "boat_2ren": boat_2ren,
            "ex_time": np.nan,
            "st_ex": np.nan,
            "course_ex": idx,
            "tilt": 0.0
        })

    if len(rows) < 6:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    soup_before = fetch_soup(url_before)
    if soup_before:
        ex_tables = soup_before.select("div.table1 table")
        if len(ex_tables) >= 2:
            ex_trs = ex_tables[1].select("tbody tr")
            for i, tr in enumerate(ex_trs[:6]):
                tds = tr.find_all("td")
                if len(tds) >= 6:
                    df.loc[i, "ex_time"] = parse_float(tds[4].get_text(strip=True))
                    df.loc[i, "tilt"] = parse_float(tds[5].get_text(strip=True), 0.0)

        st_rows = soup_before.select("table.is-w495 tbody tr")
        for course_i, tr in enumerate(st_rows[:6], start=1):
            txt = tr.get_text(" ", strip=True)
            m_waku = re.search(r"^([1-6])", txt)
            m_st = re.search(r"(F?\.\d{2})", txt)
            if m_waku:
                w = int(m_waku.group(1))
                df.loc[df["waku"] == w, "course_ex"] = course_i
                if m_st:
                    st_str = m_st.group(1)
                    st_val = -float(st_str[1:]) if st_str.startswith("F") else float(st_str)
                    df.loc[df["waku"] == w, "st_ex"] = st_val

    return add_interaction_features(df)

def add_interaction_features(df):
    df = df.copy()
    jcd = str(df["jcd"].iloc[0]).zfill(2)
    vf = VENUE_FEATURES.get(jcd, VENUE_FEATURES["01"])
    for k, v in vf.items():
        df[f"v_{k}"] = v

    ex_valid = df["ex_time"].dropna()
    best_ex = ex_valid.min() if not ex_valid.empty else 6.80
    mean_ex = ex_valid.mean() if not ex_valid.empty else 6.85
    df["ex_time"] = df["ex_time"].fillna(mean_ex)
    df["ex_diff_best"] = df["ex_time"] - best_ex
    df["ex_diff_mean"] = df["ex_time"] - mean_ex
    df["ex_rank"] = df["ex_time"].rank(method="min")

    df["win_diff_mean"] = df["nat_win"] - df["nat_win"].mean()
    df["motor_diff_mean"] = df["motor_2ren"] - df["motor_2ren"].mean()
    df["st_ex"] = df["st_ex"].fillna(0.15)
    df["st_diff_mean"] = df["st_ex"] - df["st_ex"].mean()

    df["is_in1"] = (df["course_ex"] == 1).astype(int)
    df["in1_trust_score"] = df["is_in1"] * df["v_in1"] * df["nat_win"]
    df["sashi_fit"] = ((df["course_ex"] == 2) | (df["course_ex"] == 4)).astype(int) * df["v_sashi"] * (1.0 / (df["ex_diff_best"] + 0.05))
    df["makuri_fit"] = ((df["course_ex"] == 3) | (df["course_ex"] == 4)).astype(int) * df["v_makuri"] * (0.20 - df["st_ex"])
    df["out_fit"] = (df["course_ex"] >= 5).astype(int) * df["v_out_ren"] * (1.0 / (df["ex_diff_best"] + 0.05))
    df["power_index"] = df["nat_win"] * 0.45 + df["motor_2ren"] * 0.12 - df["ex_diff_best"] * 18.0 - df["course_ex"] * 0.65

    return df

def get_race_result(jcd, rno, hd):
    url_res = f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={rno}&jcd={jcd}&hd={hd}"
    soup = fetch_soup(url_res)
    if not soup:
        return None
    tables = soup.select("div.table1 table")
    if not tables:
        return None
    trs = tables[0].select("tbody tr")
    ranks = {}
    for tr in trs[:6]:
        tds = tr.find_all("td")
        if len(tds) >= 2:
            rk_txt = tds[0].get_text(strip=True)
            wk_txt = tds[1].get_text(strip=True)
            if rk_txt.isdigit() and wk_txt.isdigit():
                ranks[int(wk_txt)] = int(rk_txt)
    return ranks if len(ranks) >= 3 else None

# ==========================================
# 予測・買い目生成ロジック
# ==========================================
FEATURE_COLS = [
    "waku", "course_ex", "grade_num", "nat_win", "nat_2ren",
    "loc_win", "loc_2ren", "motor_2ren", "boat_2ren",
    "ex_time", "ex_diff_best", "ex_diff_mean", "ex_rank",
    "win_diff_mean", "motor_diff_mean", "st_ex", "st_diff_mean",
    "v_water", "v_in1", "v_sashi", "v_makuri", "v_out_ren",
    "v_swing", "v_straight", "is_in1", "in1_trust_score",
    "sashi_fit", "makuri_fit", "out_fit", "power_index"
]

def predict_probabilities(df_race, train_df):
    df_race = df_race.copy()
    use_ml = False
    if not train_df.empty and "rank" in train_df.columns and len(train_df) >= 60:
        valid_train = train_df.dropna(subset=["rank"]).copy()
        valid_train["rank"] = pd.to_numeric(valid_train["rank"], errors="coerce")
        valid_train = valid_train.dropna(subset=["rank"])
        if len(valid_train) >= 60:
            for c in FEATURE_COLS:
                if c not in valid_train.columns:
                    valid_train[c] = 0.0
                valid_train[c] = pd.to_numeric(valid_train[c], errors="coerce").fillna(0.0)
                df_race[c] = pd.to_numeric(df_race[c], errors="coerce").fillna(0.0)

            X = valid_train[FEATURE_COLS]
            y1 = (valid_train["rank"] == 1).astype(int)
            y3 = (valid_train["rank"] <= 3).astype(int)

            m1 = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.05, max_depth=4, random_state=42, verbose=-1)
            m3 = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.05, max_depth=4, random_state=42, verbose=-1)
            m1.fit(X, y1)
            m3.fit(X, y3)

            p1 = m1.predict_proba(df_race[FEATURE_COLS])[:, 1]
            p3 = m3.predict_proba(df_race[FEATURE_COLS])[:, 1]
            df_race["p1"] = p1 / p1.sum()
            df_race["p3"] = p3 / p3.sum() * 3.0
            use_ml = True

    if not use_ml:
        base_course = {1: 2.3, 2: 1.1, 3: 1.0, 4: 0.9, 5: 0.55, 6: 0.45}
        raw_s = []
        for _, r in df_race.iterrows():
            c_w = base_course.get(int(r["course_ex"]), 0.5)
            if int(r["course_ex"]) == 1:
                c_w *= (r["v_in1"] / 0.55)
            score = c_w * np.exp(
                0.28 * r["win_diff_mean"]
                + 0.025 * r["motor_diff_mean"]
                - 12.0 * r["ex_diff_best"]
                - 3.5 * r["st_diff_mean"]
            )
            raw_s.append(max(score, 0.01))
        raw_s = np.array(raw_s)
        df_race["p1"] = raw_s / raw_s.sum()
        p3_raw = np.power(raw_s, 0.65)
        df_race["p3"] = p3_raw / p3_raw.sum() * 3.0

    return df_race, use_ml

def generate_trifecta_tickets(df_race, top_n=12):
    probs = dict(zip(df_race["waku"].astype(int), df_race["p1"]))
    p3s = dict(zip(df_race["waku"].astype(int), df_race["p3"]))
    tickets = []
    for a, b, c in itertools.permutations([1, 2, 3, 4, 5, 6], 3):
        pa = probs[a]
        rem_b = sum(p3s[x] for x in [1, 2, 3, 4, 5, 6] if x != a)
        pb = (p3s[b] / rem_b) if rem_b > 0 else 0.2
        rem_c = sum(p3s[x] for x in [1, 2, 3, 4, 5, 6] if x not in (a, b))
        pc = (p3s[c] / rem_c) if rem_c > 0 else 0.25
        p_combo = pa * pb * pc
        tickets.append({
            "買い目": f"{a}-{b}-{c}",
            "的中確率(%)": round(p_combo * 100, 2),
            "適正オッズ目安": round(1.0 / max(p_combo, 1e-4), 1),
            "_p": p_combo
        })
    res_df = pd.DataFrame(tickets).sort_values("_p", ascending=False).head(top_n).drop(columns=["_p"])
    return res_df.reset_index(drop=True)

# ==========================================
# メインUI
# ==========================================
sh_conn, conn_msg = connect_spreadsheet()
db_status = "☁️ SheetsDB接続済" if sh_conn is not None else f"⚠️ SheetsDB未接続（{conn_msg}）"

st.title("🚤 競艇AI予想ダッシュボード")
st.caption(f"ステータス: **{db_status}** ｜ 保存先: `{SPREADSHEET_NAME}`")

tabs = st.tabs(["🎯 レース予想＆自動保存", "🏁 結果回収＆学習更新", "📊 蓄積データ確認"])

# --- タブ1：レース予想＆自動保存 ---
with tabs[0]:
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        today_str = datetime.now(JST).strftime("%Y%m%d")
        hd_input = st.text_input("開催日 (YYYYMMDD)", value=today_str)
    with col2:
        venue_options = [f"{k}:{v}" for k, v in VENUE_CODES.items()]
        selected_venue = st.selectbox("競艇場", venue_options, index=3)
        jcd_input = selected_venue.split(":")[0]
    with col3:
        rno_input = st.number_input("R", min_value=1, max_value=12, value=1, step=1)

    if st.button("🔍 出走表・直前情報を取得してAI予想", type="primary", use_container_width=True):
        with st.spinner("データ取得＆スプレッドシートへ自動保存中..."):
            df_race = get_race_data(jcd_input, rno_input, hd_input)
            if df_race.empty:
                st.error("レースデータが取得できませんでした（開催日・場・Rを確認してください）。")
            else:
                saved_feat = save_sheet_df("features", df_race, key_cols=["date", "jcd", "rno", "waku"])
                train_df = load_sheet_df("train")
                df_pred, is_ml = predict_probabilities(df_race, train_df)

                st.session_state["last_pred"] = df_pred
                st.session_state["last_meta"] = f"{hd_input} {selected_venue} {rno_input}R"
                st.session_state["is_ml"] = is_ml
                st.session_state["saved_feat"] = saved_feat

    if "last_pred" in st.session_state:
        df_pred = st.session_state["last_pred"]
        st.subheader(f"📋 {st.session_state['last_meta']} 予想結果")
        mode_txt = "LightGBM学習モデル稼働中" if st.session_state.get("is_ml") else "統計ハイブリッドエンジン（学習データ60行以上でLightGBM自動切替）"
        save_txt = "✅ `features` シートへ自動保存完了" if st.session_state.get("saved_feat") else "⚠️ DB未接続のため画面表示のみ"
        st.info(f"**エンジン:** {mode_txt} ｜ **DB保存:** {save_txt}")

        disp_cols = ["waku", "course_ex", "name", "grade", "nat_win", "motor_2ren", "ex_time", "st_ex", "p1", "p3"]
        disp_df = df_pred[disp_cols].copy()
        disp_df["p1"] = (disp_df["p1"] * 100).round(1)
        disp_df["p3"] = (disp_df["p3"] * 100).round(1)
        disp_df.columns = ["枠", "展示進入", "選手名", "級", "勝率", "モーター2連", "展示T", "展示ST", "1着率(%)", "3着内率(%)"]
        st.dataframe(disp_df, use_container_width=True, hide_index=True)

        st.subheader("🎫 推奨3連単フォーメーション（期待値上位12点）")
        tickets_df = generate_trifecta_tickets(df_pred, top_n=12)
        st.dataframe(tickets_df, use_container_width=True, hide_index=True)

# --- タブ2：結果回収＆学習更新 ---
with tabs[1]:
    st.markdown("保存済みのレース特徴量に**実際の着順**を紐付けて、`train` シートへ自動蓄積します。")
    c1, c2 = st.columns(2)
    with c1:
        res_hd = st.text_input("結果回収する開催日", value=datetime.now(JST).strftime("%Y%m%d"), key="res_hd")
    with c2:
        res_venue = st.selectbox("競艇場", [f"{k}:{v}" for k, v in VENUE_CODES.items()], index=3, key="res_v")
        res_jcd = res_venue.split(":")[0]

    if st.button("📥 確定着順を一括取得して train シートに保存", type="primary", use_container_width=True):
        with st.spinner("保存済み特徴量と確定結果を照合中..."):
            feat_df = load_sheet_df("features")
            if feat_df.empty:
                st.warning("`features` シートにまだデータがありません。先にタブ1でレースを取得してください。")
            else:
                feat_df["date"] = feat_df["date"].astype(str)
                feat_df["jcd"] = feat_df["jcd"].astype(str).str.zfill(2)
                target = feat_df[(feat_df["date"] == str(res_hd)) & (feat_df["jcd"] == res_jcd)].copy()
                if target.empty:
                    st.warning(f"{res_hd} {res_venue} の特徴量データが見つかりません。")
                else:
                    merged_list = []
                    for rno_val, grp in target.groupby("rno"):
                        ranks = get_race_result(res_jcd, int(rno_val), res_hd)
                        if ranks:
                            grp = grp.copy()
                            grp["rank"] = grp["waku"].astype(int).map(ranks)
                            merged_list.append(grp.dropna(subset=["rank"]))
                        time.sleep(0.3)

                    if not merged_list:
                        st.error("確定したレース結果がまだ公開されていないか、取得できませんでした。")
                    else:
                        new_train = pd.concat(merged_list, ignore_index=True)
                        ok = save_sheet_df("train", new_train, key_cols=["date", "jcd", "rno", "waku"])
                        if ok:
                            st.success(f"🎉 {len(new_train)} 行（{len(merged_list)}レース分）の学習データを `train` シートに保存しました！")

# --- タブ3：蓄積データ確認 ---
with tabs[2]:
    if st.button("🔄 スプレッドシートの最新件数を再読込", use_container_width=True):
        st.rerun()

    df_f = load_sheet_df("features")
    df_t = load_sheet_df("train")

    m1, m2 = st.columns(2)
    m1.metric("features（取得済特徴量）", f"{len(df_f)} 行")
    m2.metric("train（着順付学習データ）", f"{len(df_t)} 行")

    if not df_t.empty:
        st.subheader("最新の学習データ（直近12行）")
        st.dataframe(df_t.tail(12), use_container_width=True, hide_index=True)
