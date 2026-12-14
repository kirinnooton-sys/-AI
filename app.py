import time, re, itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import lightgbm as lgb
import gspread
from google.oauth2.service_account import Credentials

try:
    from curl_cffi import requests as cffi_requests
    HAS_CFFI = True
except Exception:
    cffi_requests = None
    HAS_CFFI = False

st.set_page_config(page_title="競艇AI予想ダッシュボード", page_icon="🚤", layout="wide", initial_sidebar_state="collapsed")
JST = timezone(timedelta(hours=9))
SPREADSHEET_NAME = "BOAT_AI_DB"
MAX_BULK_DAYS = 31

def keep_screen_awake():
    components.html(
        """
        <script>
        async function requestWakeLock() {
            try { if ('wakeLock' in navigator) { await navigator.wakeLock.request('screen'); } } catch (err) {}
        }
        requestWakeLock();
        document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible') requestWakeLock(); });
        </script>
        """,
        height=0,
    )

def connect_spreadsheet():
    try:
        if "gcp_service_account" in st.secrets:
            creds_dict = dict(st.secrets["gcp_service_account"])
        elif "private_key" in st.secrets:
            creds_dict = dict(st.secrets)
        else:
            return None, "Secretsに [gcp_service_account] が保存されていません"
        if "private_key" in creds_dict:
            creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")
        scopes = ["https://www.googleapis.com/auth/spreadsheets", "https://www.googleapis.com/auth/drive"]
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        client = gspread.authorize(creds)
        return client.open(SPREADSHEET_NAME), "OK"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

def load_sheet_df(tab_name):
    sh, _ = connect_spreadsheet()
    if sh is None:
        return pd.DataFrame()
    try:
        return pd.DataFrame(sh.worksheet(tab_name).get_all_records())
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=300, show_spinner=False)
def load_cached_train_df(_cache_bust=0):
    return load_sheet_df("train")

def save_sheet_df(tab_name, new_df, key_cols=None):
    sh, msg = connect_spreadsheet()
    if sh is None or new_df.empty:
        if sh is None:
            st.error(f"DB未接続: {msg}")
        return False
    try:
        ws = sh.worksheet(tab_name)
        old = ws.get_all_records()
        if old:
            combined = pd.concat([pd.DataFrame(old), new_df], ignore_index=True)
            if key_cols and all(c in combined.columns for c in key_cols):
                for c in key_cols:
                    combined[c] = combined[c].astype(str)
                combined = combined.drop_duplicates(subset=key_cols, keep="last")
        else:
            combined = new_df.copy()
        combined = combined.fillna("")
        ws.clear()
        ws.update([combined.columns.values.tolist()] + combined.values.tolist())
        load_cached_train_df.clear()
        return True
    except Exception as e:
        st.error(f"保存エラー ({tab_name}): {e}")
        return False

VENUE_CODES = {
    "01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島", "05": "多摩川", "06": "浜名湖",
    "07": "蒲郡", "08": "常滑", "09": "津", "10": "三国", "11": "びわこ", "12": "住之江",
    "13": "尼崎", "14": "鳴門", "15": "丸亀", "16": "児島", "17": "宮島", "18": "徳山",
    "19": "下関", "20": "若松", "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村"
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

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ja-JP,ja;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://www.boatrace.jp/owpc/pc/race/",
}

def fetch_soup_diag(url):
    if HAS_CFFI and cffi_requests is not None:
        try:
            res = cffi_requests.get(url, impersonate="chrome120", headers=HEADERS, timeout=8)
            if res.status_code == 200 and len(res.text) > 500:
                return BeautifulSoup(res.text, "html.parser"), f"cffi 200 (len={len(res.text)})"
            last_err = f"cffi HTTP {res.status_code} (len={len(res.text)})"
        except Exception as e:
            last_err = f"cffi {type(e).__name__}: {e}"
    else:
        last_err = "cffi未導入"

    try:
        res = requests.get(url, headers=HEADERS, timeout=7)
        if res.status_code == 200 and len(res.text) > 500:
            res.encoding = res.apparent_encoding or "utf-8"
            return BeautifulSoup(res.text, "html.parser"), f"req 200 (len={len(res.text)})"
        return None, f"{last_err} / req HTTP {res.status_code}"
    except Exception as e:
        return None, f"{last_err} / req {type(e).__name__}: {e}"

def fetch_soup(url):
    soup, _ = fetch_soup_diag(url)
    return soup

def parse_float(text, default=np.nan):
    if not text:
        return default
    m = re.search(r"-?\d+\.\d+|-?\d+", str(text).replace(",", ""))
    return float(m.group()) if m else default

def grade_to_num(g):
    return {"A1": 4, "A2": 3, "B1": 2, "B2": 1}.get(str(g).strip(), 2)

def get_race_data_diag(jcd, rno, hd, fetch_before=True):
    jcd_str = str(jcd).zfill(2)
    soup_list, diag = fetch_soup_diag(f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={rno}&jcd={jcd_str}&hd={hd}")
    if not soup_list:
        return pd.DataFrame(), diag

    rows = []
    for tb in soup_list.select("div.table1 table tbody"):
        first_tr = tb.find("tr")
        if not first_tr:
            continue
        tds = first_tr.find_all("td")
        if len(tds) < 8:
            continue
        waku_txt = tds[0].get_text(strip=True).translate(str.maketrans("１２３４５６", "123456"))
        if waku_txt not in ["1", "2", "3", "4", "5", "6"]:
            continue
        waku_num = int(waku_txt)
        if any(r["waku"] == waku_num for r in rows):
            continue

        info = tds[2].get_text(" ", strip=True)
        m_id = re.search(r"(\d{4})", info)
        if not m_id:
            continue
        m_gr = re.search(r"(A1|A2|B1|B2)", info)
        lines = [l.strip() for l in tds[2].stripped_strings if l.strip()]
        name_candidates = [l for l in lines if not re.search(r"^\d{4}|A1|A2|B1|B2|/|歳|kg", l)]
        name = name_candidates[0] if name_candidates else (lines[2] if len(lines) >= 3 else f"選手{waku_num}")

        nat = [parse_float(x) for x in tds[4].stripped_strings if not np.isnan(parse_float(x))]
        loc = [parse_float(x) for x in tds[5].stripped_strings if not np.isnan(parse_float(x))]
        mot = [parse_float(x) for x in tds[6].stripped_strings if not np.isnan(parse_float(x))]
        bot = [parse_float(x) for x in tds[7].stripped_strings if not np.isnan(parse_float(x))]

        grade = m_gr.group(1) if m_gr else "B1"
        nat_win = nat[0] if len(nat) > 0 else 5.0
        nat_2ren = nat[1] if len(nat) > 1 else 30.0
        rows.append({
            "date": str(hd), "jcd": jcd_str, "venue": VENUE_CODES.get(jcd_str, ""),
            "rno": int(rno), "waku": waku_num, "racer_id": m_id.group(1),
            "name": name, "grade": grade, "grade_num": grade_to_num(grade),
            "nat_win": nat_win, "nat_2ren": nat_2ren,
            "loc_win": loc[0] if len(loc) > 0 else nat_win, "loc_2ren": loc[1] if len(loc) > 1 else nat_2ren,
            "motor_no": int(mot[0]) if len(mot) > 0 else 0,
            "motor_2ren": mot[1] if len(mot) > 1 else 30.0, "boat_2ren": bot[1] if len(bot) > 1 else 30.0,
            "ex_time": np.nan, "st_ex": np.nan, "course_ex": waku_num, "tilt": 0.0
        })
        if len(rows) == 6:
            break

    if len(rows) < 6:
        return pd.DataFrame(), f"{diag} / 枠抽出={len(rows)}艇"

    df = pd.DataFrame(rows).sort_values("waku").reset_index(drop=True)
    if fetch_before:
        soup_b = fetch_soup(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd_str}&hd={hd}")
        if soup_b:
            for tb in soup_b.select("div.table1 table tbody"):
                tr = tb.find("tr")
                if not tr:
                    continue
                tds = tr.find_all("td")
                if len(tds) >= 6:
                    wk_t = tds[0].get_text(strip=True).translate(str.maketrans("１２３４５６", "123456"))
                    if wk_t in ["1", "2", "3", "4", "5", "6"]:
                        w = int(wk_t)
                        ex_val = parse_float(tds[4].get_text(strip=True))
                        tl_val = parse_float(tds[5].get_text(strip=True), 0.0)
                        if not np.isnan(ex_val) and 6.0 <= ex_val <= 7.8:
                            df.loc[df["waku"] == w, "ex_time"] = ex_val
                            df.loc[df["waku"] == w, "tilt"] = tl_val

            st_trs = soup_b.select("table.is-w495 tbody tr")
            if not st_trs:
                for tbl in soup_b.select("div.table1 table"):
                    if "スタート展示" in tbl.get_text():
                        st_trs = tbl.select("tbody tr")
                        break
            for ci, tr in enumerate(st_trs[:6], start=1):
                txt = tr.get_text(" ", strip=True)
                mw = re.search(r"([1-6])", txt)
                ms = re.search(r"(F?\.\d{2})", txt)
                if mw:
                    w = int(mw.group(1))
                    df.loc[df["waku"] == w, "course_ex"] = ci
                    if ms:
                        s = ms.group(1)
                        df.loc[df["waku"] == w, "st_ex"] = -float(s[1:]) if s.startswith("F") else float(s)

    return add_interaction_features(df), f"{diag} / OK"

def get_race_data(jcd, rno, hd, fetch_before=True):
    df, _ = get_race_data_diag(jcd, rno, hd, fetch_before=fetch_before)
    return df

def add_interaction_features(df):
    df = df.copy()
    jcd = str(df["jcd"].iloc[0]).zfill(2)
    for k, v in VENUE_FEATURES.get(jcd, VENUE_FEATURES["01"]).items():
        df[f"v_{k}"] = v
    ex_v = df["ex_time"].dropna()
    best_ex = ex_v.min() if not ex_v.empty else 6.80
    mean_ex = ex_v.mean() if not ex_v.empty else 6.85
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
    jcd_str = str(jcd).zfill(2)
    soup = fetch_soup(f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={rno}&jcd={jcd_str}&hd={hd}")
    if not soup:
        return None
    for tbl in soup.select("div.table1 table"):
        if "着" in tbl.get_text() and "枠" in tbl.get_text():
            ranks = {}
            for tr in tbl.select("tbody tr")[:6]:
                tds = tr.find_all("td")
                if len(tds) >= 2:
                    rk_norm = tds[0].get_text(strip=True).translate(str.maketrans("１２３４５６", "123456"))
                    wk_norm = tds[1].get_text(strip=True).translate(str.maketrans("１２３４５６", "123456"))
                    if rk_norm.isdigit() and wk_norm.isdigit():
                        ranks[int(wk_norm)] = int(rk_norm)
            if len(ranks) >= 3:
                return ranks
    return None

def fetch_race_and_result(jcd, rno, hd, fetch_before=True):
    df_r = get_race_data(jcd, rno, hd, fetch_before=fetch_before)
    if df_r is None or df_r.empty:
        return None, None
    ranks = get_race_result(jcd, rno, hd)
    df_t = None
    if ranks:
        g = df_r.copy()
        g["rank"] = g["waku"].astype(int).map(ranks)
        g = g.dropna(subset=["rank"])
        if not g.empty:
            df_t = g
    return df_r, df_t

FEATURE_COLS = [
    "waku", "course_ex", "grade_num", "nat_win", "nat_2ren", "loc_win", "loc_2ren",
    "motor_2ren", "boat_2ren", "ex_time", "ex_diff_best", "ex_diff_mean", "ex_rank",
    "win_diff_mean", "motor_diff_mean", "st_ex", "st_diff_mean", "v_water", "v_in1",
    "v_sashi", "v_makuri", "v_out_ren", "v_swing", "v_straight", "is_in1",
    "in1_trust_score", "sashi_fit", "makuri_fit", "out_fit", "power_index"
]

@st.cache_resource(show_spinner=False)
def get_cached_lgbm_models(train_sig):
    df_t = load_cached_train_df(0)
    if df_t.empty or "rank" not in df_t.columns or len(df_t) < 60:
        return None, None
    vt = df_t.dropna(subset=["rank"]).copy()
    vt["rank"] = pd.to_numeric(vt["rank"], errors="coerce")
    vt = vt.dropna(subset=["rank"])
    if len(vt) < 60:
        return None, None
    for c in FEATURE_COLS:
        if c not in vt.columns:
            vt[c] = 0.0
        vt[c] = pd.to_numeric(vt[c], errors="coerce").fillna(0.0)
    m1 = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.05, max_depth=4, random_state=42, verbose=-1)
    m3 = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.05, max_depth=4, random_state=42, verbose=-1)
    m1.fit(vt[FEATURE_COLS], (vt["rank"] == 1).astype(int))
    m3.fit(vt[FEATURE_COLS], (vt["rank"] <= 3).astype(int))
    return m1, m3

def train_models(train_df):
    sig = f"{len(train_df)}_{hash(str(train_df.tail(5).values.tolist()))}" if not train_df.empty else "empty"
    return get_cached_lgbm_models(sig)

def predict_with_models(df_race, m1, m3):
    df_race = df_race.copy()
    if m1 is not None and m3 is not None:
        for c in FEATURE_COLS:
            if c not in df_race.columns:
                df_race[c] = 0.0
            df_race[c] = pd.to_numeric(df_race[c], errors="coerce").fillna(0.0)
        p1 = m1.predict_proba(df_race[FEATURE_COLS])[:, 1]
        p3 = m3.predict_proba(df_race[FEATURE_COLS])[:, 1]
        df_race["p1"] = p1 / p1.sum()
        df_race["p3"] = p3 / p3.sum() * 3.0
        return df_race, True
    base_c = {1: 2.3, 2: 1.1, 3: 1.0, 4: 0.9, 5: 0.55, 6: 0.45}
    raw_s = []
    for _, r in df_race.iterrows():
        cw = base_c.get(int(r["course_ex"]), 0.5) * ((r["v_in1"] / 0.55) if int(r["course_ex"]) == 1 else 1.0)
        sc = cw * np.exp(0.28 * r["win_diff_mean"] + 0.025 * r["motor_diff_mean"] - 12.0 * r["ex_diff_best"] - 3.5 * r["st_diff_mean"])
        raw_s.append(max(sc, 0.01))
    raw_s = np.array(raw_s)
    df_race["p1"] = raw_s / raw_s.sum()
    p3_r = np.power(raw_s, 0.65)
    df_race["p3"] = p3_r / p3_r.sum() * 3.0
    return df_race, False

def generate_trifecta_tickets(df_race, top_n=12):
    probs = dict(zip(df_race["waku"].astype(int), df_race["p1"]))
    p3s = dict(zip(df_race["waku"].astype(int), df_race["p3"]))
    tickets = []
    for a, b, c in itertools.permutations([1, 2, 3, 4, 5, 6], 3):
        rb = sum(p3s[x] for x in [1, 2, 3, 4, 5, 6] if x != a)
        rc = sum(p3s[x] for x in [1, 2, 3, 4, 5, 6] if x not in (a, b))
        pc = probs[a] * ((p3s[b] / rb) if rb > 0 else 0.2) * ((p3s[c] / rc) if rc > 0 else 0.25)
        tickets.append({"買い目": f"{a}-{b}-{c}", "的中確率(%)": round(pc * 100, 2), "適正オッズ目安": round(1.0 / max(pc, 1e-4), 1), "_p": pc})
    return pd.DataFrame(tickets).sort_values("_p", ascending=False).head(top_n).drop(columns=["_p"]).reset_index(drop=True)

def evaluate_pick_race(df_r, m1, m3):
    df_p, _ = predict_with_models(df_r, m1, m3)
    p1_in = float(df_p.loc[df_p["waku"] == 1, "p1"].values[0])
    top_row = df_p.sort_values("p1", ascending=False).iloc[0]
    tks_df = generate_trifecta_tickets(df_p, top_n=6)
    top_combos = " / ".join(tks_df["買い目"].tolist())
    tag, score = None, 0.0
    if p1_in >= 0.62 and int(top_row["waku"]) == 1:
        tag = "🛡️ 鉄板イン信頼◎"
        score = p1_in * 100
    elif p1_in <= 0.34 and float(top_row["p1"]) >= 0.24 and int(top_row["waku"]) != 1:
        tag = f"💣 穴狙い({int(top_row['waku'])}号艇軸)"
        score = (1.0 - p1_in) * 50 + float(top_row["p1"]) * 100
    if not tag:
        return None
    jcd_s = str(df_r["jcd"].iloc[0]).zfill(2)
    r_num = int(df_r["rno"].iloc[0])
    v_name = VENUE_CODES.get(jcd_s, "")
    return {
        "jcd": jcd_s,
        "venue": v_name,
        "rno": r_num,
        "タイプ": tag,
        "場・R": f"{jcd_s}:{v_name} {r_num}R",
        "本命軸": f"{int(top_row['waku'])}枠 {top_row['name']}",
        "1枠1着率": f"{round(p1_in*100, 1)}%",
        "軸1着率": f"{round(float(top_row['p1'])*100, 1)}%",
        "推奨3連単(上位6点)": top_combos,
        "tickets_df": tks_df,
        "_score": score
    }

def flush_buffers(f_buf, t_buf):
    saved_rows = 0
    if f_buf:
        save_sheet_df("features", pd.concat(f_buf, ignore_index=True), key_cols=["date", "jcd", "rno", "waku"])
    if t_buf:
        all_t = pd.concat(t_buf, ignore_index=True)
        if save_sheet_df("train", all_t, key_cols=["date", "jcd", "rno", "waku"]):
            saved_rows = len(all_t)
    return saved_rows

sh_conn, conn_msg = connect_spreadsheet()
db_status = "☁️ SheetsDB接続済" if sh_conn is not None else f"⚠️ SheetsDB未接続（{conn_msg}）"

st.title("🚤 競艇AI予想ダッシュボード")
st.caption(f"ステータス: **{db_status}** ｜ 保存先: `{SPREADSHEET_NAME}` ｜ 通信: `{'curl_cffi有効' if HAS_CFFI else 'requestsのみ'}`")

tabs = st.tabs(["🔥 狙い目抽出", "🎯 個別予想", "📚 過去一括学習", "🏁 結果回収", "📊 蓄積確認"])

with tabs[0]:
    st.markdown("並列スキャンで高速に開催場・レースを走査し、**「鉄板イン信頼レース」**と**「高配当・穴狙いレース」**を抽出します。")
    sc1, sc2, sc3 = st.columns([2, 2, 1])
    with sc1:
        scan_hd = st.text_input("スキャン開催日 (YYYYMMDD)", value=datetime.now(JST).strftime("%Y%m%d"), key="scan_hd")
    with sc2:
        scan_mode = st.selectbox("対象場範囲", ["勝負5場（戸田・江戸川・平和島・住之江・大村）", "全24場スキャン"])
    with sc3:
        fast_mode = st.checkbox("超高速(直前省略)", value=False, help="直前展示の取得を省いてさらに高速化します")

    if st.button("🔥 狙い目レースを高速スキャンして抽出", type="primary", use_container_width=True):
        t0 = time.time()
        keep_screen_awake()
        target_jcds = ["02", "03", "04", "12", "24"] if scan_mode.startswith("勝負5場") else list(VENUE_CODES.keys())
        m1, m3 = train_models(load_cached_train_df(0))

        with st.spinner("開催場を確認中..."):
            active_1r = {}
            sample_diag = ""
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = {ex.submit(get_race_data_diag, jcd, 1, scan_hd, not fast_mode): jcd for jcd in target_jcds}
                for fut in as_completed(futs):
                    jcd = futs[fut]
                    df1, d_msg = fut.result()
                    if not sample_diag:
                        sample_diag = f"{jcd}:{d_msg}"
                    if df1 is not None and not df1.empty:
                        active_1r[jcd] = df1

        if not active_1r:
            st.warning(f"指定日に開催中のレースデータが見つかりませんでした。（通信ログ例: {sample_diag}）")
        else:
            picks = []
            for jcd, df1 in active_1r.items():
                p1_res = evaluate_pick_race(df1, m1, m3)
                if p1_res:
                    picks.append(p1_res)

            race_tasks = [(jcd, r) for jcd in active_1r for r in range(2, 13)]
            prog = st.progress(0, text=f"開催 {len(active_1r)} 場の2R〜12Rを並列スキャン中...")
            done_cnt = 0
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = {ex.submit(get_race_data, jcd, r, scan_hd, not fast_mode): (jcd, r) for jcd, r in race_tasks}
                for fut in as_completed(futs):
                    done_cnt += 1
                    if done_cnt % 6 == 0 or done_cnt == len(race_tasks):
                        prog.progress(int(done_cnt / len(race_tasks) * 100), text=f"並列解析中... ({done_cnt}/{len(race_tasks)}R)")
                    df_r = fut.result()
                    if df_r is not None and not df_r.empty:
                        res_item = evaluate_pick_race(df_r, m1, m3)
                        if res_item:
                            picks.append(res_item)
            prog.empty()
            elapsed = round(time.time() - t0, 1)

            if not picks:
                st.warning(f"スキャン完了（{elapsed}秒）しましたが、条件に合致する狙い目レースはありませんでした。")
            else:
                picks_sorted = sorted(picks, key=lambda x: x["_score"], reverse=True)
                st.session_state["scan_picks_raw"] = picks_sorted
                st.session_state["scan_is_ml"] = (m1 is not None)
                st.session_state["scan_elapsed"] = elapsed

    if "scan_picks_raw" in st.session_state:
        picks_raw = st.session_state["scan_picks_raw"]
        el = st.session_state.get("scan_elapsed", "")
        st.success(f"🎯 {len(picks_raw)} レース抽出（{el}秒 / {'LightGBM稼働中' if st.session_state.get('scan_is_ml') else '統計ハイブリッド'}）")

        table_rows = [
            {k: v for k, v in item.items() if k not in ("jcd", "venue", "rno", "tickets_df", "_score")}
            for item in picks_raw
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("🏟️ 競艇場ごとの厳選買い目")
        venue_map = {}
        for item in picks_raw:
            v_key = f"{item['jcd']}:{item['venue']}"
            if v_key not in venue_map:
                venue_map[v_key] = item

        sel_venue_key = st.selectbox("確認したい競艇場を選択", list(venue_map.keys()), key="pick_venue_sel")
        best_pick = venue_map[sel_venue_key]
        st.info(
            f"**{best_pick['場・R']}** ｜ {best_pick['タイプ']} ｜ 本命軸: **{best_pick['本命軸']}** "
            f"（1枠1着率: {best_pick['1枠1着率']} / 軸1着率: {best_pick['軸1着率']}）"
        )
        st.dataframe(best_pick["tickets_df"], use_container_width=True, hide_index=True)

with tabs[1]:
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        hd_in = st.text_input("開催日 (YYYYMMDD)", value=datetime.now(JST).strftime("%Y%m%d"))
    with c2:
        sel_v = st.selectbox("競艇場", [f"{k}:{v}" for k, v in VENUE_CODES.items()], index=3)
        jcd_in = sel_v.split(":")[0]
    with c3:
        rno_in = st.number_input("R", min_value=1, max_value=12, value=1, step=1)
    if st.button("🔍 出走表・直前情報を取得してAI予想", type="primary", use_container_width=True):
        with st.spinner("データ取得＆自動保存中..."):
            df_race, diag_info = get_race_data_diag(jcd_in, rno_in, hd_in, fetch_before=True)
            if df_race.empty:
                st.error(f"レースデータが取得できませんでした。（通信状態: {diag_info}）")
            else:
                saved = save_sheet_df("features", df_race, key_cols=["date", "jcd", "rno", "waku"])
                m1, m3 = train_models(load_cached_train_df(0))
                df_pred, is_ml = predict_with_models(df_race, m1, m3)
                st.session_state["last_pred"] = df_pred
                st.session_state["last_meta"] = f"{hd_in} {sel_v} {rno_in}R"
                st.session_state["is_ml"] = is_ml
                st.session_state["saved_feat"] = saved
    if "last_pred" in st.session_state:
        df_p = st.session_state["last_pred"]
        st.subheader(f"📋 {st.session_state['last_meta']} 予想結果")
        m_txt = "LightGBM学習モデル稼働中" if st.session_state.get("is_ml") else "統計ハイブリッド（学習60行以上でLightGBM自動切替）"
        s_txt = "✅ `features` 保存完了" if st.session_state.get("saved_feat") else "⚠️ DB未接続"
        st.info(f"**エンジン:** {m_txt} ｜ **DB:** {s_txt}")
        disp = df_p[["waku", "course_ex", "name", "grade", "nat_win", "motor_2ren", "ex_time", "st_ex", "p1", "p3"]].copy()
        disp["p1"] = (disp["p1"] * 100).round(1)
        disp["p3"] = (disp["p3"] * 100).round(1)
        disp.columns = ["枠", "展示進入", "選手名", "級", "勝率", "モーター2連", "展示T", "展示ST", "1着率(%)", "3着内率(%)"]
        st.dataframe(disp, use_container_width=True, hide_index=True)
        st.subheader("🎫 推奨3連単フォーメーション（上位12点）")
        st.dataframe(generate_trifecta_tickets(df_p, top_n=12), use_container_width=True, hide_index=True)

with tabs[2]:
    st.markdown(f"**最大{MAX_BULK_DAYS}日（約1か月）**まで一括学習できます。10日ごとに途中保存するため、長期間でも安全に蓄積できます。")
    now_jst = datetime.now(JST).date()
    d1, d2 = st.columns(2)
    with d1:
        start_dt = st.date_input("開始日", value=now_jst - timedelta(days=29), max_value=now_jst - timedelta(days=1), key="bulk_s")
    with d2:
        end_dt = st.date_input("終了日", value=now_jst - timedelta(days=1), max_value=now_jst - timedelta(days=1), key="bulk_e")
    bulk_options = ["00:全開催場（自動検出）"] + [f"{k}:{v}" for k, v in VENUE_CODES.items()]
    bulk_v = st.selectbox("対象競艇場", bulk_options, index=0, key="bulk_v")
    bulk_jcd = bulk_v.split(":")[0]

    if st.button("🚀 指定期間の過去レースを一括取得してAIに学習させる", type="primary", use_container_width=True):
        span_days = (end_dt - start_dt).days + 1
        if start_dt > end_dt:
            st.error("開始日は終了日以前の日付を指定してください。")
        elif span_days > MAX_BULK_DAYS:
            st.error(f"1回あたりの指定は最大{MAX_BULK_DAYS}日間（1か月分）までにしてください。")
        else:
            t0 = time.time()
            keep_screen_awake()
            existing_t = load_cached_train_df(0)
            done_keys = set()
            if not existing_t.empty and all(c in existing_t.columns for c in ["date", "jcd", "rno"]):
                for _, er in existing_t[["date", "jcd", "rno"]].drop_duplicates().iterrows():
                    done_keys.add((str(er["date"]), str(er["jcd"]).zfill(2), int(er["rno"])))

            target_jcds = list(VENUE_CODES.keys()) if bulk_jcd == "00" else [bulk_jcd]
            date_list = [(start_dt + timedelta(days=i)).strftime("%Y%m%d") for i in range(span_days)]

            f_buf, t_buf = [], []
            total_skip = 0
            total_saved_rows = 0
            last_diag = ""
            prog = st.progress(0, text="開催場とレースを並列取得中...")

            for d_idx, hd_str in enumerate(date_list, start=1):
                prog.progress(int((d_idx - 1) / len(date_list) * 100), text=f"{hd_str} の開催場を確認中... ({d_idx}/{len(date_list)}日目)")

                active_venues = {}
                check_jcds = [j for j in target_jcds if (hd_str, j, 1) not in done_keys]
                already_1r_jcds = [j for j in target_jcds if (hd_str, j, 1) in done_keys]

                if check_jcds:
                    with ThreadPoolExecutor(max_workers=6) as ex:
                        futs = {ex.submit(get_race_data_diag, j, 1, hd_str, True): j for j in check_jcds}
                        for fut in as_completed(futs):
                            j = futs[fut]
                            df1, d_msg = fut.result()
                            if not last_diag:
                                last_diag = f"{j}:{d_msg}"
                            if df1 is not None and not df1.empty:
                                active_venues[j] = df1

                candidate_jcds = list(active_venues.keys()) + already_1r_jcds
                tasks = []
                for j in candidate_jcds:
                    if j in active_venues:
                        df1 = active_venues[j]
                        f_buf.append(df1)
                        ranks1 = get_race_result(j, 1, hd_str)
                        if ranks1:
                            g1 = df1.copy()
                            g1["rank"] = g1["waku"].astype(int).map(ranks1)
                            g1 = g1.dropna(subset=["rank"])
                            if not g1.empty:
                                t_buf.append(g1)
                    for r in range(2, 13):
                        if (hd_str, j, r) in done_keys:
                            total_skip += 1
                        else:
                            tasks.append((j, r))

                if tasks:
                    done_t = 0
                    with ThreadPoolExecutor(max_workers=5) as ex:
                        futs = {ex.submit(fetch_race_and_result, j, r, hd_str, True): (j, r) for j, r in tasks}
                        for fut in as_completed(futs):
                            done_t += 1
                            sub_pct = ((d_idx - 1) + done_t / len(tasks)) / len(date_list)
                            if done_t % 6 == 0 or done_t == len(tasks):
                                prog.progress(min(99, int(sub_pct * 100)), text=f"{hd_str} 並列取得中... ({done_t}/{len(tasks)}R)")
                            df_r, df_t = fut.result()
                            if df_r is not None and not df_r.empty:
                                f_buf.append(df_r)
                            if df_t is not None and not df_t.empty:
                                t_buf.append(df_t)

                if d_idx % 10 == 0 or d_idx == len(date_list):
                    prog.progress(min(99, int(d_idx / len(date_list) * 100)), text=f"{hd_str} までのデータをシートへ保存中...")
                    total_saved_rows += flush_buffers(f_buf, t_buf)
                    f_buf, t_buf = [], []

            prog.empty()
            elapsed = round(time.time() - t0, 1)
            if total_saved_rows == 0 and total_skip == 0:
                st.warning(f"指定期間に開催データが見つかりませんでした。（{elapsed}秒 / 最終通信ログ: {last_diag}）")
            else:
                st.success(f"🎉 {elapsed}秒で完了！学習データ {total_saved_rows} 行（{total_saved_rows // 6}レース分）を反映しました（保存済スキップ: {total_skip}R）")

with tabs[3]:
    c1, c2 = st.columns(2)
    with c1:
        res_hd = st.text_input("結果回収する開催日", value=datetime.now(JST).strftime("%Y%m%d"), key="res_hd")
    with c2:
        res_v = st.selectbox("競艇場", [f"{k}:{v}" for k, v in VENUE_CODES.items()], index=3, key="res_v")
        res_jcd = res_v.split(":")[0]
    if st.button("📥 確定着順を一括取得して train シートに保存", type="primary", use_container_width=True):
        with st.spinner("照合・保存中..."):
            feat_df = load_sheet_df("features")
            if feat_df.empty:
                st.warning("`features` シートにデータがありません。")
            else:
                feat_df["date"] = feat_df["date"].astype(str)
                feat_df["jcd"] = feat_df["jcd"].astype(str).str.zfill(2)
                tgt = feat_df[(feat_df["date"] == str(res_hd)) & (feat_df["jcd"] == res_jcd)].copy()
                if tgt.empty:
                    st.warning("対象レースの特徴量が見つかりません。")
                else:
                    mlist = []
                    for rno_v, grp in tgt.groupby("rno"):
                        ranks = get_race_result(res_jcd, int(rno_v), res_hd)
                        if ranks:
                            g = grp.copy()
                            g["rank"] = g["waku"].astype(int).map(ranks)
                            mlist.append(g.dropna(subset=["rank"]))
                        time.sleep(0.2)
                    if not mlist:
                        st.error("確定結果が取得できませんでした。")
                    else:
                        nt = pd.concat(mlist, ignore_index=True)
                        if save_sheet_df("train", nt, key_cols=["date", "jcd", "rno", "waku"]):
                            st.success(f"🎉 {len(nt)} 行を `train` シートに保存しました！")

with tabs[4]:
    if st.button("🔄 最新件数を再読込", use_container_width=True):
        load_cached_train_df.clear()
        st.rerun()
    df_f, df_t = load_sheet_df("features"), load_cached_train_df(0)
    m1, m2 = st.columns(2)
    m1.metric("features（取得済特徴量）", f"{len(df_f)} 行")
    m2.metric("train（着順付学習データ）", f"{len(df_t)} 行")
    if not df_t.empty:
        st.dataframe(df_t.tail(12), use_container_width=True, hide_index=True)
