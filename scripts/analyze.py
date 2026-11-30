#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
코스피 모멘텀 분석 (Jegadeesh & Titman 1993 방식) -> docs/data.json

- 대상: 유가증권시장 보통주 (우선주·스팩·리츠 제외)
- 수익률: KRX 일별 등락률을 복리 누적 (권리락·분할 반영, 배당 제외)
- 전략: 과거 J개월 수익률로 10분위 -> 상위10%(승자) 매수, 하위10%(패자) 매도, K개월 보유 (겹치는 포트폴리오, 동일가중)
- '1주 건너뛰기': 보유 첫 달 수익에서 월초 5거래일을 제외
- 최적 전략 선택: 앞 기간(학습)에서 평균수익 1위 조합을 고르고, 뒤 기간(검증)에서 성과를 따로 표시
"""
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "data" / "daily"
OUT = ROOT / "data" / "out" / "data.json"     # 평문 결과 (저장소에 올라가지 않음)
JS = [1, 3, 6, 9, 12]
KS = [1, 3, 6, 9, 12]
SPLIT_YEAR_END = 2019          # 학습: ~2019년, 검증: 2020년~
EVENT_H = 36
TOP_N = 10

# 직접 구성 테마 (코스피 상장 종목명. 이름이 바뀐 종목은 예전 이름도 함께 적음)
# 종목을 더하거나 빼려면 이 목록만 고치면 됩니다.
THEMES = {
    "화장품": ["아모레퍼시픽", "아모레퍼시픽홀딩스", "아모레G", "아모레퍼시픽그룹", "LG생활건강", "에이피알",
             "한국콜마", "콜마홀딩스", "한국콜마홀딩스", "코스맥스", "코스맥스비티아이", "에이블씨엔씨",
             "토니모리", "잇츠한불", "한국화장품", "한국화장품제조", "애경산업", "달바글로벌"],
}

NON_SECTOR = ["코스피", "KOSPI", "대형주", "중형주", "소형주", "200", "100", "50", "배당", "커버드",
              "레버리지", "인버스", "선물", "변동성", "TR", "리더스", "밸류업", "지배구조", "동일가중",
              "섹터", "ESG", "우선주"]


def load_sector_map():
    """저장소 맨 위나 config 폴더에 올린 KRX '업종분류 현황' CSV(종목코드·업종명 열)를 찾아 읽음"""
    cands = sorted(ROOT.glob("*.csv")) + sorted((ROOT / "config").glob("*.csv"))
    for p in cands:
        for enc in ("utf-8-sig", "cp949", "euc-kr"):
            try:
                df = pd.read_csv(p, dtype=str, encoding=enc)
            except Exception:
                continue
            df.columns = [str(c).strip() for c in df.columns]
            if "업종명" in df.columns and "종목코드" in df.columns:
                df["종목코드"] = df["종목코드"].str.strip().str.replace("A", "", regex=False).str.zfill(6)
                return df, p.name
    return None, None


def norm_name(x):
    import re
    return re.sub(r"[\s·‧ㆍ.\-/]", "", str(x))


def load(kind):
    frames = []
    for p in sorted((DAILY / kind).glob("*/*.csv.gz")):
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        df["date"] = p.name[:8]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    for c in ("fluc", "close", "mktcap", "trdval"):
        if c in df:
            df[c] = pd.to_numeric(df[c].replace({"": None, "-": None}), errors="coerce")
    return df


def universe(stk):
    code = stk["code"].str.strip()
    name = stk["name"].fillna("")
    keep = (code.str.len() == 6) & code.str[-1].eq("0") \
        & ~name.str.contains("스팩|리츠|SPAC", regex=True)
    return stk[keep].copy()


def stats(r):
    r = pd.Series(r).dropna()
    n = len(r)
    if n < 2:
        return None
    m, sd = r.mean(), r.std(ddof=1)
    cum = (1 + r).cumprod()
    mdd = float((cum / cum.cummax() - 1).min())
    ann = float(cum.iloc[-1] ** (12 / n) - 1) if cum.iloc[-1] > 0 else -1.0
    return {"mean": float(m), "t": float(m / (sd / math.sqrt(n))) if sd > 0 else None,
            "ann": ann, "sharpe": float(m / sd * math.sqrt(12)) if sd > 0 else None,
            "mdd": mdd, "hit": float((r > 0).mean()), "n": n}


def r6(x):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), 6)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return r6(float(o))
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    stk = load("stk")
    if stk.empty:
        print("데이터 없음 -> 분석 건너뜀")
        return
    idx = load("idx")
    dates = sorted(stk["date"].unique())
    latest = dates[-1]
    print(f"거래일 {len(dates)}일 ({dates[0]} ~ {latest})")

    stk = universe(stk)
    stk = stk.dropna(subset=["fluc"])
    # 상한가(2015.6.15 이전 +15%, 이후 +30%)를 넘는 상승은 정상 거래로 생길 수 없음
    # -> 신규상장·재상장 첫날, 기준가 재설정, 정리매매 급등, 데이터 오류. 수익률 계산에서 제외(0%로 처리)
    # (하한 초과 하락은 대부분 상장폐지 정리매매의 실제 손실이라 그대로 둠)
    limit = np.where(stk["date"] < "20150615", 15.5, 30.5)
    bad = stk["fluc"] > limit
    first_day = stk.groupby("code")["date"].transform("min")
    bad |= (first_day == stk["date"]) & (stk["date"] > dates[0])     # 상장 첫날
    if bad.any():
        ex = stk[bad].reindex(stk[bad]["fluc"].abs().sort_values(ascending=False).index).head(15)
        print(f"상한가 초과·상장 첫날 {int(bad.sum())}건 제외. 큰 순:")
        for _, r in ex.iterrows():
            print(f"   {r['date']} {r['code']} {r['name']} {r['fluc']:+.2f}%")
    stk.loc[bad, "fluc"] = 0.0
    n_excluded = int(bad.sum())
    stk["ym"] = stk["date"].str[:6]
    stk["g"] = 1 + stk["fluc"] / 100

    # 월 내 거래일 순번 -> 월초 5거래일
    dser = pd.Series(dates)
    day_no = dser.groupby(dser.str[:6]).cumcount() + 1
    day_no = dict(zip(dates, day_no))
    stk["dno"] = stk["date"].map(day_no)

    # 완결된 월만 백테스트에 사용 (최신 월은 진행 중일 수 있어 제외)
    months_all = sorted(stk["ym"].unique())
    cur_month = latest[:6]
    months = [m for m in months_all if m < cur_month]

    grp = stk[stk["ym"].isin(months)].groupby(["ym", "code"])
    ret = (grp["g"].prod() - 1).unstack()
    wk1 = (stk[stk["ym"].isin(months) & (stk["dno"] <= 5)]
           .groupby(["ym", "code"])["g"].prod() - 1).unstack()
    ret = ret.reindex(months)
    wk1 = wk1.reindex(index=months, columns=ret.columns)
    R = ret.values                                         # T x N
    Rskip1 = (1 + R) / (1 + np.nan_to_num(wk1.values, nan=0.0)) - 1
    T, N = R.shape
    print(f"완결 월 {T}개, 종목 {N}개")

    # 코스피 지수 월수익률
    kospi_m = pd.Series(dtype=float)
    if not idx.empty:
        k = idx[idx["name"].str.strip() == "코스피"].dropna(subset=["fluc"]).copy()
        k["ym"] = k["date"].str[:6]
        kospi_m = k.groupby("ym")["fluc"].apply(lambda s: (1 + s / 100).prod() - 1)

    logR = np.log1p(R)

    def deciles_for(J):
        """formation month t 의 10분위 (0~9), 유효하지 않으면 -1"""
        csum = np.full((T, N), np.nan)
        for t in range(J - 1, T):
            win = logR[t - J + 1:t + 1]
            ok = ~np.isnan(win).any(axis=0)
            v = win.sum(axis=0)
            v[~ok] = np.nan
            csum[t] = v
        dec = np.full((T, N), -1, dtype=int)
        for t in range(T):
            v = csum[t]
            ok = ~np.isnan(v)
            if ok.sum() < 50:
                continue
            rk = pd.Series(v[ok]).rank(pct=True, method="first").values
            dec[t, ok] = np.clip(np.ceil(rk * 10).astype(int) - 1, 0, 9)
        return dec

    def cohort(dec, skip, H):
        """D[t, h-1, d] = formation t 코호트의 t+h 월 d분위 평균수익"""
        D = np.full((T, H, 10), np.nan)
        for t in range(T):
            if (dec[t] >= 0).sum() == 0:
                continue
            for h in range(1, H + 1):
                m = t + h
                if m >= T:
                    break
                row = Rskip1[m] if (skip and h == 1) else R[m]
                for d in range(10):
                    sel = (dec[t] == d)
                    vals = row[sel]
                    vals = vals[~np.isnan(vals)]
                    if len(vals):
                        D[t, h - 1, d] = vals.mean()
        return D

    def strategy(D, K):
        """월 m 수익 = 최근 K개 코호트 평균 (분위별)"""
        S = np.full((T, 10), np.nan)
        for m in range(T):
            parts = []
            for h in range(1, K + 1):
                t = m - h
                if t < 0:
                    parts = None
                    break
                parts.append(D[t, h - 1])
            if parts is None:
                continue
            P = np.array(parts)
            if np.isnan(P).all(axis=1).any():
                continue
            S[m] = np.nanmean(P, axis=0)
        return S

    split_idx = next((i for i, m in enumerate(months) if int(m[:4]) > SPLIT_YEAR_END), None)
    if split_idx is None or split_idx < 48 or T - split_idx < 24:
        split_idx = int(T * 0.6)
    split_label = months[split_idx] if T else None

    km_early = kospi_m.reindex(months).values if len(kospi_m) else np.full(T, np.nan)
    grid, cache = [], {}
    for J in JS:
        dec = deciles_for(J)
        for skip in (0, 1):
            D = cohort(dec, skip, max(KS) if J != 0 else 12)
            for K in KS:
                S = strategy(D, K)
                spread = S[:, 9] - S[:, 0]
                s_all, s_tr, s_te = stats(spread), stats(spread[:split_idx]), stats(spread[split_idx:])
                vrows = [i for i in range(T) if not np.isnan(S[i]).any()]
                dm, dst = [], []
                if vrows:
                    f0 = vrows[0]
                    for d in range(10):
                        dm.append(float(np.nanmean(S[f0:, d])))
                        st_ = stats(S[f0:, d] - km_early[f0:])
                        dst.append({"mean": st_["mean"], "t": st_["t"]} if st_ else None)
                f0 = vrows[0] if vrows else T
                grid.append({"J": J, "K": K, "skip": skip, "all": s_all, "train": s_tr, "test": s_te,
                             "deciles": dm, "dec_vs_kospi": dst, "start": f0,
                             "w": [None if np.isnan(x) else round(float(x), 5) for x in S[f0:, 9]],
                             "l": [None if np.isnan(x) else round(float(x), 5) for x in S[f0:, 0]]})
                cache[(J, K, skip)] = S
        cache[("dec", J)] = dec
        print(f"  J={J} 완료")

    # 형성 후 36개월 지속 기간: 모든 J x 보유방식
    events = {}
    for Jx in JS:
        for skx in (0, 1):
            Dx = cohort(cache[("dec", Jx)], skx, EVENT_H)
            evx = np.nanmean(Dx[:, :, 9] - Dx[:, :, 0], axis=0)
            events[f"{Jx}_{skx}"] = [None if np.isnan(x) else round(float(x), 6) for x in evx]
    print("  지속 기간 계산 완료")

    valid = [g for g in grid if g["train"] and g["train"]["n"] >= 24]
    best = max(valid, key=lambda g: g["train"]["mean"])
    J, K, skip = best["J"], best["K"], best["skip"]
    print(f"최적(학습구간): J={J} K={K} skip={skip} 월 {best['train']['mean']:.4%}")
    S = cache[(J, K, skip)]
    first = next(i for i in range(T) if not np.isnan(S[i]).any())
    ms = months[first:]
    km = kospi_m.reindex(ms).values if len(kospi_m) else np.full(len(ms), np.nan)
    series = {
        "months": ms,
        "spread": (S[first:, 9] - S[first:, 0]).tolist(),
        "winners": S[first:, 9].tolist(),
        "losers": S[first:, 0].tolist(),
        "kospi": km.tolist(),
    }
    dec_means = [float(np.nanmean(S[first:, d])) for d in range(10)]

    # 이벤트 타임 (형성 후 1~36개월 승자-패자)
    Dev = cohort(cache[("dec", J)], skip, EVENT_H)
    ev = Dev[:, :, 9] - Dev[:, :, 0]
    ev_mean = np.nanmean(ev, axis=0)
    ev_t = []
    for h in range(EVENT_H):
        v = ev[:, h][~np.isnan(ev[:, h])]
        ev_t.append(float(v.mean() / (v.std(ddof=1) / math.sqrt(len(v)))) if len(v) > 2 and v.std() > 0 else None)

    # ---------- 현재 상위/하위 종목 (일별 데이터로 계산) ----------
    latest_d = dt.datetime.strptime(latest, "%Y%m%d").date()
    start_d = (pd.Timestamp(latest_d) - pd.DateOffset(months=J)).strftime("%Y%m%d")
    win_dates = [d for d in dates if d > start_d]
    end_dates = win_dates[:-5] if skip and len(win_dates) > 5 else win_dates
    w = stk[stk["date"].isin(end_dates)]
    first_day, last_day = end_dates[0], end_dates[-1]
    present_first = set(stk.loc[stk["date"] == first_day, "code"])
    present_last = set(stk.loc[stk["date"] == latest, "code"])
    cum = w.groupby("code")["g"].prod() - 1
    cum = cum[cum.index.isin(present_first & present_last)]
    lastrow = stk[stk["date"] == latest].set_index("code")
    d1m = (pd.Timestamp(latest_d) - pd.DateOffset(months=1)).strftime("%Y%m%d")
    r1m = stk[stk["date"] > d1m].groupby("code")["g"].prod() - 1

    def rows(codes):
        out = []
        for c in codes:
            lr = lastrow.loc[c]
            out.append({"code": c, "name": lr["name"], "ret": float(cum[c]), "r1m": float(r1m.get(c, np.nan)),
                        "close": float(lr["close"]) if pd.notna(lr["close"]) else None,
                        "mktcap": float(lr["mktcap"]) if pd.notna(lr["mktcap"]) else None})
        return out

    ranked = cum.sort_values(ascending=False)
    # 현재 시점 10분위별 종목 (시가총액 큰 순)
    pr = cum.rank(pct=True, method="first")
    cur_dec = np.clip(np.ceil(pr * 10).astype(int) - 1, 0, 9)
    cur_deciles = []
    for d in range(10):
        members = cur_dec[cur_dec == d].index
        mc = lastrow.reindex(members)["mktcap"].fillna(0).sort_values(ascending=False)
        cur_deciles.append({"n": int(len(members)), "lo": float(cum[members].min()) if len(members) else None,
                            "hi": float(cum[members].max()) if len(members) else None, "rows": rows(mc.index)})
    current = {"window_start": first_day, "window_end": last_day, "n_universe": int(len(cum)),
               "top": rows(ranked.index[:TOP_N]), "bottom": rows(ranked.index[::-1][:TOP_N]),
               "decile_cut_top": float(ranked.quantile(0.9)), "decile_cut_bottom": float(ranked.quantile(0.1)),
               "deciles": cur_deciles}

    # 모든 J x 보유방식의 현재 순위 (10분위 화면에서 조합을 바꿔 볼 때 사용)
    cur_rank, info_codes = {}, set()
    for Jx in JS:
        sx_ = (pd.Timestamp(latest_d) - pd.DateOffset(months=Jx)).strftime("%Y%m%d")
        wd = [d for d in dates if d > sx_]
        for skx in (0, 1):
            ed = wd[:-5] if skx and len(wd) > 5 else wd
            pf = set(stk.loc[stk["date"] == ed[0], "code"])
            cx = stk[stk["date"].isin(ed)].groupby("code")["g"].prod() - 1
            cx = cx[cx.index.isin(pf & present_last)]
            prx = cx.rank(pct=True, method="first")
            dx = np.clip(np.ceil(prx * 10).astype(int) - 1, 0, 9)
            cur_rank[f"{Jx}_{skx}"] = {"start": ed[0], "end": ed[-1],
                                       "rows": [[c, round(float(cx[c]), 5), int(dx[c])] for c in cx.index]}
            info_codes |= set(cx.index)
    stock_info = {}
    for c in info_codes:
        if c in lastrow.index:
            lr = lastrow.loc[c]
            stock_info[c] = [lr["name"], None if pd.isna(r1m.get(c, np.nan)) else round(float(r1m[c]), 5),
                             None if pd.isna(lr["mktcap"]) else float(lr["mktcap"]),
                             None if pd.isna(lr["close"]) else float(lr["close"])]

    # ---------- 업종 ----------
    sectors, themes_out = [], []
    smap_file = None
    if not idx.empty:
        ix = idx.dropna(subset=["fluc"]).copy()
        ix["name"] = ix["name"].str.strip()
        # 직접 구성 테마: 구성 종목의 일별 등락률 단순평균(매일 동일가중)
        for tname, tnames in THEMES.items():
            tcodes = set(stk.loc[stk["name"].isin(tnames), "code"])
            if not tcodes:
                continue
            tday = stk[stk["code"].isin(tcodes)].groupby("date")["fluc"].mean()
            label = f"{tname}(직접 구성)"
            ix = pd.concat([ix, pd.DataFrame({"name": label, "fluc": tday.values, "close": np.nan,
                                              "date": tday.index})], ignore_index=True)
            mem = []
            for c in tcodes:
                if c not in lastrow.index:
                    continue
                lr = lastrow.loc[c]
                rj = cum.get(c, np.nan)
                mem.append({"code": c, "name": lr["name"], "retJ": None if pd.isna(rj) else float(rj),
                            "r1m": None if pd.isna(r1m.get(c, np.nan)) else float(r1m[c]),
                            "mktcap": None if pd.isna(lr["mktcap"]) else float(lr["mktcap"])})
            mem.sort(key=lambda x: -(x["mktcap"] or 0))
            themes_out.append({"name": label, "members": mem, "n_hist": len(tcodes)})
            print(f"테마 {label}: 과거 포함 {len(tcodes)}종목, 현재 상장 {len(mem)}종목")
        names = [n for n in ix.loc[ix["date"] == latest, "name"].unique()
                 if not any(p in n for p in NON_SECTOR) and n != "제조"]
        ix = ix[ix["name"].isin(names)]
        ix["g"] = 1 + ix["fluc"] / 100

        def per(months_back, end_list=None):
            s = (pd.Timestamp(latest_d) - pd.DateOffset(months=months_back)).strftime("%Y%m%d")
            sub = ix[(ix["date"] > s) & (ix["date"].isin(end_list) if end_list is not None else True)]
            ok = sub.groupby("name")["date"].min() <= min(d for d in dates if d > s)
            r = sub.groupby("name")["g"].prod() - 1
            return r[ok.reindex(r.index).fillna(False)]

        rJ = per(J, end_dates)
        r1, r3, r6_, r9, r12 = per(1), per(3), per(6), per(9), per(12)
        for n in rJ.sort_values(ascending=False).index:
            sectors.append({"name": n, "retJ": float(rJ[n]), "r1": r1.get(n), "r3": r3.get(n),
                            "r6": r6_.get(n), "r9": r9.get(n), "r12": r12.get(n),
                            "custom": n.endswith("(직접 구성)")})

        # 업종별 구성 종목 (KRX 업종분류 현황 CSV가 저장소에 있을 때)
        smap, smap_file = load_sector_map()
        if smap is not None:
            print(f"업종 구성 파일: {smap_file} ({len(smap)}종목)")
            smap["_n"] = smap["업종명"].map(norm_name)
            groups = {k: list(v) for k, v in smap.groupby("_n")["종목코드"]}
        else:
            print("업종 구성 파일 없음 -> 공식 업종은 구성 종목을 표시하지 않음")
            groups = {}
        theme_codes = {t["name"]: [m["code"] for m in t["members"]] for t in themes_out}

        def add_info(c):
            if c in stock_info or c not in lastrow.index:
                return
            lr = lastrow.loc[c]
            stock_info[c] = [lr["name"], None if pd.isna(r1m.get(c, np.nan)) else round(float(r1m[c]), 5),
                             None if pd.isna(lr["mktcap"]) else float(lr["mktcap"]),
                             None if pd.isna(lr["close"]) else float(lr["close"])]

        unmatched = []
        for sec in sectors:
            if sec["custom"]:
                codes = theme_codes.get(sec["name"], [])
            else:
                key = norm_name(sec["name"])
                codes = groups.get(key)
                if codes is None:
                    hits = [k for k in groups if k and (k in key or key in k)]
                    codes = groups[hits[0]] if len(hits) == 1 else None
                if codes is None:
                    if groups:
                        unmatched.append(sec["name"])
                    sec["members"] = None
                    continue
            codes = [c for c in codes if c in lastrow.index]
            for c in codes:
                add_info(c)
            codes.sort(key=lambda c: -(stock_info[c][2] or 0))
            sec["members"] = codes
        if unmatched:
            print("업종 구성 파일에서 못 찾은 업종:", ", ".join(unmatched))

    # ================= 전략 비교 (고정 파라미터, 조합 탐색 없음) =================
    print("전략 비교 계산 중…")
    cols = ret.columns
    stk_m = stk[stk["ym"].isin(months)]
    mcap = stk_m.groupby(["ym", "code"])["mktcap"].last().unstack().reindex(index=months, columns=cols).values
    stk["r"] = stk["fluc"] / 100
    stk["r2"] = stk["r"] ** 2
    vs = stk[stk["ym"].isin(months)].groupby(["ym", "code"]).agg(n=("r", "size"), s1=("r", "sum"), s2=("r2", "sum"))
    vn = vs["n"].unstack().reindex(index=months, columns=cols).fillna(0).values
    v1 = vs["s1"].unstack().reindex(index=months, columns=cols).fillna(0).values
    v2 = vs["s2"].unstack().reindex(index=months, columns=cols).fillna(0).values
    stk.sort_values(["code", "date"], inplace=True)
    stk["aidx"] = stk.groupby("code")["g"].cumprod()
    am = stk[stk["ym"].isin(months)].groupby(["ym", "code"])["aidx"]
    amax = am.max().unstack().reindex(index=months, columns=cols).values
    alast = am.last().unstack().reindex(index=months, columns=cols).values

    def roll_sum(A, w):
        out = np.full_like(A, np.nan, dtype=float)
        c = np.cumsum(np.nan_to_num(A, nan=0.0), axis=0)
        cnt = np.cumsum(~np.isnan(A), axis=0)
        for t in range(w - 1, T):
            s = c[t] - (c[t - w] if t >= w else 0)
            k = cnt[t] - (cnt[t - w] if t >= w else 0)
            v = s.copy()
            v[k < w] = np.nan
            out[t] = v
        return out

    def roll_max(A, w):
        out = np.full_like(A, np.nan, dtype=float)
        for t in range(w - 1, T):
            win = A[t - w + 1:t + 1]
            ok = ~np.isnan(win).any(axis=0)
            v = np.nanmax(np.where(np.isnan(win), -np.inf, win), axis=0)
            v[~ok] = np.nan
            out[t] = v
        return out

    def deciles_sig(sig, mask=None):
        dec = np.full((T, N), -1, dtype=int)
        for t in range(T):
            v = sig[t].copy()
            if mask is not None:
                v[~mask[t]] = np.nan
            ok = ~np.isnan(v)
            if ok.sum() < 50:
                continue
            rk = pd.Series(v[ok]).rank(pct=True, method="first").values
            dec[t, ok] = np.clip(np.ceil(rk * 10).astype(int) - 1, 0, 9)
        return dec

    sig_rev1 = logR.copy()
    sig_rev36 = roll_sum(logR, 36)
    n12, s112, s212 = roll_sum(np.where(vn > 0, vn, np.nan), 12), roll_sum(np.where(vn > 0, v1, np.nan), 12), roll_sum(np.where(vn > 0, v2, np.nan), 12)
    with np.errstate(invalid="ignore", divide="ignore"):
        sig_vol = np.sqrt((s212 - s112 ** 2 / n12) / (n12 - 1))
    sig_vol[~(n12 >= 150)] = np.nan
    sig_vol[np.isnan(R)] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        sig_hi = alast / roll_max(amax, 12)
    sig_hi[np.isnan(R)] = np.nan
    sig_mom121 = np.full((T, N), np.nan)
    for t in range(12, T):
        win = logR[t - 11:t]
        ok = ~np.isnan(win).any(axis=0) & ~np.isnan(R[t])
        v = win.sum(axis=0)
        v[~ok] = np.nan
        sig_mom121[t] = v
    big = np.zeros((T, N), dtype=bool)
    for t in range(T):
        v = mcap[t].copy()
        v[np.isnan(sig_mom121[t])] = np.nan
        ok = ~np.isnan(v)
        if ok.sum() > 0:
            order = np.argsort(-np.where(ok, v, -np.inf))[:min(200, ok.sum())]
            big[t, order] = True

    km_all = kospi_m.reindex(months).values if len(kospi_m) else np.full(T, np.nan)
    with np.errstate(invalid="ignore"):
        ew_all = np.nanmean(R, axis=1)            # 전 종목 동일가중 월수익률 (공정한 기준선)

    def pack(series_long, series_short, start):
        spread = series_long - series_short
        res = {}
        for key, arr in (("spread", spread), ("long", series_long), ("short", series_short),
                         ("excess", series_long - km_all), ("short_excess", series_short - km_all),
                         ("excess_ew", series_long - ew_all),
                         ("short_excess_ew", series_short - ew_all), ("kospi", km_all), ("ew", ew_all)):
            res[key] = {"all": stats(arr[start:]), "train": stats(arr[start:split_idx]) if split_idx > start else None,
                        "test": stats(arr[max(start, split_idx):])}
        res["series"] = {"months": months[start:], "long": series_long[start:].tolist(),
                         "short": series_short[start:].tolist(), "kospi": km_all[start:].tolist(),
                         "ew": ew_all[start:].tolist()}
        return res

    SPECS = [
        ("rev1", "단기 반전", sig_rev1, None, 1, "low",
         "지난 1개월 가장 많이 떨어진 10%를 사고, 가장 많이 오른 10%를 판다. 1개월 보유.",
         "아주 짧은 기간에는 과잉반응이 되돌려지는 경향이 있다는 아이디어입니다."),
        ("rev36", "장기 반전", sig_rev36, None, 12, "low",
         "지난 3년 가장 많이 떨어진 10%를 사고, 가장 많이 오른 10%를 판다. 12개월 보유.",
         "투자자가 장기적으로 과잉반응해 패자가 저평가된다는 아이디어입니다(De Bondt & Thaler 1985)."),
        ("lowvol", "저변동성", sig_vol, None, 1, "low",
         "지난 12개월 일별 주가 변동이 가장 작은 10%를 사고, 가장 큰 10%를 판다. 1개월 보유.",
         "덜 흔들리는 주식이 위험 대비 더 좋은 성과를 냈다는 여러 나라의 연구가 근거입니다."),
        ("high52", "52주 신고가", sig_hi, None, 6, "high",
         "주가가 52주 최고가에 가장 가까운 10%를 사고, 가장 먼 10%를 판다. 6개월 보유.",
         "투자자가 52주 고점을 기준점으로 삼아 좋은 소식에 늦게 반응한다는 아이디어입니다(George & Hwang 2004)."),
        ("bigmom", "대형주 모멘텀", sig_mom121, big, 1, "high",
         "시가총액 상위 200종목 안에서, 지난 12개월(최근 1개월 제외) 수익률 상위 10%를 사고 하위 10%를 판다. 1개월 보유.",
         "소형 테마주의 급등락을 빼고, 학계·업계 표준 방식(12-1 모멘텀)으로 다시 보는 것입니다."),
    ]
    strategies = []
    st_dec = {}
    for sid, name, sig, mask, Kh, side, rule, why in SPECS:
        dec = deciles_sig(sig, mask)
        st_dec[sid] = dec
        Ds = cohort(dec, 0, Kh)
        Ss = strategy(Ds, Kh)
        valid = [i for i in range(T) if not np.isnan(Ss[i]).any()]
        if not valid:
            continue
        start = valid[0]
        lo_, hi_ = (0, 9) if side == "low" else (9, 0)
        res = pack(Ss[:, lo_], Ss[:, hi_], start)
        res.update({"id": sid, "name": name, "rule": rule, "why": why, "hold": Kh,
                    "deciles": [float(np.nanmean(Ss[start:, d])) for d in range(10)], "side": side})
        strategies.append(res)
        print(f"  {name}: 롱숏 월 {res['spread']['all']['mean']:.4%}, t={res['spread']['all']['t']:.2f}")

    # 기준: 원논문 모멘텀 (원논문 대표 조합 6/6, 바로 보유로 고정)
    S66 = cache[(6, 6, 0)]
    f66 = next(i for i in range(T) if not np.isnan(S66[i]).any())
    base_long = np.full(T, np.nan); base_short = np.full(T, np.nan)
    base_long[f66:] = S66[f66:, 9]; base_short[f66:] = S66[f66:, 0]
    base = pack(base_long, base_short, f66)
    base.update({"id": "jt", "name": "원논문 모멘텀 (6/6)",
                 "rule": "지난 6개월 수익률 상위 10%를 사고 하위 10%를 판다. 6개월 보유.",
                 "why": "이 대시보드의 출발점인 Jegadeesh & Titman(1993)의 대표 조합입니다.",
                 "hold": 6, "side": "high", "deciles": [float(np.nanmean(S66[f66:, d])) for d in range(10)]})
    strategies.insert(0, base)
    # 10분위별 동일가중 대비 초과수익 (우연인지 판단용)
    dec_stats = [stats(S[first:, d] - km_all[first:]) for d in range(10)]

    # ---------- 전략별 현재 종목 (일별 데이터) ----------
    print("전략별 현재 종목 계산 중…")
    W = stk.pivot(index="date", columns="code", values="r").sort_index()
    di = list(W.index)
    lastrow2 = stk[stk["date"] == latest].set_index("code")
    alive = set(lastrow2.index)
    LW = np.log1p(W)

    def window_ret(d_from, d_to):
        sub = LW.loc[(LW.index > d_from) & (LW.index <= d_to)]
        if sub.empty:
            return pd.Series(dtype=float)
        first_d = sub.index[0]
        present = sub.loc[first_d].notna()
        r = np.expm1(sub.sum(axis=0, min_count=1))
        return r[present & r.notna()]

    def dago(m):
        return (pd.Timestamp(latest_d) - pd.DateOffset(months=m)).strftime("%Y%m%d")

    def pick_rows(series, asc, label, fmt):
        s = series[series.index.isin(alive)].dropna().sort_values(ascending=asc)
        out = []
        for c in s.index[:max(TOP_N, len(s) // 10)]:      # 상위 10% 전체
            lr = lastrow2.loc[c]
            out.append({"code": c, "name": lr["name"], "val": float(s[c]), "r1m": float(r1m.get(c, np.nan)),
                        "close": float(lr["close"]) if pd.notna(lr["close"]) else None,
                        "mktcap": float(lr["mktcap"]) if pd.notna(lr["mktcap"]) else None})
        return {"label": label, "fmt": fmt, "rows": out, "n": int(len(s))}

    picks = {}
    picks["jt"] = pick_rows(window_ret(dago(6), latest), False, "6개월 수익률", "pct")
    picks["rev1"] = pick_rows(window_ret(dago(1), latest), True, "1개월 수익률", "pct")
    picks["rev36"] = pick_rows(window_ret(dago(36), latest), True, "3년 수익률", "pct")
    last252 = W.iloc[-252:]
    cnt = last252.notna().sum()
    vol = last252.std(ddof=1) * math.sqrt(252)
    picks["lowvol"] = pick_rows(vol[(cnt >= 200)], True, "연 변동성", "pct0")
    aidx_w = np.exp(LW.iloc[-252:].fillna(0).cumsum())
    aidx_w = aidx_w.where(last252.notna().cumsum() > 0)
    hi_ratio = (aidx_w.iloc[-1] / aidx_w.max()) - 1
    picks["high52"] = pick_rows(hi_ratio[(cnt >= 200)], False, "52주 고점 대비", "pct")
    mom121 = window_ret(dago(12), dago(1))
    caps = lastrow2["mktcap"].dropna().sort_values(ascending=False)
    top200 = set(caps.index[:200])
    picks["bigmom"] = pick_rows(mom121[mom121.index.isin(top200)], False, "12-1개월 수익률", "pct")
    for s_ in strategies:
        s_["picks"] = picks.get(s_["id"])

    out = {
        "generated_at": (dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).replace(tzinfo=None)).strftime("%Y-%m-%d %H:%M KST"),
        "data_start": dates[0], "data_end": latest, "n_trading_days": len(dates),
        "backtest_start": ms[0] if ms else None, "backtest_end": months[-1] if months else None,
        "split_month": split_label, "split_year_end": SPLIT_YEAR_END,
        "best": {"J": J, "K": K, "skip": skip, "all": best["all"], "train": best["train"], "test": best["test"]},
        "grid": grid, "series": series, "deciles": dec_means, "months": months, "events": events,
        "kospi_m": [None if np.isnan(x) else round(float(x), 6) for x in km_early],
        "event": {"mean": ev_mean.tolist(), "t": ev_t},
        "current": current, "sectors": sectors,
        "paper": {"spread_6_6": 0.0095, "best": "12/3 (1주 건너뛰기) 월 1.49%"},
        "strategies": strategies, "decile_stats": dec_stats, "n_excluded_days": n_excluded,
        "cur_rank": cur_rank, "stock_info": stock_info, "themes": themes_out,
        "sector_map_file": smap_file if len(sectors) else None,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(clean(out), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"저장: {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
