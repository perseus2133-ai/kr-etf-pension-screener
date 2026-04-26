"""한국 ETF 연금계좌 추천 Streamlit 앱.

KRX 전체 ETF를 전수 조사하여 가중치 기반 스코어링으로
연금계좌에 적합한 종목을 추천한다.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import FinanceDataReader as fdr
from bs4 import BeautifulSoup  # noqa: F401  (옵션 폴백용)


EXCLUDE_KEYWORDS = [
    '레버리지', '인버스', '선물', '2X', '곱버스',
    '합성', 'KODEX 200선물', 'TIGER 인버스',
]
SECTOR_KEYWORDS = [
    'HBM', 'AI', '인공지능', '반도체', 'SOC',
    '전력', '전력망', '원자력', 'SMR', '데이터센터',
    '로봇', '방산',
]
REQUEST_TIMEOUT = 10
SECTOR_BONUS_PER_HIT = 5
MAX_SECTOR_BONUS = 15


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_etf_list() -> pd.DataFrame:
    """KRX 전체 ETF 리스트를 FinanceDataReader로 조회한다."""
    try:
        df = fdr.StockListing('ETF/KR')
    except Exception as exc:  # noqa: BLE001
        st.error(f"ETF 리스트 조회 실패: {exc}")
        return pd.DataFrame(columns=['symbol', 'name'])

    rename_map = {}
    for col in df.columns:
        lc = col.lower()
        if lc in ('symbol', 'code'):
            rename_map[col] = 'symbol'
        elif lc == 'name':
            rename_map[col] = 'name'
    df = df.rename(columns=rename_map)
    if 'symbol' not in df.columns or 'name' not in df.columns:
        return pd.DataFrame(columns=['symbol', 'name'])

    df['symbol'] = df['symbol'].astype(str).str.zfill(6)
    return (
        df[['symbol', 'name']]
        .dropna()
        .drop_duplicates(subset='symbol')
        .reset_index(drop=True)
    )


def fetch_price_metrics(symbol: str, start: str, end: str) -> tuple[float, float]:
    """종목별 1년 수익률(%)과 연간 변동성(%)을 계산한다.

    실패 시 ``(np.nan, np.nan)`` 반환.
    """
    try:
        df = fdr.DataReader(symbol, start, end)
    except Exception:  # noqa: BLE001
        return np.nan, np.nan

    if df is None or df.empty or 'Close' not in df.columns or len(df) < 30:
        return np.nan, np.nan

    first = df['Close'].iloc[0]
    last = df['Close'].iloc[-1]
    if pd.isna(first) or pd.isna(last) or first <= 0:
        return np.nan, np.nan

    ret = (last / first - 1) * 100
    daily = df['Close'].pct_change().dropna()
    if len(daily) < 2:
        return float(ret), np.nan
    vol = daily.std() * np.sqrt(252) * 100
    return float(ret), float(vol)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_price_metrics(symbols: tuple[str, ...]) -> pd.DataFrame:
    """전체 종목 가격 지표를 수집한다 (진행률 표시).

    캐시되므로 1시간 동안 재호출 시 즉시 반환.
    """
    end = datetime.today()
    start = end - timedelta(days=365)
    start_s = start.strftime('%Y-%m-%d')
    end_s = end.strftime('%Y-%m-%d')

    rows = []
    progress = st.progress(0.0, text="ETF 가격 데이터 수집 중... (최초 실행 시 수 분 소요)")
    total = len(symbols)
    for i, sym in enumerate(symbols, start=1):
        ret, vol = fetch_price_metrics(sym, start_s, end_s)
        rows.append({'symbol': sym, 'return_1y': ret, 'volatility': vol})
        if i % 5 == 0 or i == total:
            progress.progress(i / total, text=f"가격 데이터 수집 중... ({i}/{total})")
    progress.empty()
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ter_dividend_map() -> dict:
    """네이버 금융 ETF 페이지에서 총보수/분배금 수익률을 수집한다.

    네이버 ETF 리스트 API/페이지는 TER을 직접 노출하지 않는 경우가 많다.
    실패 시 빈 dict를 반환하고, 호출부에서 NaN 처리한다.
    모든 외부 호출은 try-except + 타임아웃으로 보호된다.
    """
    out: dict[str, dict[str, float]] = {}

    def _safe_float(value) -> float:
        try:
            if value is None or value == '' or value == 'N/A':
                return np.nan
            return float(str(value).replace('%', '').replace(',', '').strip())
        except (TypeError, ValueError):
            return np.nan

    try:
        url = (
            "https://finance.naver.com/api/sise/etfItemList.nhn"
            "?etfType=0&targetColumn=market_sum&sortOrder=desc"
        )
        headers = {
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36'
            ),
            'Referer': 'https://finance.naver.com/sise/etf.naver',
            'Accept': 'application/json, text/plain, */*',
        }
        resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        items = data.get('result', {}).get('etfItemList', []) or []
        for item in items:
            code = str(item.get('itemcode', '')).zfill(6)
            if not code:
                continue
            out[code] = {
                'ter': _safe_float(item.get('expensesRatio')),
                'dividend_yield': _safe_float(item.get('dividendYield')),
            }
    except Exception:  # noqa: BLE001
        return out
    return out


def calculate_sector_bonus(name: str) -> int:
    """종목명에 2026년 주도 섹터 키워드 매칭 시 가산점을 계산한다.

    매칭 1회당 ``SECTOR_BONUS_PER_HIT``점, 최대 ``MAX_SECTOR_BONUS``점.
    """
    if not isinstance(name, str):
        return 0
    hits = sum(1 for kw in SECTOR_KEYWORDS if kw in name)
    return min(hits * SECTOR_BONUS_PER_HIT, MAX_SECTOR_BONUS)


def is_excluded_for_pension(name: str) -> bool:
    """연금계좌 매수 불가 종목인지 판정한다."""
    if not isinstance(name, str):
        return False
    return any(kw in name for kw in EXCLUDE_KEYWORDS)


def normalize_minmax(series: pd.Series) -> pd.Series:
    """0~100 스케일 min-max 정규화. NaN은 0으로 대체."""
    s = series.fillna(0).astype(float)
    smin, smax = s.min(), s.max()
    if smax == smin:
        return pd.Series(50.0, index=s.index)
    return (s - smin) / (smax - smin) * 100


def compute_scores(
    df: pd.DataFrame,
    w_growth: float,
    w_stability: float,
    w_dividend: float,
    apply_sector_bonus: bool,
) -> pd.DataFrame:
    """가중치 기반 스코어링 알고리즘을 적용한다.

    Score = 정규화수익률·w_g + (100 - 정규화변동성)·w_s
            + 정규화배당·w_d - 정규화총보수·0.2
    가중치는 합이 1이 되도록 정규화된다.
    """
    df = df.copy()
    total_w = w_growth + w_stability + w_dividend
    if total_w <= 0:
        total_w = 1.0
    w_g = w_growth / total_w
    w_s = w_stability / total_w
    w_d = w_dividend / total_w

    norm_ret = normalize_minmax(df['return_1y'])
    norm_vol = normalize_minmax(df['volatility'])
    norm_div = normalize_minmax(df['dividend_yield'])
    norm_ter = normalize_minmax(df['ter'])

    base_score = (
        norm_ret * w_g
        + (100 - norm_vol) * w_s
        + norm_div * w_d
        - norm_ter * 0.2
    )

    if apply_sector_bonus:
        bonus = df['name'].apply(calculate_sector_bonus)
    else:
        bonus = pd.Series(0, index=df.index)

    df['sector_bonus'] = bonus.astype(int)
    df['final_score'] = base_score + bonus
    return df


def format_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """UI 표시용 포맷팅: NaN을 'N/A'로, 숫자는 소수점 2자리로."""

    def _fmt(x) -> str:
        return 'N/A' if pd.isna(x) else f"{x:.2f}"

    out = pd.DataFrame()
    out['종목명'] = df['name']
    out['종목코드'] = df['symbol']
    out['1년 수익률(%)'] = df['return_1y'].map(_fmt)
    out['변동성(%)'] = df['volatility'].map(_fmt)
    out['총보수(%)'] = df['ter'].map(_fmt)
    out['배당률(%)'] = df['dividend_yield'].map(_fmt)
    out['가산점'] = df['sector_bonus'].astype(int)
    out['최종 스코어'] = df['final_score'].map(lambda x: f"{x:.2f}")
    out['네이버금융'] = df['symbol'].map(
        lambda s: f"https://finance.naver.com/item/main.naver?code={s}"
    )
    return out


def render_sidebar() -> dict:
    """사이드바 컨트롤을 렌더링하고 사용자 설정값을 반환한다."""
    st.sidebar.header("⚙️ 분석 설정")

    st.sidebar.subheader("가중치")
    w_growth = st.sidebar.slider("성장성 중심", 0.0, 1.0, 0.5, 0.05)
    w_stability = st.sidebar.slider("안정성 중심", 0.0, 1.0, 0.3, 0.05)
    w_dividend = st.sidebar.slider("배당 중심", 0.0, 1.0, 0.2, 0.05)
    st.sidebar.caption(f"세 슬라이더 합으로 정규화 (현재 합={w_growth + w_stability + w_dividend:.2f})")

    st.sidebar.subheader("필터 / 옵션")
    exclude_pension = st.sidebar.checkbox(
        "연금계좌 매수 불가 종목 제외 (레버리지/인버스/선물/합성/2X 등)",
        value=True,
    )
    apply_bonus = st.sidebar.checkbox(
        "2026년 주도 섹터 가산점 적용 (HBM/AI/반도체/원자력/SMR/방산 등)",
        value=True,
    )

    st.sidebar.subheader("데이터")
    if st.sidebar.button("🔄 데이터 새로고침"):
        st.cache_data.clear()
        st.rerun()

    return {
        'w_growth': w_growth,
        'w_stability': w_stability,
        'w_dividend': w_dividend,
        'exclude_pension': exclude_pension,
        'apply_bonus': apply_bonus,
    }


def main():
    """Streamlit 앱 엔트리포인트."""
    st.set_page_config(
        page_title="한국 ETF 연금계좌 추천",
        page_icon="📊",
        layout="wide",
    )
    st.title("📊 한국 ETF 연금계좌 추천")
    st.caption("KRX 전체 ETF를 전수 조사하여 연금계좌에 최적인 종목을 스코어링합니다.")

    cfg = render_sidebar()

    etf_list = fetch_etf_list()
    if etf_list.empty:
        st.warning("ETF 리스트를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
        return

    total_count = len(etf_list)
    price_df = fetch_all_price_metrics(tuple(etf_list['symbol'].tolist()))
    ter_map = fetch_ter_dividend_map()

    df = etf_list.merge(price_df, on='symbol', how='left')
    df['ter'] = df['symbol'].map(lambda s: ter_map.get(s, {}).get('ter', np.nan))
    df['dividend_yield'] = df['symbol'].map(
        lambda s: ter_map.get(s, {}).get('dividend_yield', np.nan)
    )

    if cfg['exclude_pension']:
        mask = ~df['name'].apply(is_excluded_for_pension)
        df = df[mask].reset_index(drop=True)

    df = df.dropna(subset=['return_1y']).reset_index(drop=True)
    filtered_count = len(df)

    if df.empty:
        st.info("분석 가능한 ETF가 없습니다. 데이터 수집을 다시 시도해 주세요.")
        return

    scored = compute_scores(
        df,
        cfg['w_growth'], cfg['w_stability'], cfg['w_dividend'],
        cfg['apply_bonus'],
    )
    scored = scored.sort_values('final_score', ascending=False).reset_index(drop=True)

    col1, col2 = st.columns(2)
    col1.metric("전체 ETF 개수", total_count)
    col2.metric("필터링 후 분석 대상", filtered_count)

    st.subheader("🏆 상위 10개 ETF")
    top10 = scored.head(10)
    fig = px.bar(
        top10,
        x='name',
        y='final_score',
        color='return_1y',
        color_continuous_scale='RdYlGn',
        labels={
            'name': '종목명',
            'final_score': '최종 스코어',
            'return_1y': '1년 수익률(%)',
        },
    )
    fig.update_layout(xaxis_tickangle=-30, height=500, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 상세 데이터 (스코어 내림차순)")
    display_df = format_for_display(scored)
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            '네이버금융': st.column_config.LinkColumn(
                '네이버금융', display_text='바로가기'
            ),
        },
    )

    with st.expander("ℹ️ 스코어링 로직 설명"):
        st.markdown(
            """
- **정규화**: 1년 수익률·변동성·총보수·분배금률을 0~100 min-max 정규화
- **기본 공식**: `Score = 정규화수익률·w_g + (100 - 정규화변동성)·w_s + 정규화배당·w_d - 정규화총보수·0.2`
- **가중치**: 사이드바에서 조절. 세 슬라이더 합으로 나눠 합이 1이 되도록 정규화됨
- **가산점**: 종목명에 2026년 주도 섹터 키워드 매칭 시 +5점, 최대 +15점
- **연금계좌 필터**: 레버리지/인버스/선물/합성/곱버스/2X 키워드 포함 종목 제외
- **데이터 N/A**: 외부 크롤링 실패 시 'N/A'로 표기, 스코어 계산 시에는 0으로 대체
            """
        )


if __name__ == "__main__":
    main()
