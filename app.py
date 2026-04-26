"""한국 ETF 연금계좌 추천 Streamlit 앱.

KRX 전체 ETF를 전수 조사하여 장기 지표(3Y CAGR/MDD) + 섹터 전망 가중치
기반 스코어링으로 연금계좌에 적합한 종목을 추천한다.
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
LOOKBACK_DAYS = 365 * 3 + 5  # 약 3년치 가격 데이터

# ETF를 자동 분류하기 위한 섹터 규칙 (위에서부터 우선 매칭)
SECTOR_RULES: list[tuple[str, list[str]]] = [
    ('반도체/AI/HBM',  ['HBM', '반도체', 'AI', '인공지능', 'SOC', '데이터센터']),
    ('전력/원전/SMR', ['SMR', '원전', '원자력', '전력']),
    ('방산/우주',     ['방산', '우주', '항공']),
    ('로봇/자동화',   ['로봇', '자동화', '메카트로닉스']),
    ('2차전지/배터리', ['2차전지', '배터리', '리튬', 'K-배터리', '전기차']),
    ('바이오/헬스케어', ['바이오', '헬스케어', '제약', '의료']),
    ('IT/플랫폼/게임', ['플랫폼', '인터넷', '게임', '미디어', '엔터', '메타버스', 'IT']),
    ('금융/은행',      ['은행', '증권', '보험', '금융']),
    ('자동차/모빌리티', ['자동차', '모빌리티']),
    ('부동산/리츠',    ['리츠', '부동산', 'REIT']),
    ('채권/금리',      ['채권', '국채', '회사채', 'KOFR', '단기채', '장기채']),
    ('배당/인컴',      ['배당', '인컴', '커버드콜']),
    ('원자재/금',      ['금속', '구리', '농산물', '원유', '에너지', '원자재', '골드', '금현물']),
    ('해외(미국/선진)', ['S&P', '나스닥', '미국', '다우', '선진국', '글로벌']),
    ('해외(중국/신흥)', ['중국', '차이나', '인도', '베트남', '신흥', '아시아', '일본']),
    ('광범위지수(국내)', ['200', 'KOSPI', '코스피', 'KRX', '코스닥', 'KODEX TOP', 'TIGER TOP']),
]

# 섹터별 3~4년 디폴트 전망 (1=매우 부정 ~ 5=매우 긍정). 사이드바에서 사용자가 조정.
DEFAULT_SECTOR_OUTLOOK: dict[str, int] = {
    '반도체/AI/HBM': 5,
    '전력/원전/SMR': 5,
    '방산/우주': 4,
    '로봇/자동화': 4,
    '2차전지/배터리': 2,
    '바이오/헬스케어': 3,
    'IT/플랫폼/게임': 3,
    '금융/은행': 3,
    '자동차/모빌리티': 3,
    '부동산/리츠': 3,
    '채권/금리': 3,
    '배당/인컴': 3,
    '원자재/금': 4,
    '해외(미국/선진)': 4,
    '해외(중국/신흥)': 3,
    '광범위지수(국내)': 3,
    '기타': 3,
}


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


def fetch_price_metrics(symbol: str, start: str, end: str) -> dict:
    """장기 가격 지표를 한 번에 계산한다.

    반환 키: ``return_1y``, ``cagr_3y``, ``volatility``, ``mdd``.
    데이터 부족·오류 시 해당 키는 ``np.nan``.
    """
    nan_result = {
        'return_1y': np.nan,
        'cagr_3y': np.nan,
        'volatility': np.nan,
        'mdd': np.nan,
    }
    try:
        df = fdr.DataReader(symbol, start, end)
    except Exception:  # noqa: BLE001
        return nan_result

    if df is None or df.empty or 'Close' not in df.columns or len(df) < 30:
        return nan_result

    close = df['Close'].dropna()
    if len(close) < 30 or close.iloc[0] <= 0:
        return nan_result

    # 전체 기간 CAGR (실제 보유 기간 기준 연환산)
    days = (close.index[-1] - close.index[0]).days
    years = days / 365.25
    cagr = np.nan
    if years >= 0.8 and close.iloc[0] > 0:
        cagr = ((close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1) * 100

    # 1년 수익률 (1년 전 데이터가 있을 때만)
    one_year_ago = close.index[-1] - pd.Timedelta(days=365)
    close_1y = close[close.index >= one_year_ago]
    ret_1y = np.nan
    if len(close_1y) > 30 and close_1y.iloc[0] > 0:
        ret_1y = (close_1y.iloc[-1] / close_1y.iloc[0] - 1) * 100

    # 변동성 (전체 기간)
    daily = close.pct_change().dropna()
    vol = np.nan
    if len(daily) > 30:
        vol = daily.std() * np.sqrt(252) * 100

    # 최대낙폭 (Max Drawdown)
    rolling_max = close.cummax()
    drawdown = (close - rolling_max) / rolling_max
    mdd = abs(drawdown.min()) * 100 if len(drawdown) > 0 else np.nan

    return {
        'return_1y': float(ret_1y) if not pd.isna(ret_1y) else np.nan,
        'cagr_3y': float(cagr) if not pd.isna(cagr) else np.nan,
        'volatility': float(vol) if not pd.isna(vol) else np.nan,
        'mdd': float(mdd) if not pd.isna(mdd) else np.nan,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_price_metrics(symbols: tuple[str, ...]) -> pd.DataFrame:
    """전체 종목 장기 가격 지표를 수집한다 (진행률 표시).

    캐시되므로 1시간 동안 재호출 시 즉시 반환.
    """
    end = datetime.today()
    start = end - timedelta(days=LOOKBACK_DAYS)
    start_s = start.strftime('%Y-%m-%d')
    end_s = end.strftime('%Y-%m-%d')

    rows = []
    progress = st.progress(0.0, text="ETF 가격 데이터 수집 중... (최초 실행 시 수 분 소요)")
    total = len(symbols)
    for i, sym in enumerate(symbols, start=1):
        metrics = fetch_price_metrics(sym, start_s, end_s)
        rows.append({'symbol': sym, **metrics})
        if i % 5 == 0 or i == total:
            progress.progress(i / total, text=f"가격 데이터 수집 중... ({i}/{total})")
    progress.empty()
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ter_dividend_map() -> dict:
    """네이버 금융 ETF 페이지에서 총보수/분배금 수익률을 수집한다.

    실패 시 빈 dict 반환. 호출부에서 NaN 처리.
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


def classify_sector(name: str) -> str:
    """ETF 종목명을 ``SECTOR_RULES`` 기반으로 섹터에 자동 분류한다."""
    if not isinstance(name, str):
        return '기타'
    for sector, keywords in SECTOR_RULES:
        for kw in keywords:
            if kw in name:
                return sector
    return '기타'


def calculate_sector_bonus(name: str) -> int:
    """종목명에 2026년 주도 섹터 키워드 매칭 시 가산점을 계산한다."""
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
    apply_keyword_bonus: bool,
    apply_outlook: bool,
    sector_outlook: dict[str, int],
    outlook_weight: float,
) -> pd.DataFrame:
    """가중치 + 섹터 전망 기반 스코어링.

    성장성: 3Y CAGR (없으면 1Y 수익률로 폴백)
    안정성: (100 - 변동성) 와 (100 - MDD) 평균
    배당: 분배금 수익률 (없으면 0)
    비용: -총보수 × 0.2

    추가 가산:
      - 키워드 가산점: 종목명 매칭 시 +5/매칭, 최대 +15
      - 섹터 전망 가산점: ``(전망점수 - 3) × outlook_weight``
    """
    df = df.copy()
    total_w = w_growth + w_stability + w_dividend
    if total_w <= 0:
        total_w = 1.0
    w_g = w_growth / total_w
    w_s = w_stability / total_w
    w_d = w_dividend / total_w

    # 성장성 — 3Y CAGR 우선, 없으면 1Y 수익률
    growth_series = df['cagr_3y'].combine_first(df['return_1y'])

    norm_growth = normalize_minmax(growth_series)
    norm_vol = normalize_minmax(df['volatility'])
    norm_mdd = normalize_minmax(df['mdd'])
    norm_div = normalize_minmax(df['dividend_yield'])
    norm_ter = normalize_minmax(df['ter'])

    stability_score = ((100 - norm_vol) + (100 - norm_mdd)) / 2

    base_score = (
        norm_growth * w_g
        + stability_score * w_s
        + norm_div * w_d
        - norm_ter * 0.2
    )

    # 키워드 가산점
    keyword_bonus = (
        df['name'].apply(calculate_sector_bonus)
        if apply_keyword_bonus
        else pd.Series(0, index=df.index)
    )

    # 섹터 전망 가산점: (전망 - 3) × outlook_weight
    if apply_outlook:
        outlook_score = df['sector'].map(sector_outlook).fillna(3)
        outlook_bonus = (outlook_score - 3) * outlook_weight
    else:
        outlook_score = pd.Series(3, index=df.index)
        outlook_bonus = pd.Series(0, index=df.index)

    df['growth_metric'] = growth_series
    df['stability_score'] = stability_score
    df['keyword_bonus'] = keyword_bonus.astype(int)
    df['outlook_score'] = outlook_score.astype(int)
    df['outlook_bonus'] = outlook_bonus.astype(float)
    df['final_score'] = base_score + keyword_bonus + outlook_bonus
    return df


def format_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """UI 표시용 포맷팅: NaN을 'N/A'로, 숫자는 소수점 2자리로."""

    def _fmt(x) -> str:
        return 'N/A' if pd.isna(x) else f"{x:.2f}"

    out = pd.DataFrame()
    out['종목명'] = df['name']
    out['종목코드'] = df['symbol']
    out['섹터'] = df['sector']
    out['전망(1~5)'] = df['outlook_score']
    out['3Y CAGR(%)'] = df['cagr_3y'].map(_fmt)
    out['1Y 수익률(%)'] = df['return_1y'].map(_fmt)
    out['변동성(%)'] = df['volatility'].map(_fmt)
    out['MDD(%)'] = df['mdd'].map(_fmt)
    out['총보수(%)'] = df['ter'].map(_fmt)
    out['배당률(%)'] = df['dividend_yield'].map(_fmt)
    out['키워드'] = df['keyword_bonus'].astype(int)
    out['전망가산'] = df['outlook_bonus'].map(lambda x: f"{x:+.1f}")
    out['최종 스코어'] = df['final_score'].map(lambda x: f"{x:.2f}")
    out['네이버금융'] = df['symbol'].map(
        lambda s: f"https://finance.naver.com/item/main.naver?code={s}"
    )
    return out


def render_sidebar() -> dict:
    """사이드바 컨트롤을 렌더링하고 사용자 설정값을 반환한다."""
    st.sidebar.header("⚙️ 분석 설정")

    st.sidebar.subheader("가중치 (성장성/안정성/배당)")
    w_growth = st.sidebar.slider("성장성 (3Y CAGR)", 0.0, 1.0, 0.4, 0.05)
    w_stability = st.sidebar.slider("안정성 (변동성+MDD)", 0.0, 1.0, 0.4, 0.05)
    w_dividend = st.sidebar.slider("배당", 0.0, 1.0, 0.2, 0.05)
    st.sidebar.caption(f"합 = {w_growth + w_stability + w_dividend:.2f} (자동 정규화)")

    st.sidebar.subheader("필터")
    exclude_pension = st.sidebar.checkbox(
        "연금계좌 매수 불가 종목 제외 (레버리지/인버스/선물/합성/2X 등)",
        value=True,
    )

    st.sidebar.subheader("키워드 가산점")
    apply_keyword_bonus = st.sidebar.checkbox(
        "2026년 주도 키워드 가산점 (HBM/AI/원전/방산 등) +5/매칭, 최대 +15",
        value=False,
        help="섹터 전망과 중복될 수 있어 기본값 OFF",
    )

    st.sidebar.subheader("📈 섹터별 3~4년 전망")
    apply_outlook = st.sidebar.checkbox(
        "섹터 전망 가중치 적용",
        value=True,
        help="각 섹터의 향후 3~4년 전망을 1(약세)~5(강세)로 입력하면 스코어에 반영",
    )
    outlook_weight = st.sidebar.slider(
        "섹터 전망 영향력",
        0, 30, 12, 1,
        help="(전망점수 - 3) × 영향력 만큼 점수에 가감. 0이면 전망 무력화.",
    )

    sector_outlook: dict[str, int] = {}
    with st.sidebar.expander("섹터별 전망 점수 조정", expanded=False):
        st.caption("1=매우 부정, 3=중립, 5=매우 긍정. 디폴트는 시장 컨센서스 기반.")
        for sector, default in DEFAULT_SECTOR_OUTLOOK.items():
            sector_outlook[sector] = st.slider(
                sector, 1, 5, default, 1, key=f"outlook_{sector}"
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
        'apply_keyword_bonus': apply_keyword_bonus,
        'apply_outlook': apply_outlook,
        'outlook_weight': outlook_weight,
        'sector_outlook': sector_outlook,
    }


def main():
    """Streamlit 앱 엔트리포인트."""
    st.set_page_config(
        page_title="한국 ETF 연금계좌 추천",
        page_icon="📊",
        layout="wide",
    )
    st.title("📊 한국 ETF 연금계좌 추천")
    st.caption(
        "KRX 전체 ETF를 전수 조사 → 3Y CAGR·MDD·섹터 전망 기반 스코어링. "
        "장기 보유에 적합한 후보를 위로 정렬합니다."
    )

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
    df['sector'] = df['name'].apply(classify_sector)

    if cfg['exclude_pension']:
        mask = ~df['name'].apply(is_excluded_for_pension)
        df = df[mask].reset_index(drop=True)

    # 성장성 지표가 둘 다 없으면 분석 불가
    df = df.dropna(subset=['return_1y', 'cagr_3y'], how='all').reset_index(drop=True)
    filtered_count = len(df)

    if df.empty:
        st.info("분석 가능한 ETF가 없습니다. 데이터 수집을 다시 시도해 주세요.")
        return

    scored = compute_scores(
        df,
        cfg['w_growth'], cfg['w_stability'], cfg['w_dividend'],
        cfg['apply_keyword_bonus'],
        cfg['apply_outlook'], cfg['sector_outlook'], cfg['outlook_weight'],
    )
    scored = scored.sort_values('final_score', ascending=False).reset_index(drop=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("전체 ETF 개수", total_count)
    col2.metric("분석 대상 (필터링 후)", filtered_count)
    col3.metric("섹터 수", scored['sector'].nunique())

    st.subheader("🏆 상위 10개 ETF")
    top10 = scored.head(10)
    fig = px.bar(
        top10,
        x='name',
        y='final_score',
        color='sector',
        hover_data=['cagr_3y', 'mdd', 'volatility', 'outlook_score'],
        labels={
            'name': '종목명',
            'final_score': '최종 스코어',
            'sector': '섹터',
            'cagr_3y': '3Y CAGR(%)',
            'mdd': 'MDD(%)',
            'volatility': '변동성(%)',
            'outlook_score': '섹터 전망',
        },
    )
    fig.update_layout(xaxis_tickangle=-30, height=520, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 섹터별 분포 (필터링 후)")
    sector_summary = (
        scored.groupby('sector')
        .agg(
            count=('symbol', 'count'),
            avg_cagr=('cagr_3y', 'mean'),
            avg_mdd=('mdd', 'mean'),
            avg_score=('final_score', 'mean'),
        )
        .round(2)
        .sort_values('avg_score', ascending=False)
        .reset_index()
    )
    sector_summary.columns = ['섹터', '종목 수', '평균 3Y CAGR(%)', '평균 MDD(%)', '평균 스코어']
    st.dataframe(sector_summary, use_container_width=True, hide_index=True)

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
**1) 정규화** — 모든 지표는 0~100 min-max 정규화 (NaN → 0).

**2) 기본 스코어**
```
score = 정규화 3Y CAGR · w_growth
      + ((100 - 정규화 변동성) + (100 - 정규화 MDD)) / 2 · w_stability
      + 정규화 배당률 · w_dividend
      - 정규화 총보수 · 0.2
```
- 3Y CAGR이 없으면 1Y 수익률로 폴백
- 안정성은 변동성과 MDD를 동시 반영 (큰 낙폭 = 페널티)

**3) 섹터 전망 가산점**
```
+ (전망점수 - 3) × outlook_weight
```
- 전망 5 → +(5-3)×weight, 전망 1 → -(2)×weight
- 사용자가 사이드바에서 섹터별 전망 점수(1~5) 직접 조정

**4) 키워드 가산점 (옵션)**
- 종목명에 'HBM/AI/SMR/방산' 등 키워드 매칭 시 +5/매칭, 최대 +15
- 섹터 전망과 중복 효과가 있어 기본값 OFF

**5) 연금계좌 필터** — 레버리지/인버스/선물/합성 종목 자동 제외

**중요**: 이 스코어는 매수 추천이 아니며, 본인 판단·책임 하에 활용하세요.
            """
        )


if __name__ == "__main__":
    main()
