"""CSV Lens — run with python -m streamlit run app.py."""
import csv
import io
import random
import re

import pandas as pd

PERIODS = {"日別": "D", "週別": "W-SUN", "月別": "M"}


def sample(log=False):
    rng = random.Random(42)
    rows = []
    for day in pd.date_range("2026-04-01", periods=60):
        for _ in range(rng.randint(8, 18)):
            i = len(rows)
            fmt = ("%Y/%m/%d", "%Y-%m-%d", "%Y年%m月%d日")[i % 3]
            date = day.strftime(fmt)
            if log:
                date += f" {rng.randrange(24):02}:00:00"
                cat = rng.choice(["/search", "/cart", "/login", "/items"])
                value = str(3200 if i in (84, 333) else rng.randint(55, 240))
            else:
                cat = rng.choice(["食品", "雑貨", "書籍", "衣料"])
                value = f"¥{85000 if i in (84, 333) else rng.randint(500, 8900):,}"
            rows.append([date if i != 10 else "不明", cat if i % 99 else "",
                         value if i % 103 else ""])
    cols = ["timestamp", "path", "応答時間(ms)"] if log else ["取引日", "商品カテゴリ", "売上金額"]
    return pd.DataFrame(rows, columns=cols)


def read_csv(raw, sep):
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp932")
    try:
        rows = (row for row in csv.reader(io.StringIO(text), delimiter=sep, strict=True) if row)
        width = len(next(rows, []))
        if any(len(row) > width for row in rows):
            raise ValueError("ヘッダーより列数が多い行があります。")
    except csv.Error as exc:
        raise ValueError("引用符の対応を確認してください。") from exc
    data = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False,
                       index_col=False, on_bad_lines="error")
    if data.empty:
        raise ValueError("データ行がありません。")
    return data


def dates(s, dayfirst=False):
    t = (s.str.normalize("NFKC").str.strip().str.replace("[年月]", "-", regex=True)
         .str.replace("日", "", regex=False))
    # Preserve the calendar day written in the file, even for offset timestamps.
    iso = t.str.extract(r"^(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{8})(?=$|[T\s])", expand=False)
    other = t.str.extract(r"^(\d{1,2}[-/.]\d{1,2}[-/.]\d{4})(?=$|[T\s])", expand=False)
    fmt = "%d-%m-%Y" if dayfirst else "%m-%d-%Y"
    return pd.to_datetime(iso, format="mixed", errors="coerce").fillna(
        pd.to_datetime(other.str.replace(r"[/.]", "-", regex=True), format=fmt, errors="coerce"))


def numbers(s):
    t = s.str.normalize("NFKC").str.strip().str.replace(r"^[¥￥$€]\s*|\s*円$", "", regex=True)
    valid = t.str.fullmatch(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")
    return pd.to_numeric(t.where(valid).str.replace(",", "", regex=False),
                         errors="coerce").astype(float).replace([float("inf"), -float("inf")], float("nan"))


def guess(df):
    head = df.head(200)
    def pick(pattern, check, skip):
        options = [c for c in head if c not in skip]
        return next((c for c in options if re.search(pattern, c, re.I)),
                    None) or next((c for c in options if check(head[c])), None)

    d = pick("日付|日時|取引日|年月日|date|timestamp|created_at|^time$",
             lambda s: dates(s).notna().mean() > .6, [])
    v = pick("金額|売上|数量|応答時間|amount|sales|revenue|duration|latency|price|value",
             lambda s: numbers(s).notna().mean() > .75,
             [d] + [c for c in head if re.search(r"id$|コード|番号|^status", c, re.I)])
    c = pick("カテゴリ|分類|店舗|商品|部門|種別|category|product|store|path|level|event|status",
             lambda s: s.nunique() <= 30 and numbers(s).isna().mean() > .5, [d, v])
    return d, c, v


def outliers(s):
    clean = s.dropna()
    if len(clean) < 4:
        return pd.Series(False, index=s.index), "有効値が4件未満のため判定を保留"
    q1, q3 = clean.quantile([.25, .75])
    margin = 1.5 * (q3 - q1)
    lo, hi = q1 - margin, q3 + margin
    return (s < lo) | (s > hi), f"判定範囲の目安 {lo:,.3f} ～ {hi:,.3f}（範囲外が候補）"


def summarize(frame, keys):
    groups = frame.groupby(keys, sort=True, dropna=False)["値"]
    return pd.concat([groups.size(), groups.count(), groups.sum(min_count=1),
                      groups.mean()], axis=1, keys=["行数", "有効件数", "合計", "平均"]).reset_index()


def analyze(df, d, c, v, period, dayfirst=False):
    df_clean = pd.DataFrame({"データ番号": range(1, len(df) + 1)})
    df_clean["期間"] = "全期間"
    if d:
        df_clean["日付"] = dates(df[d], dayfirst)
        df_clean["期間"] = df_clean["日付"].dt.to_period(PERIODS[period]).dt.start_time.dt.strftime("%Y-%m-%d").fillna("日付不明")
    df_clean["カテゴリ"] = df[c].str.strip().replace("", "未分類") if c else "全体"
    df_clean["値"] = numbers(df[v]) if v else 1
    table = summarize(df_clean, ["期間", "カテゴリ"])
    cats = summarize(df_clean, ["カテゴリ"])
    timeline = summarize(df_clean[df_clean["期間"] != "日付不明"], ["期間"])
    if v:
        flags, rule = outliers(df_clean["値"])
        suspects = df_clean.loc[flags].copy()
        unit = "明細"
    elif d:
        flags, rule = outliers(timeline["行数"])
        suspects = timeline.loc[flags, ["期間", "行数"]]
        unit = "期間別件数"
    else:
        flags, rule = outliers(cats["行数"])
        suspects = cats.loc[flags, ["カテゴリ", "行数"]]
        unit = "カテゴリ別件数"
    return df_clean, table, cats, timeline, suspects, f"{unit} ｜ {rule}"


def csv_bytes(df):
    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "string"]):
        safe[col] = safe[col].map(lambda z: "'" + z if isinstance(z, str) and
                                  re.match(r"^\s*[=+@-]", z) else z)
    return safe.to_csv(index=False).encode("utf-8-sig")


def fmt(n):
    return "算出不可" if pd.isna(n) else f"{n:,.4f}".rstrip("0").rstrip(".")


def main():
    import plotly.express as px
    import streamlit as st

    st.set_page_config(page_title="CSV Lens", page_icon="📊", layout="wide")
    st.title("CSV Lens")
    st.caption("業務データ集計 ｜ 売上の推移やログの偏りを、CSVから確認")
    side = st.sidebar
    side.header("1　データを選ぶ")
    upload = side.file_uploader("CSVをアップロード（10 MBまで）", type=["csv", "tsv"])
    kind = side.radio("サンプルの種類", ["売上", "アクセスログ"], horizontal=True)
    demo = sample(kind == "アクセスログ")
    if side.button("サンプルCSVを生成して表示", use_container_width=True):
        st.session_state.demo = kind
    side.download_button("サンプルCSVを保存", csv_bytes(demo), "sample.csv", "text/csv")
    if upload:
        if side.button("アップロードしたCSVに戻る"):
            st.session_state.pop("demo", None)
        if st.session_state.get("last") != upload.file_id:
            st.session_state.last = upload.file_id
            st.session_state.pop("demo", None)
    else:
        st.session_state.pop("last", None)
    if upload and "demo" not in st.session_state:
        if upload.size > 10_000_000:
            st.error("10 MB以下に分割してから読み込んでください。")
            return
        sep = side.selectbox("区切り文字", [",", ";", "タブ"], index=int(upload.name.lower().endswith(".tsv")) * 2)
        try:
            df = read_csv(upload.getvalue(), "\t" if sep == "タブ" else sep)
        except (ValueError, UnicodeError, pd.errors.ParserError) as err:
            st.error("CSVを読み込めません。文字コード・区切り・列数を確認してください。")
            st.text(str(err)[:160])
            return
        label = upload.name
        key = upload.file_id + sep
    else:
        active = st.session_state.get("demo", "売上")
        df = demo if active == kind else sample(active == "アクセスログ")
        label = key = "サンプル ｜ " + active
    df = df.fillna("")
    st.text(f"{label}　·　{len(df):,} 行 × {len(df.columns)} 列")
    with st.expander("元データの先頭10行"):
        st.dataframe(df.head(10), hide_index=True, use_container_width=True)
    side.header("2　列を確認")
    guesses = guess(df)
    options = [None, *df.columns]
    def choose(i, title, empty):
        return side.selectbox(title, options, index=options.index(guesses[i]),
                              format_func=lambda z: empty if z is None else z, key=f"{key}-{i}")
    d = choose(0, "日付", "なし（期間をまとめる）")
    c = choose(1, "カテゴリ", "なし（全体）")
    v = choose(2, "数値", "なし（件数を集計）")
    chosen = [z for z in [d, c, v] if z]
    if not chosen or len(set(chosen)) != len(chosen):
        st.warning("左のメニューで列を1つ以上選び、同じ列の重複指定を解消してください。")
        return
    period = side.radio("集計単位", list(PERIODS), horizontal=True, disabled=not d)
    dayfirst = side.checkbox("年が末尾の日付を日/月/年で読む", disabled=not d)
    metric = side.radio("グラフの指標", ["合計", "平均", "行数"] if v else ["行数"],
                        index=int(bool(v and re.search("応答|duration|latency", v, re.I))), horizontal=True)
    df_clean, table, cats, timeline, suspects, rule = analyze(df, d, c, v, period, dayfirst)
    if not v:
        for t in (table, cats, timeline):
            t.drop(columns=["有効件数", "合計", "平均"], inplace=True)
    missing = df_clean["値"].isna().sum()
    undated = (df_clean["期間"] == "日付不明").sum()
    blank = int(df[c].str.strip().eq("").sum()) if c else 0
    score = {"合計": df_clean["値"].sum(min_count=1), "平均": df_clean["値"].mean(), "行数": len(df_clean)}[metric]
    title = f"{v}の{metric}" if v and metric != "行数" else "行数"
    cards = st.columns(4)
    for card, name, val in zip(cards, [title, "カテゴリ数", "日付不明", "外れ値候補"],
                               [score, len(cats), undated, len(suspects)]):
        card.metric(name, fmt(val), border=True)
    note = f"数値の欠損・変換不可 {missing} 件 ／ 空欄カテゴリ {blank} 件 ／ 日付不明 {undated} 件"
    st.caption(note)
    if undated:
        st.warning("日付不明の行は時系列から除外し、全体・カテゴリ別・集計CSVには含めています。")
    if missing:
        st.info("欠損した数値は合計・平均と外れ値判定から除外します。行数には含みます。")
    ranked = cats.dropna(subset=[metric]).sort_values(metric, ascending=False)
    best = "算出不可" if ranked.empty else f"{ranked.iloc[0]['カテゴリ']}（{fmt(ranked.iloc[0][metric])}）"
    valid = timeline.dropna(subset=[metric])
    peak = "対象なし"
    if d and not valid.empty:
        row = valid.loc[valid[metric].idxmax()]
        peak = f"{row['期間']} 開始（{fmt(row[metric])}）"
    report = [
        "CSV Lens ｜ 集計レポート", label,
        f"日付列 {d or 'なし'} ／ カテゴリ列 {c or 'なし'} ／ 数値列 {v or 'なし'}",
        (period + "（期間開始日で表示、週は月曜始まり）" if d else "全期間"),
        f"入力 {len(df)} 行 ／ {title} {fmt(score)} ／ カテゴリ数 {len(cats)}",
        f"最大カテゴリ　{best}", f"最大期間　{peak}", note,
        "空欄カテゴリは未分類。日付不明は時系列のみ除外。数値の欠損は合計・平均から除外。",
        f"外れ値候補 {len(suspects)} 件（削除なし）", rule,
        "判定方法　四分位範囲の1.5倍を第1・第3四分位点の外側に取る。",
    ]
    if v:
        report.insert(5, f"有効数値 {len(df_clean)-missing} 件 ／ 合計 {fmt(df_clean['値'].sum(min_count=1))} ／ 平均 {fmt(df_clean['値'].mean())}")
    a, b = st.columns(2)
    a.download_button("集計CSVを保存", csv_bytes(table), "summary.csv", "text/csv", type="primary")
    b.download_button("要約レポートを保存", "\n".join(report).encode("utf-8-sig"), "report.txt", "text/plain")
    charts, alerts, data = st.tabs(["集計グラフ", f"外れ値候補（{len(suspects)}）", "集計表・要約"])
    with charts:
        left, right = st.columns([3, 2]) if d else (None, st.container())
        if d:
            left.subheader(f"{period}の推移 ｜ {title}")
            if valid.empty:
                left.info("日付と指標の列設定を確認してください。")
            else:
                fig = px.line(timeline, x="期間", y=metric, markers=len(timeline) <= 90,
                              color_discrete_sequence=["#087F83"])
                fig.update_layout(height=360, margin=dict(t=16, b=24))
                left.plotly_chart(fig, use_container_width=True)
                left.caption("最大　" + peak + "　｜　記録のある期間のみ表示")
        right.subheader("カテゴリ別 ｜ 上位10件")
        if not ranked.empty:
            bar = px.bar(ranked.head(10).iloc[::-1], y="カテゴリ", x=metric,
                         orientation="h", color_discrete_sequence=["#4263B9"])
            bar.update_yaxes(type="category", title=None)
            bar.update_layout(height=360, margin=dict(t=16, b=24))
            right.plotly_chart(bar, use_container_width=True)
            right.text("最大　" + best)
        else:
            right.info("有効な数値がありません。数値列を変更してください。")
    with alerts:
        st.write(rule)
        st.caption("IQR法による確認候補です。集計には残しています。データ番号はヘッダーを除き1から数えます。")
        st.dataframe(suspects, hide_index=True, use_container_width=True)
        if len(suspects):
            st.download_button("候補CSVを保存", csv_bytes(suspects), "review.csv", "text/csv")
    with data:
        st.text("\n".join(report))
        st.dataframe(table, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
