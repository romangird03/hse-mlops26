import numpy as np
import pandas as pd
import streamlit as st

st.title("Сравнение прогнозов цены")
baseline_file = st.file_uploader("Базовая выборка (CSV)", type="csv")
new_file = st.file_uploader("Новая выборка (CSV)", type="csv")
if baseline_file is None or new_file is None:
    st.info("Загрузите два CSV с колонкой predicted_price")
    st.stop()
samples = {}
for label, file in [("Базовая", baseline_file), ("Новая", new_file)]:
    try:
        values = pd.to_numeric(pd.read_csv(file)["predicted_price"], errors="coerce")
    except (KeyError, pd.errors.ParserError, pd.errors.EmptyDataError):
        st.error(f"{label} выборка: нужен CSV с колонкой predicted_price")
        st.stop()

    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        st.error(f"{label} выборка: нет числовых прогнозов")
        st.stop()
    samples[label] = values

summary = pd.DataFrame({
    label: {"Объектов": len(values), "Среднее": values.mean(), "Медиана": values.median()}
    for label, values in samples.items()
}).T
st.dataframe(summary.round(2))
bins = np.histogram_bin_edges(pd.concat(samples.values()), bins=15)
distribution = pd.DataFrame({
    label: np.histogram(values, bins=bins)[0] / len(values) * 100
    for label, values in samples.items()
}, index=(bins[:-1] + bins[1:]) / 2)

st.subheader("Распределение прогнозов")
st.line_chart(distribution, x_label="Прогноз цены", y_label="Доля объектов")
st.subheader("Среднее и медиана")
st.bar_chart(summary[['Среднее', 'Медиана']], stack=False)
