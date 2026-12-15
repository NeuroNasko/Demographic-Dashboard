import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go

samp = pd.read_csv("sample-data.csv")

transposed = samp[samp["Age group"] != "Total"].set_index("Age group").T
transposed.index.name = "Year"

total = samp[samp["Age group"] == "Total"].set_index("Age group").T.reset_index()
total.columns = ["Year", "Population"]

pop_difference_total = total["Population"].iloc[5] - total["Population"].iloc[0]
pop_difference_percent = (total["Population"].iloc[5] - total["Population"].iloc[0]) / total["Population"].iloc[0]
young_difference_percent = (transposed["20-34"].iloc[5] - transposed["20-34"].iloc[0]) / transposed["20-34"].iloc[0]

# Population by age groups bar chart
linechart = px.line(
    transposed.reset_index(),
    x="Year",
    y=transposed.columns,
    markers=True,
    title="Population by Age Group (2020–2025)"
)

linechart.update_layout(
    xaxis_title="Year",
    yaxis_title="Population",
    legend_title="Age Group",
    hovermode="closest"
)

# Total population bar chart
barchart = px.bar(
    total,
    x="Year",
    y="Population",
    title="Total Population (2020–2025)",
    text_auto=True
)

barchart.update_layout(
    xaxis_title="Year",
    yaxis_title="Population",
    yaxis=dict(tickformat=","),
    yaxis_range=[6000000, 6600000],
    showlegend=False,
    hovermode=False
)

barchart.update_traces(marker_color='LightSkyBlue')

## Linear Regression
# 1. Prepare historical data
years = total["Year"].astype(int).values.reshape(-1, 1)
population = total["Population"].astype(float).values

# 2. Fit linear regression model
model = LinearRegression()
model.fit(years, population)

# 3. Generate projections (2026–2035)
future_years = np.arange(2026, 2032).reshape(-1, 1)
predictions = model.predict(future_years)

# 4. Create forecast DataFrame
forecast = pd.DataFrame({
    "Year": future_years.flatten(),
    "Projected population": predictions.round().astype(int)
})

# 6. Create visualization
pop_prognosis = go.Figure()

# Historical population
pop_prognosis.add_trace(go.Scatter(
    x=years.flatten(),
    y=population,
    mode="lines+markers",
    name="Historical population"
))

# Projected population
pop_prognosis.add_trace(go.Scatter(
    x=np.concatenate(([years[-1, 0]], future_years.flatten())),
    y=np.concatenate(([population[-1]], predictions)),
    mode="lines+markers",
    name="Population projection",
    line=dict(dash="dash")
))

# 7. Format chart
pop_prognosis.update_layout(
    title="Historical Population and Projection (2020–2035)",
    xaxis_title="Year",
    yaxis_title="Population",
    hovermode="x unified",
    legend_title="Data type"
)




# Page setup
st.set_page_config(
    page_title="Demographic Dashboard",
    layout="wide"
)

st.title("Demographic Dashboard")
st.caption("Population trends and projections | 2020–2032")

st.markdown("""
<style>
[data-testid="stMetric"] {
    text-align: right;
}
[data-testid="stMetricLabel"] {
    width: 100% !important;
    display: flex !important;
    justify-content: flex-end !important;
}

[data-testid="stMetricLabel"] div[data-testid="stMarkdownContainer"] {
    width: 100% !important;
    text-align: right !important;
}

[data-testid="stMetricLabel"] p {
    text-align: right !important;
    width: 100% !important;
}
</style>
""", unsafe_allow_html=True)


# Page layout
bigcol1, bigcol2 = st.columns(2)

with bigcol1:
    st.plotly_chart(barchart, width='stretch')
    
with bigcol2:
    col1, col2 = st.columns([1, 3], vertical_alignment="center")

    with col1:
        st.metric(label="Young adults population 20-25", value=young_difference_percent, format="percent")
        st.metric(label="Total population 20-25", value=pop_difference_total)
        st.metric(label="In percentage", value=pop_difference_percent, format="percent")
    with col2:
        st.plotly_chart(linechart, width='stretch')

st.divider()

st.plotly_chart(pop_prognosis, width='stretch')
