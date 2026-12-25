"""
Factory-to-Customer Shipping Route Efficiency Dashboard
Nassau Candy Distributor
Run:  streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Nassau Candy - Route Efficiency", page_icon="🍬", layout="wide")

DATA_FILE = "Nassau_Candy_Distributor.csv"

# ----------------------------------------------------------------------------
# Reference data (from the project brief)
# ----------------------------------------------------------------------------
FACTORY_COORDS = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107),
}

PRODUCT_FACTORY = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Kazookles": "The Other Factory",
}

US_STATE_ABBR = {
    "Alabama": "AL", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL",
    "Georgia": "GA", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
    "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN",
    "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "Alaska": "AK", "Hawaii": "HI",
}


# ----------------------------------------------------------------------------
# Data loading & cleaning
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and cleaning data...")
def load_and_clean(source):
    raw = pd.read_csv(source)
    log = {"raw_rows": len(raw)}

    df = raw.copy()
    df.columns = [c.strip() for c in df.columns]

    # 1. Validate date formats (file uses DD-MM-YYYY)
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y", errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y", errors="coerce")
    bad_dates = df["Order Date"].isna() | df["Ship Date"].isna()
    log["invalid_dates"] = int(bad_dates.sum())
    df = df[~bad_dates]

    # 2. Standardize text / geographic fields
    for c in ["State/Province", "City", "Region", "Ship Mode", "Country/Region", "Product Name", "Division"]:
        df[c] = df[c].astype(str).str.strip()
    df["State/Province"] = df["State/Province"].str.title().str.replace(" Of ", " of ", regex=False)
    df["Postal Code"] = df["Postal Code"].astype(str).str.strip()

    # 3. Lead time (days) and removal of invalid / negative values
    df["Lead Time"] = (df["Ship Date"] - df["Order Date"]).dt.days
    bad_lt = df["Lead Time"] < 0
    log["negative_lead_time"] = int(bad_lt.sum())
    df = df[~bad_lt]

    # 4. Missing shipment records
    before = len(df)
    df = df.dropna(subset=["Ship Mode", "State/Province", "Product Name"])
    log["missing_records"] = before - len(df)

    # 5. Duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["Row ID"])
    log["duplicates"] = before - len(df)

    # 6. Map product -> factory, build routes
    df["Factory"] = df["Product Name"].map(PRODUCT_FACTORY)
    log["unmapped_products"] = int(df["Factory"].isna().sum())
    df = df.dropna(subset=["Factory"])
    df["Route (State)"] = df["Factory"] + " → " + df["State/Province"]
    df["Route (Region)"] = df["Factory"] + " → " + df["Region"]
    df["Unit Cost"] = df["Cost"] / df["Units"].replace(0, np.nan)

    log["clean_rows"] = len(df)
    return df.reset_index(drop=True), log


def aggregate_routes(d, route_col, threshold):
    """Route-level KPIs."""
    g = d.groupby(route_col)
    out = g.agg(
        Factory=("Factory", "first"),
        Shipments=("Row ID", "count"),
        Avg_Lead_Time=("Lead Time", "mean"),
        Median_Lead_Time=("Lead Time", "median"),
        Lead_Time_Std=("Lead Time", "std"),
        Delay_Frequency=("Lead Time", lambda s: (s > threshold).mean() * 100),
    ).reset_index()
    out["Lead_Time_Std"] = out["Lead_Time_Std"].fillna(0)
    lo, hi = out["Avg_Lead_Time"].min(), out["Avg_Lead_Time"].max()
    # Route Efficiency Score: min-max normalised lead-time performance (100 = fastest route)
    out["Efficiency_Score"] = 100.0 if hi == lo else (hi - out["Avg_Lead_Time"]) / (hi - lo) * 100
    return out


# ----------------------------------------------------------------------------
# Load data (default file next to app, otherwise upload)
# ----------------------------------------------------------------------------
st.sidebar.title("🍬 Nassau Candy")
source = None
if os.path.exists(DATA_FILE):
    source = DATA_FILE
uploaded = st.sidebar.file_uploader("Upload dataset (CSV)", type="csv")
if uploaded is not None:
    source = uploaded
if source is None:
    st.title("Factory-to-Customer Shipping Route Efficiency")
    st.info(f"Place `{DATA_FILE}` next to app.py, or upload the CSV in the sidebar.")
    st.stop()

df_all, clean_log = load_and_clean(source)

# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
st.sidebar.header("Filters")
dmin, dmax = df_all["Order Date"].min().date(), df_all["Order Date"].max().date()
date_range = st.sidebar.date_input("Order date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(date_range, tuple) and len(date_range) == 2:
    d_start, d_end = date_range
else:
    d_start, d_end = dmin, dmax

regions = sorted(df_all["Region"].unique())
sel_regions = st.sidebar.multiselect("Region", regions, default=regions)

states_avail = sorted(df_all[df_all["Region"].isin(sel_regions)]["State/Province"].unique())
sel_states = st.sidebar.multiselect("State / Province (empty = all)", states_avail)

modes = sorted(df_all["Ship Mode"].unique())
sel_modes = st.sidebar.multiselect("Ship mode", modes, default=modes)

factories = list(FACTORY_COORDS)
sel_factories = st.sidebar.multiselect("Factory", factories, default=factories)

lt_lo, lt_hi = int(df_all["Lead Time"].min()), int(df_all["Lead Time"].max())
default_thr = int(df_all["Lead Time"].quantile(0.75))
threshold = st.sidebar.slider(
    "Lead-time threshold (days) — shipments above = delayed",
    lt_lo, lt_hi, default_thr,
    help="Default is the 75th percentile of all lead times in the dataset.",
)
min_orders = st.sidebar.slider("Minimum orders per route", 1, 50, 5,
                               help="Hides tiny routes so rankings are not driven by 1–2 orders.")

mask = (
    (df_all["Order Date"].dt.date >= d_start) & (df_all["Order Date"].dt.date <= d_end)
    & df_all["Region"].isin(sel_regions)
    & df_all["Ship Mode"].isin(sel_modes)
    & df_all["Factory"].isin(sel_factories)
)
if sel_states:
    mask &= df_all["State/Province"].isin(sel_states)
df = df_all[mask]

# ----------------------------------------------------------------------------
# Header + data-quality notes
# ----------------------------------------------------------------------------
st.title("Factory-to-Customer Shipping Route Efficiency")
st.caption("Nassau Candy Distributor · Lead Time = Ship Date − Order Date (days)")

if df.empty:
    st.warning("No data for the selected filters.")
    st.stop()

if df_all["Lead Time"].median() > 60:
    st.warning(
        f"**Data-quality note:** lead times in this file are extremely long "
        f"(median {df_all['Lead Time'].median():,.0f} days, min {lt_lo:,}). Ship dates fall in "
        f"{df_all['Ship Date'].min().year}–{df_all['Ship Date'].max().year} while orders are from "
        f"{df_all['Order Date'].min().year}–{df_all['Order Date'].max().year}, and Ship Mode barely changes lead time. "
        "Values are used exactly as given, so compare routes **relative to each other** rather than as real "
        "delivery times, and confirm the date columns with your mentor/data owner."
    )

with st.expander("Data cleaning summary"):
    c = clean_log
    st.write(
        f"Raw rows: **{c['raw_rows']:,}** → clean rows: **{c['clean_rows']:,}**  \n"
        f"Invalid dates removed: {c['invalid_dates']} · Negative lead times removed: {c['negative_lead_time']} · "
        f"Missing records removed: {c['missing_records']} · Duplicate rows removed: {c['duplicates']} · "
        f"Products not mapped to a factory: {c['unmapped_products']}"
    )

# ----------------------------------------------------------------------------
# KPI row
# ----------------------------------------------------------------------------
routes_state = aggregate_routes(df, "Route (State)", threshold)
routes_state_f = routes_state[routes_state["Shipments"] >= min_orders]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total shipments", f"{len(df):,}")
k2.metric("Avg lead time", f"{df['Lead Time'].mean():,.1f} d")
k3.metric("Active routes", f"{len(routes_state):,}")
k4.metric("Delay frequency", f"{(df['Lead Time'] > threshold).mean() * 100:.1f}%")
if not routes_state_f.empty:
    best = routes_state_f.sort_values("Avg_Lead_Time").iloc[0]
    k5.metric("Fastest route", best["Route (State)"], f"{best['Avg_Lead_Time']:,.1f} d", delta_color="off")
else:
    k5.metric("Fastest route", "n/a")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🏁 Route Efficiency Overview", "🗺️ Geographic Shipping Map", "🚚 Ship Mode Comparison", "🔍 Route Drill-Down"]
)

# ----------------------------------------------------------------------------
# Tab 1: Route efficiency overview
# ----------------------------------------------------------------------------
with tab1:
    level = st.radio("Route level", ["Factory → State", "Factory → Region"], horizontal=True)
    if level == "Factory → State":
        rt, col = routes_state_f, "Route (State)"
    else:
        rt = aggregate_routes(df, "Route (Region)", threshold)
        rt = rt[rt["Shipments"] >= min_orders]
        col = "Route (Region)"

    if rt.empty:
        st.info("No routes meet the minimum-orders filter. Lower it in the sidebar.")
    else:
        rt = rt.sort_values("Avg_Lead_Time").reset_index(drop=True)
        rt.insert(0, "Rank", rt.index + 1)
        show = rt.rename(columns={
            col: "Route", "Avg_Lead_Time": "Avg Lead Time (d)", "Median_Lead_Time": "Median (d)",
            "Lead_Time_Std": "Std Dev (d)", "Delay_Frequency": "Delay Freq (%)", "Efficiency_Score": "Efficiency Score",
        })
        show = show[["Rank", "Route", "Shipments", "Avg Lead Time (d)", "Median (d)", "Std Dev (d)",
                     "Delay Freq (%)", "Efficiency Score"]]

        n = min(10, len(show))
        cL, cR = st.columns(2)
        with cL:
            st.subheader(f"Top {n} most efficient routes")
            top = show.head(n)
            st.dataframe(top.round(1), hide_index=True, width="stretch")
        with cR:
            st.subheader(f"Bottom {n} least efficient routes")
            bot = show.tail(n).iloc[::-1]
            st.dataframe(bot.round(1), hide_index=True, width="stretch")

        st.subheader("Average lead time by route")
        n_plot = st.slider("Routes to chart (fastest & slowest)", 5, min(40, len(show)), min(20, len(show)))
        half = n_plot // 2
        plot_df = pd.concat([show.head(half), show.tail(n_plot - half)]).drop_duplicates("Route")
        fig = px.bar(plot_df.sort_values("Avg Lead Time (d)"), x="Avg Lead Time (d)", y="Route", orientation="h",
                     color="Efficiency Score", color_continuous_scale="RdYlGn", hover_data=["Shipments", "Delay Freq (%)"])
        fig.update_layout(height=max(400, 22 * len(plot_df)), yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

        with st.expander("Full route leaderboard"):
            st.dataframe(show.round(1), hide_index=True, width="stretch")
            st.download_button("Download leaderboard (CSV)", show.to_csv(index=False), "route_leaderboard.csv")

    st.subheader("Factory performance")
    fac = df.groupby("Factory").agg(
        Shipments=("Row ID", "count"), Avg_Lead_Time=("Lead Time", "mean"),
        Delay_Freq=("Lead Time", lambda s: (s > threshold).mean() * 100),
    ).reset_index()
    st.dataframe(fac.round(1), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------
# Tab 2: Geographic map
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("US shipping efficiency heatmap")
    us = df[df["Country/Region"] == "United States"]
    st_agg = us.groupby("State/Province").agg(
        Shipments=("Row ID", "count"), Avg_Lead_Time=("Lead Time", "mean"),
        Delay_Freq=("Lead Time", lambda s: (s > threshold).mean() * 100),
    ).reset_index()
    st_agg["Code"] = st_agg["State/Province"].map(US_STATE_ABBR)
    st_agg = st_agg.dropna(subset=["Code"])

    metric = st.selectbox("Colour by", ["Avg_Lead_Time", "Delay_Freq", "Shipments"])
    fig = px.choropleth(st_agg, locations="Code", locationmode="USA-states", color=metric, scope="usa",
                        hover_name="State/Province", hover_data=["Shipments", "Avg_Lead_Time", "Delay_Freq"],
                        color_continuous_scale="RdYlGn_r" if metric != "Shipments" else "Blues")
    fac_pts = pd.DataFrame([{"Factory": k, "lat": v[0], "lon": v[1]} for k, v in FACTORY_COORDS.items()
                            if k in sel_factories])
    fig.add_trace(go.Scattergeo(lat=fac_pts["lat"], lon=fac_pts["lon"], text=fac_pts["Factory"], mode="markers+text",
                                textposition="top center", marker=dict(size=11, color="black", symbol="star"),
                                name="Factories", locationmode=None))
    fig.update_layout(height=550, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Regional bottleneck visualisation")
    if len(st_agg) >= 4:
        vol_med, lt_med = st_agg["Shipments"].median(), st_agg["Avg_Lead_Time"].median()
        st_agg["Bottleneck"] = np.where(
            (st_agg["Shipments"] >= vol_med) & (st_agg["Avg_Lead_Time"] >= lt_med), "High volume + slow",
            np.where(st_agg["Avg_Lead_Time"] >= lt_med, "Slow", "OK"))
        fig2 = px.scatter(st_agg, x="Shipments", y="Avg_Lead_Time", color="Bottleneck", text="Code",
                          hover_name="State/Province", size="Shipments",
                          color_discrete_map={"High volume + slow": "#d62728", "Slow": "#ff9f1c", "OK": "#2ca02c"})
        fig2.add_hline(y=lt_med, line_dash="dot")
        fig2.add_vline(x=vol_med, line_dash="dot")
        fig2.update_traces(textposition="top center")
        st.plotly_chart(fig2, width="stretch")
        bn = st_agg[st_agg["Bottleneck"] == "High volume + slow"].sort_values("Avg_Lead_Time", ascending=False)
        st.markdown("**Congestion-prone states** (above-median volume *and* above-median lead time):")
        st.dataframe(bn[["State/Province", "Shipments", "Avg_Lead_Time", "Delay_Freq"]].round(1),
                     hide_index=True, width="stretch")

    reg = df.groupby("Region").agg(Shipments=("Row ID", "count"), Avg_Lead_Time=("Lead Time", "mean"),
                                   Delay_Freq=("Lead Time", lambda s: (s > threshold).mean() * 100)).reset_index()
    st.markdown("**By region**")
    st.dataframe(reg.round(1), hide_index=True, width="stretch")

    ca = df[df["Country/Region"] == "Canada"]
    if not ca.empty:
        st.caption(f"{len(ca)} Canadian shipments are included in all tables but not drawn on the US map.")

# ----------------------------------------------------------------------------
# Tab 3: Ship mode comparison
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Lead time by shipping method")
    order = ["Same Day", "First Class", "Second Class", "Standard Class"]
    sm = df.groupby("Ship Mode").agg(
        Shipments=("Row ID", "count"), Avg_Lead_Time=("Lead Time", "mean"), Median_Lead_Time=("Lead Time", "median"),
        Std=("Lead Time", "std"), Delay_Freq=("Lead Time", lambda s: (s > threshold).mean() * 100),
        Avg_Sales=("Sales", "mean"), Avg_Cost=("Cost", "mean"), Avg_Gross_Profit=("Gross Profit", "mean"),
    ).reset_index()
    sm["Ship Mode"] = pd.Categorical(sm["Ship Mode"], [m for m in order if m in sm["Ship Mode"].values])
    sm = sm.sort_values("Ship Mode")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.bar(sm, x="Ship Mode", y="Avg_Lead_Time", color="Ship Mode", text_auto=".0f",
                               title="Average lead time"), width="stretch")
    with c2:
        st.plotly_chart(px.box(df, x="Ship Mode", y="Lead Time", color="Ship Mode",
                               category_orders={"Ship Mode": order}, title="Lead-time distribution"),
                        width="stretch")

    st.subheader("Cost–time tradeoff (descriptive)")
    st.dataframe(sm.round(2), hide_index=True, width="stretch")
    fig = px.scatter(sm, x="Avg_Lead_Time", y="Avg_Cost", size="Shipments", color="Ship Mode",
                     text="Ship Mode", title="Avg order cost vs avg lead time (bubble = shipments)")
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Standard vs Expedited")
    exp_modes = ["Same Day", "First Class"]
    s_lt = df[df["Ship Mode"] == "Standard Class"]["Lead Time"].mean()
    e_lt = df[df["Ship Mode"].isin(exp_modes)]["Lead Time"].mean()
    if not (np.isnan(s_lt) or np.isnan(e_lt)):
        st.write(f"Standard Class avg: **{s_lt:,.1f} d** · Expedited (Same Day + First Class) avg: **{e_lt:,.1f} d** "
                 f"· difference: **{s_lt - e_lt:+,.1f} d** (positive = expedited is faster).")

# ----------------------------------------------------------------------------
# Tab 4: Drill-down
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Route drill-down")
    c1, c2 = st.columns(2)
    fac_sel = c1.selectbox("Factory", sorted(df["Factory"].unique()))
    sub = df[df["Factory"] == fac_sel]

    st.markdown(f"**State-level performance for {fac_sel}**")
    stl = sub.groupby("State/Province").agg(
        Shipments=("Row ID", "count"), Avg_Lead_Time=("Lead Time", "mean"), Std=("Lead Time", "std"),
        Delay_Freq=("Lead Time", lambda s: (s > threshold).mean() * 100)).reset_index()
    stl = stl.sort_values("Avg_Lead_Time")
    st.plotly_chart(px.bar(stl, x="State/Province", y="Avg_Lead_Time", color="Delay_Freq",
                           color_continuous_scale="RdYlGn_r", hover_data=["Shipments"]), width="stretch")
    st.dataframe(stl.round(1), hide_index=True, width="stretch")

    state_sel = c2.selectbox("State / Province (order-level view)", sorted(sub["State/Province"].unique()))
    orders = sub[sub["State/Province"] == state_sel].sort_values("Order Date")
    st.markdown(f"**Order-level shipment timeline: {fac_sel} → {state_sel}** ({len(orders)} orders)")
    cap = orders.head(60)
    if len(orders) > 60:
        st.caption("Timeline shows the first 60 orders by date; the table below lists all.")
    tl = cap.assign(Order=cap["Order ID"] + " | " + cap["Product Name"])
    fig = px.timeline(tl, x_start="Order Date", x_end="Ship Date", y="Order", color="Ship Mode",
                      hover_data=["Lead Time", "City"])
    fig.update_yaxes(autorange="reversed", showticklabels=False)
    fig.update_layout(height=max(350, 14 * len(tl) + 120))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(orders[["Order ID", "Order Date", "Ship Date", "Lead Time", "Ship Mode", "City",
                         "Product Name", "Units", "Sales"]], hide_index=True, width="stretch")
