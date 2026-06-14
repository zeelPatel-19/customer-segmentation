import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Buyer Segmentation Dashboard", layout="wide", page_icon="✨")

# ---------- GENERATE SYNTHETIC DATA ----------
@st.cache_data
def generate_data():
    np.random.seed(42)
    n_samples = 500
    
    countries = np.random.choice(['USA', 'Mexico', 'UK', 'Germany', 'France', 'Spain', 'Italy', 'UAE'], n_samples)
    regions = np.random.choice(['North', 'South', 'East', 'West', 'Central', 'Northeast', 'Northwest'], n_samples)
    acquisition_purposes = np.random.choice(['Investment', 'Primary Residence', 'Vacation', 'Commercial', 'Rental'], n_samples)
    client_types = np.random.choice(['Individual', 'Corporate', 'Investment Fund', 'Family Office', 'Trust'], n_samples)
    clusters = np.random.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.25, 0.25, 0.2])
    
    avg_price = np.zeros(n_samples)
    num_properties = np.zeros(n_samples)
    satisfaction_score = np.zeros(n_samples)
    loan_binary = np.zeros(n_samples)
    age = np.zeros(n_samples)
    is_international = np.zeros(n_samples)
    
    for i, cluster in enumerate(clusters):
        if cluster == 0:
            avg_price[i] = np.random.normal(250000, 80000)
            num_properties[i] = np.random.choice([1, 2], p=[0.7, 0.3])
            satisfaction_score[i] = np.random.normal(3.8, 0.5)
            loan_binary[i] = np.random.choice([0, 1], p=[0.3, 0.7])
            age[i] = np.random.normal(32, 8)
            is_international[i] = np.random.choice([0, 1], p=[0.7, 0.3])
        elif cluster == 1:
            avg_price[i] = np.random.normal(650000, 200000)
            num_properties[i] = np.random.choice([2, 3, 4], p=[0.4, 0.4, 0.2])
            satisfaction_score[i] = np.random.normal(4.2, 0.6)
            loan_binary[i] = np.random.choice([0, 1], p=[0.4, 0.6])
            age[i] = np.random.normal(45, 12)
            is_international[i] = np.random.choice([0, 1], p=[0.4, 0.6])
        elif cluster == 2:
            avg_price[i] = np.random.normal(850000, 300000)
            num_properties[i] = np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2])
            satisfaction_score[i] = np.random.normal(4.0, 0.7)
            loan_binary[i] = np.random.choice([0, 1], p=[0.5, 0.5])
            age[i] = np.random.normal(50, 10)
            is_international[i] = np.random.choice([0, 1], p=[0.5, 0.5])
        else:
            avg_price[i] = np.random.normal(1500000, 500000)
            num_properties[i] = np.random.choice([3, 4, 5, 6], p=[0.3, 0.3, 0.25, 0.15])
            satisfaction_score[i] = np.random.normal(4.5, 0.5)
            loan_binary[i] = np.random.choice([0, 1], p=[0.7, 0.3])
            age[i] = np.random.normal(55, 12)
            is_international[i] = np.random.choice([0, 1], p=[0.3, 0.7])
    
    df = pd.DataFrame({
        'client_id': [f'CLI{i:04d}' for i in range(n_samples)],
        'country': countries,
        'region': regions,
        'acquisition_purpose': acquisition_purposes,
        'client_type': client_types,
        'cluster': clusters,
        'avg_price': np.abs(avg_price),
        'num_properties': num_properties.astype(int),
        'satisfaction_score': np.clip(satisfaction_score, 1, 5),
        'loan_binary': loan_binary.astype(int),
        'age': np.clip(age, 18, 80).astype(int),
        'is_international': is_international.astype(int),
        'total_spent': np.abs(avg_price) * num_properties
    })
    
    cluster_names = {0: "First‑Time Buyers", 1: "Global Investors", 2: "Corporate Buyers", 3: "Luxury Investors"}
    df['segment'] = df['cluster'].map(cluster_names)
    return df

df = generate_data()

# ---------- CUSTOM CSS WITH UNIQUE BUTTON DESIGNS ----------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800&family=Poppins:wght@300;400;500;600;700&display=swap');
    
    .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    
    /* Animated gradient background */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-size: 200% 200%;
        animation: smoothGradientShift 8s ease infinite;
    }
    
    @keyframes smoothGradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.95), rgba(118, 75, 162, 0.95), rgba(240, 147, 251, 0.95));
        background-size: 200% 200%;
        animation: sidebarGradientShift 8s ease infinite;
        border-radius: 0 20px 20px 0;
        border-right: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    @keyframes sidebarGradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Sidebar header */
    .sidebar-header {
        text-align: center;
        margin-bottom: 2rem;
        padding: 1.5rem 1rem;
        background: rgba(255, 255, 255, 0.15);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.25);
    }
    
    .sidebar-header h2 {
        font-family: 'Orbitron', monospace;
        font-size: 1.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #fff, #feca57);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    
    /* Filter cards */
    .filter-card {
        background: rgba(255, 255, 255, 0.12);
        border-radius: 15px;
        padding: 0.5rem 0;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .filter-title {
        color: #feca57;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 1px;
        padding: 0 1rem;
        margin-bottom: 0.5rem;
    }
    
    /* ========== REDESIGNED UNIQUE BUTTONS ========== */
    /* Modern chip-style buttons for filters */
    .stButton > button {
        background: rgba(255, 255, 255, 0.12) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        border-radius: 30px !important;
        color: white !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
        padding: 6px 12px !important;
        transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
        cursor: pointer !important;
        width: 100% !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }
    
    /* Hover effect - lift and glow */
    .stButton > button:hover {
        background: rgba(255, 255, 255, 0.25) !important;
        transform: translateY(-2px) !important;
        border-color: #feca57 !important;
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2), 0 0 8px rgba(254, 202, 87, 0.4) !important;
    }
    
    /* Active/Selected state - gold gradient */
    .stButton > button:active {
        transform: translateY(1px) !important;
    }
    
    /* Primary button style (selected) */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #feca57, #ff6b6b) !important;
        border: 1px solid rgba(255, 255, 255, 0.5) !important;
        box-shadow: 0 2px 8px rgba(254, 202, 87, 0.3) !important;
        animation: buttonPop 0.3s ease !important;
    }
    
    @keyframes buttonPop {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    
    /* Secondary button style (unselected) */
    .stButton > button[kind="secondary"] {
        background: rgba(255, 255, 255, 0.12) !important;
    }
    
    .stButton > button[kind="secondary"]:hover {
        background: rgba(255, 255, 255, 0.25) !important;
    }
    
    /* Clear All button special styling */
    .stButton > button:has(> div:contains("Clear All")) {
        background: rgba(255, 255, 255, 0.1) !important;
        border-color: rgba(255, 107, 107, 0.5) !important;
    }
    
    .stButton > button:has(> div:contains("Clear All")):hover {
        background: rgba(255, 107, 107, 0.3) !important;
        border-color: #ff6b6b !important;
    }
    
    /* Metric cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.12);
        border-radius: 15px;
        padding: 0.8rem;
        text-align: center;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.2);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.2);
    }
    
    .metric-label {
        font-size: 0.65rem;
        text-transform: uppercase;
        color: #feca57;
        font-weight: 700;
        letter-spacing: 1px;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: white;
        margin-top: 0.2rem;
        font-family: 'Orbitron', monospace;
    }
    
    /* Header styling */
    h1, .stTitle {
        font-family: 'Orbitron', monospace !important;
        font-size: 2.8rem !important;
        font-weight: 900 !important;
        background: linear-gradient(135deg, #ffffff, #feca57, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(0, 0, 0, 0.3);
        padding: 6px;
        border-radius: 15px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px;
        padding: 8px 20px;
        font-weight: 600;
        color: white !important;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #feca57, #ff6b6b);
        color: white !important;
    }
    
    /* Segment cards */
    .segment-card {
        background: rgba(0, 0, 0, 0.5);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 1rem;
        transition: all 0.3s ease;
        border: 1px solid rgba(240, 147, 251, 0.3);
    }
    
    .segment-card:hover {
        transform: translateY(-5px);
        border-color: #feca57;
    }
    
    .segment-card-name {
        font-size: 1rem;
        font-weight: 700;
        color: #feca57;
        margin: 0.8rem 0;
    }
    
    .progress-bar-container {
        background: rgba(255, 255, 255, 0.2);
        border-radius: 10px;
        height: 8px;
        margin: 0.8rem 0;
        overflow: hidden;
    }
    
    .progress-fill {
        background: linear-gradient(90deg, #feca57, #ff6b6b);
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    /* Dataframe styling */
    .dataframe {
        background: rgba(0, 0, 0, 0.6) !important;
        color: white !important;
        border-radius: 12px;
        overflow: hidden;
    }
    
    .dataframe th {
        background: rgba(254, 202, 87, 0.3) !important;
        color: white !important;
    }
    
    .dataframe td {
        color: white !important;
    }
    
    /* Custom divider */
    .custom-divider {
        margin: 1rem 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, #feca57, #ff6b6b, transparent);
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(0, 0, 0, 0.3);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #feca57, #ff6b6b);
        border-radius: 10px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(0, 0, 0, 0.4) !important;
        color: #feca57 !important;
        border-radius: 12px;
    }
    
    .stSelectbox label {
        color: #feca57 !important;
    }
    
    .stInfo {
        background: rgba(0, 0, 0, 0.5) !important;
        border-left: 4px solid #feca57 !important;
        color: white !important;
    }
    
    [data-testid="stMetric"] {
        background: rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1rem;
        border: 1px solid rgba(240, 147, 251, 0.3);
    }
    
    [data-testid="stMetric"] label {
        color: #feca57 !important;
    }
    
    [data-testid="stMetric"] .stMetricValue {
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for filters
if 'selected_countries' not in st.session_state:
    st.session_state.selected_countries = list(df['country'].unique())
if 'selected_regions' not in st.session_state:
    st.session_state.selected_regions = list(df['region'].unique())
if 'selected_purposes' not in st.session_state:
    st.session_state.selected_purposes = list(df['acquisition_purpose'].unique())
if 'selected_client_types' not in st.session_state:
    st.session_state.selected_client_types = list(df['client_type'].unique())

# ---------- SIDEBAR ----------
st.sidebar.markdown("""
<div class="sidebar-header">
    <h2>✨ Parcl Intelligence</h2>
</div>
""", unsafe_allow_html=True)

# Location Filters
st.sidebar.markdown("""
<div class="filter-card">
    <div class="filter-title">🌍 LOCATION FILTERS</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("**📍 Countries**")
countries_list = list(df['country'].unique())
for i in range(0, len(countries_list), 3):
    cols = st.sidebar.columns(3)
    for j in range(3):
        if i + j < len(countries_list):
            country = countries_list[i + j]
            is_active = country in st.session_state.selected_countries
            if cols[j].button(
                f"{'✅' if is_active else '📍'} {country}",
                key=f"country_{country}",
                use_container_width=True,
                type="primary" if is_active else "secondary"
            ):
                if is_active:
                    st.session_state.selected_countries.remove(country)
                else:
                    st.session_state.selected_countries.append(country)
                st.rerun()

st.sidebar.markdown("**🗺️ Regions**")
regions_list = list(df['region'].unique())
for i in range(0, len(regions_list), 2):
    cols = st.sidebar.columns(2)
    for j in range(2):
        if i + j < len(regions_list):
            region = regions_list[i + j]
            is_active = region in st.session_state.selected_regions
            if cols[j].button(
                f"{'✅' if is_active else '📍'} {region}",
                key=f"region_{region}",
                use_container_width=True,
                type="primary" if is_active else "secondary"
            ):
                if is_active:
                    st.session_state.selected_regions.remove(region)
                else:
                    st.session_state.selected_regions.append(region)
                st.rerun()

st.sidebar.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# Buyer Profile Filters
st.sidebar.markdown("""
<div class="filter-card">
    <div class="filter-title">👥 BUYER PROFILE</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("**🎯 Acquisition Purpose**")
purposes_list = list(df['acquisition_purpose'].unique())
for i in range(0, len(purposes_list), 2):
    cols = st.sidebar.columns(2)
    for j in range(2):
        if i + j < len(purposes_list):
            purpose = purposes_list[i + j]
            is_active = purpose in st.session_state.selected_purposes
            if cols[j].button(
                f"{'✅' if is_active else '📌'} {purpose}",
                key=f"purpose_{purpose}",
                use_container_width=True,
                type="primary" if is_active else "secondary"
            ):
                if is_active:
                    st.session_state.selected_purposes.remove(purpose)
                else:
                    st.session_state.selected_purposes.append(purpose)
                st.rerun()

st.sidebar.markdown("**👤 Client Type**")
client_types_list = list(df['client_type'].unique())
for i in range(0, len(client_types_list), 2):
    cols = st.sidebar.columns(2)
    for j in range(2):
        if i + j < len(client_types_list):
            client_type = client_types_list[i + j]
            is_active = client_type in st.session_state.selected_client_types
            if cols[j].button(
                f"{'✅' if is_active else '💼'} {client_type}",
                key=f"client_{client_type}",
                use_container_width=True,
                type="primary" if is_active else "secondary"
            ):
                if is_active:
                    st.session_state.selected_client_types.remove(client_type)
                else:
                    st.session_state.selected_client_types.append(client_type)
                st.rerun()

st.sidebar.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# Advanced Filters
with st.sidebar.expander("⚙️ **ADVANCED FILTERS**", expanded=False):
    min_age = st.slider("Minimum Age", 18, 80, 18, key="min_age_slider")
    max_price = st.slider("Maximum Property Price", 100000, 5000000, 5000000, step=100000, key="max_price_slider", format="$%d")

st.sidebar.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# Filter Actions
col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("🗑️ Clear All", use_container_width=True):
        st.session_state.selected_countries = list(df['country'].unique())
        st.session_state.selected_regions = list(df['region'].unique())
        st.session_state.selected_purposes = list(df['acquisition_purpose'].unique())
        st.session_state.selected_client_types = list(df['client_type'].unique())
        st.rerun()

with col2:
    filter_count = len(st.session_state.selected_countries) + len(st.session_state.selected_regions) + len(st.session_state.selected_purposes) + len(st.session_state.selected_client_types)
    st.markdown(f"<div style='background: rgba(255,255,255,0.15); border-radius: 10px; padding: 8px; text-align: center;'><span style='color: #feca57; font-size: 0.8rem; font-weight: 600;'>🎯 {filter_count} active</span></div>", unsafe_allow_html=True)

st.sidebar.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# Apply filters
filtered = df[
    (df['country'].isin(st.session_state.selected_countries)) &
    (df['region'].isin(st.session_state.selected_regions)) &
    (df['acquisition_purpose'].isin(st.session_state.selected_purposes)) &
    (df['client_type'].isin(st.session_state.selected_client_types)) &
    (df['age'] >= min_age) &
    (df['avg_price'] <= max_price)
]

# Metrics Display
st.sidebar.markdown(f"""
<div class="metric-card">
    <div class="metric-label">📈 TOTAL REGISTERED</div>
    <div class="metric-value">{len(df):,}</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(f"""
<div class="metric-card">
    <div class="metric-label">🎯 CURRENTLY SHOWING</div>
    <div class="metric-value">{len(filtered):,}</div>
</div>
""", unsafe_allow_html=True)

# Footer
st.sidebar.markdown("""
<div style="text-align: center; margin-top: 2rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.2);">
    <p style="color: rgba(255,255,255,0.7); font-size: 0.65rem;">⚡ Powered by K-Means Clustering<br>🚀 Real-time Analytics</p>
</div>
""", unsafe_allow_html=True)

# ---------- MAIN CONTENT ----------
st.title("✨ Real Estate Buyer Segmentation")
if len(filtered) < len(df):
    st.info(f"📌 Currently showing **{len(filtered):,}** buyers out of **{len(df):,}** total")

# Segment Breakdown
if len(filtered) > 0:
    st.markdown("""
    <div style="background: rgba(0, 0, 0, 0.4); backdrop-filter: blur(10px); border-radius: 20px; padding: 1.5rem; margin-bottom: 2rem; border: 1px solid rgba(255, 255, 255, 0.1);">
        <h3 style="color: #feca57">📊 Segment Distribution Overview</h3>
        <p style="color: rgba(255,255,255,0.8);">Interactive cards showing real-time segment analytics</p>
    </div>
    """, unsafe_allow_html=True)
    
    segment_dist = filtered['segment'].value_counts()
    total_buyers = len(filtered)
    
    segment_icons = {
        "First‑Time Buyers": "🏠",
        "Global Investors": "🌍",
        "Corporate Buyers": "🏢",
        "Luxury Investors": "💎"
    }
    
    cols = st.columns(4)
    for idx, (seg, count) in enumerate(segment_dist.items()):
        percentage = (count / total_buyers) * 100
        icon = segment_icons.get(seg, "📊")
        
        with cols[idx]:
            st.markdown(f"""
            <div class="segment-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.8rem;">
                    <div style="font-size: 2rem;">{icon}</div>
                    <div style="background: linear-gradient(135deg, #feca57, #ff6b6b); color: white; border-radius: 20px; padding: 3px 10px; font-size: 0.7rem; font-weight: 700;">#{idx + 1}</div>
                </div>
                <div class="segment-card-name">{seg}</div>
                <div class="progress-bar-container">
                    <div class="progress-fill" style="width: {percentage}%;"></div>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 0.8rem;">
                    <div style="text-align: center;">
                        <div style="font-size: 1.2rem; font-weight: 800; color: #feca57;">{count:,}</div>
                        <div style="font-size: 0.6rem; color: rgba(255,255,255,0.7);">Buyers</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 1.2rem; font-weight: 800; color: #ff6b6b;">{percentage:.1f}%</div>
                        <div style="font-size: 0.6rem; color: rgba(255,255,255,0.7);">Share</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Segmentation Overview", "💼 Investor Behavior", "🌍 Geographic Analysis", "🔍 Segment Insights"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        if len(filtered) > 0:
            cluster_counts = filtered['segment'].value_counts().reset_index()
            cluster_counts.columns = ['Segment', 'Count']
            fig = px.pie(cluster_counts, values='Count', names='Segment', title='Cluster Distribution',
                         color_discrete_sequence=['#feca57', '#ff6b6b', '#667eea', '#f093fb'])
            fig.update_traces(textposition='inside', textinfo='percent+label', hole=0.4,
                             marker=dict(line=dict(color='white', width=2)))
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                             title_font=dict(size=18, color='#feca57', family='Orbitron'),
                             font=dict(color='white'))
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        if len(filtered) > 0:
            st.dataframe(cluster_counts, use_container_width=True)
            st.markdown("---")
            top_segment = cluster_counts.iloc[0]['Segment']
            st.success(f"✨ **{top_segment}** leads with {cluster_counts.iloc[0]['Count']:,} buyers")

with tab2:
    if len(filtered) > 0:
        fig = px.scatter(filtered, x='avg_price', y='num_properties', color='segment',
                         size='satisfaction_score', hover_data=['client_id', 'country'],
                         title="Investment Behavior: Price vs Number of Properties",
                         color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                         title_font=dict(size=16, color='#feca57'), font=dict(color='white'))
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    if len(filtered) > 0:
        country_cluster = filtered.groupby(['country', 'segment']).size().reset_index(name='count')
        fig = px.bar(country_cluster, x='country', y='count', color='segment', 
                     title='Segment Distribution by Country', barmode='group')
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                         title_font=dict(size=14, color='#feca57'), font=dict(color='white'))
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    if len(filtered) > 0:
        selected_segment = st.selectbox("🎯 Select a segment to view details", filtered['segment'].unique())
        seg_data = filtered[filtered['segment'] == selected_segment]
        st.subheader(f"📌 Insights for {selected_segment}")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("💰 Avg Price", f"${seg_data['avg_price'].mean():,.0f}")
        with col2:
            st.metric("📅 Avg Age", f"{seg_data['age'].mean():.0f} years")
        with col3:
            st.metric("🏦 Loan Rate", f"{seg_data['loan_binary'].mean()*100:.1f}%")
        with col4:
            st.metric("⭐ Satisfaction", f"{seg_data['satisfaction_score'].mean():.2f}/5")
        
        st.dataframe(seg_data[['client_id', 'country', 'region', 'acquisition_purpose', 'satisfaction_score', 'total_spent']].head(10), use_container_width=True)
        
        csv = seg_data.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download CSV", csv, f"{selected_segment}.csv", "text/csv")

st.markdown("---")
st.caption("🚀 Powered by K-Means Clustering (k=4) | ✨ Parcl Intelligence Platform")