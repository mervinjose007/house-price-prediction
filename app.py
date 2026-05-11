import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import sys
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from preprocessing import HouseDataPreprocessor

st.set_page_config(page_title="🏠 House Price Predictor", page_icon="🏠", layout="wide")
REQUIRED_COLS = [
    'price','bedrooms','bathrooms','sqft_living','sqft_lot','floors',
    'waterfront','view','condition','grade','sqft_above',
    'sqft_living15','sqft_lot15','yr_built','yr_renovated','zipcode','lat','long'
]

def generate_synthetic_data(n=5000):
    np.random.seed(42)
    bedrooms   = np.random.choice([1,2,3,4,5,6], n, p=[0.05,0.20,0.35,0.25,0.10,0.05])
    bathrooms  = np.round(np.random.uniform(1, bedrooms+1), 2).clip(1,7)
    floors     = np.random.choice([1.0,1.5,2.0,2.5,3.0], n, p=[0.45,0.10,0.30,0.05,0.10])
    grade      = np.random.choice(range(4,13), n, p=[0.02,0.04,0.10,0.20,0.28,0.18,0.10,0.05,0.03])
    condition  = np.random.choice([1,2,3,4,5], n, p=[0.02,0.08,0.50,0.30,0.10])
    waterfront = np.random.choice([0,1], n, p=[0.97,0.03])
    view       = np.random.choice([0,1,2,3,4], n, p=[0.70,0.10,0.10,0.06,0.04])
    sqft_living  = (bedrooms*400 + grade*120 + np.random.normal(0,300,n)).clip(400,12000).astype(int)
    sqft_lot     = np.random.lognormal(8.5,0.9,n).clip(500,1_500_000).astype(int)
    sqft_above   = (sqft_living * np.random.uniform(0.6,1.0,n)).astype(int)
    sqft_living15= (sqft_living + np.random.normal(0,200,n)).clip(400,10000).astype(int)
    sqft_lot15   = (sqft_lot   * np.random.uniform(0.7,1.3,n)).clip(500,500_000).astype(int)
    yr_built     = np.random.randint(1900,2020,n)
    yr_renovated = np.where(np.random.random(n)<0.15, np.random.randint(1990,2023,n), 0)
    lat  = np.random.normal(47.5, 0.15, n).clip(47.0,48.0)
    long = np.random.normal(-122.2,0.15,n).clip(-122.5,-121.3)
    zipcode = np.random.choice(range(98001,98200), n)
    price = (
        sqft_living*150 + grade*25_000 + condition*8_000 +
        bedrooms*10_000 + bathrooms*15_000 + waterfront*400_000 +
        view*30_000 + (lat-47.3)*200_000 + np.random.normal(0,40_000,n)
    ).clip(80_000,3_000_000).astype(int)
    price = np.where(waterfront==1, price*2.5, price).astype(int)
    return pd.DataFrame({
        'id':0,'date':'20230101T000000','price':price,
        'bedrooms':bedrooms,'bathrooms':bathrooms,
        'sqft_living':sqft_living,'sqft_lot':sqft_lot,'floors':floors,
        'waterfront':waterfront,'view':view,'condition':condition,'grade':grade,
        'sqft_above':sqft_above,'sqft_living15':sqft_living15,'sqft_lot15':sqft_lot15,
        'yr_built':yr_built,'yr_renovated':yr_renovated,
        'zipcode':zipcode,'lat':lat,'long':long
    })
def validate_uploaded_df(df):
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    return len(missing)==0, missing
def train_model(df):
    df = df.copy()
    mu, sigma = df['price'].mean(), df['price'].std()
    df = df[(df['price'] > mu-3*sigma) & (df['price'] < mu+3*sigma)]
    X = df.drop(columns=['price'])
    y = np.log1p(df['price'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline = Pipeline([
        ('preprocessor', HouseDataPreprocessor(scale_features=True)),
        ('model',Ridge(alpha=10.0))
    ])
    pipeline.fit(X_train, y_train)
    pipeline = Pipeline([
        ('preprocessor', HouseDataPreprocessor(scale_features=True)),
        ('model',        Ridge(alpha=10.0))
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    n, p = X_test.shape
    adj_r2 = 1 - (1-r2)*(n-1)/(n-p-1)
    mae  = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))
    rmse = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(y_pred)))
    metrics = dict(r2=r2, adj_r2=adj_r2, mae=mae, rmse=rmse,
                   train_rows=len(X_train), test_rows=len(X_test))
    return pipeline, metrics

if 'model'        not in st.session_state: st.session_state.model = None
if 'metrics'      not in st.session_state: st.session_state.metrics = None
if 'data_source'  not in st.session_state: st.session_state.data_source  = None

st.title("RealEstate Price Intelligence System")
st.markdown("Ridge Regression Model · Upload your dataset **or** let the app generate one automatically")
st.divider()

st.subheader("Step 1 — Dataset")
uploaded_file = st.file_uploader(
    "Upload your housing CSV (optional)",
    type=["csv"],
    help="Must contain columns: " + ", ".join(REQUIRED_COLS)
)
col_upload, col_gen = st.columns(2)

with col_upload:
    if uploaded_file:
        try:
            df_upload = pd.read_csv(uploaded_file)
            ok, missing = validate_uploaded_df(df_upload)
            if ok:
                st.success(f"Uploaded: **{uploaded_file.name}** — {len(df_upload):,} rows, {len(df_upload.columns)} columns")
                if st.button("Train on Uploaded Dataset", use_container_width=True, type="primary"):
                    with st.spinner("Training model on your dataset..."):
                        model, metrics = train_model(df_upload)
                        st.session_state.model       = model
                        st.session_state.metrics     = metrics
                        st.session_state.data_source = f"{uploaded_file.name}"
                    st.success("Model trained on your dataset!")
                    st.rerun()
            else:
                st.error(f"Missing columns: `{'`, `'.join(missing)}`")
                st.info("Required columns: " + ", ".join(REQUIRED_COLS))
        except Exception as e:
            st.error(f"Could not read file: {e}")
    else:
        st.info("Upload a CSV to use your own data")
with col_gen:
    st.markdown("**Or use auto-generated synthetic data**")
    n_rows = st.slider("Number of synthetic rows", 1000, 10000, 5000, step=500)
    if st.button(" Generate Data & Train Model", use_container_width=True):
        with st.spinner(f"Generating {n_rows:,} synthetic records + training..."):
            df_syn = generate_synthetic_data(n=n_rows)
            model, metrics = train_model(df_syn)
            st.session_state.model       = model
            st.session_state.metrics     = metrics
            st.session_state.data_source = f"Synthetic ({n_rows:,} rows)"
        st.success("Synthetic data generated & model trained!")
        st.rerun()
if st.session_state.model is None:
    st.warning("No model trained yet — upload a dataset or generate synthetic data above.")
    st.stop()
st.divider()        
m = st.session_state.metrics
st.subheader(f"Model Ready  ·  Source: {st.session_state.data_source}")
c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("R² Score",     f"{m['r2']:.3f}")
c2.metric("Adjusted R²",  f"{m['adj_r2']:.3f}")
c3.metric("MAE",          f"${m['mae']:,.0f}")
c4.metric("RMSE",         f"${m['rmse']:,.0f}")
c5.metric("Train Rows",   f"{m['train_rows']:,}")
st.divider()

st.subheader("🔢 Step 2 — Enter Property Details & Predict")

with st.form("predict_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Size**")
        sqft_living   = st.number_input("Living Area (sqft)",  300, 15000,   1800, step=100)
        sqft_lot      = st.number_input("Lot Size (sqft)",     500, 1_700_000, 5000, step=500)
        sqft_above    = st.number_input("Sqft Above Ground",   300, 10000,
                                        value=min(int(sqft_living*0.8), 10000), step=100)
        sqft_living15 = st.number_input("Neighbours Avg Living Sqft", 300, 6000,  1800, step=100)
        sqft_lot15    = st.number_input("Neighbours Avg Lot Sqft",    500, 500_000, 5000, step=500)

    with col2:
        st.markdown("**Rooms & Quality**")
        bedrooms  = st.selectbox("Bedrooms",  list(range(1,11)), index=2)
        bathrooms = st.select_slider("Bathrooms",
                        options=[0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0], value=2.0)
        floors    = st.select_slider("Floors",    options=[1.0,1.5,2.0,2.5,3.0],       value=1.0)
        condition = st.select_slider("Condition (1–5)", options=[1,2,3,4,5],            value=3,
                        help="1=Poor  3=Average  5=Excellent")
        grade = st.select_slider("Grade / Build Quality (1–13)",
                        options=list(range(1,14)), value=7,
                        help="7=Average  10=High quality  13=Luxury")
    with col3:
        st.markdown("**Location & Age**")
        yr_built     = st.number_input("Year Built", 1900, 2024, 1995)
        yr_renovated = st.number_input("Year Renovated (0 = never)",  0,2024, 0)
        waterfront   = st.radio("Waterfront?", [0,1], horizontal=True,
                                format_func=lambda x: "Yes (+premium)" if x else "No")
        view         = st.select_slider("View Quality (0–4)", options=[0,1,2,3,4], value=0)
        zipcode      = st.number_input("Zipcode",   98001, 98199, 98103)
        lat          = st.number_input("Latitude",  47.0,  48.0,  47.5,  step=0.01)
        long         = st.number_input("Longitude", -122.5,-121.3,-122.2, step=0.01)
    submitted = st.form_submit_button("Predict Price",use_container_width=True, type="primary")
if submitted:
    input_df = pd.DataFrame([{
        'id':0, 'date':'20230101T000000',
        'bedrooms':bedrooms, 'bathrooms':bathrooms,
        'sqft_living':sqft_living, 'sqft_lot':sqft_lot, 'floors':floors,
        'waterfront':waterfront, 'view':view, 'condition':condition, 'grade':grade,
        'sqft_above':sqft_above, 'sqft_living15':sqft_living15, 'sqft_lot15':sqft_lot15,
        'yr_built':yr_built, 'yr_renovated':yr_renovated,
        'zipcode':zipcode, 'lat':lat, 'long':long,
    }])
    try:
        log_pred = st.session_state.model.predict(input_df)[0]
        price    = float(np.expm1(log_pred))
        low, high = price*0.88, price*1.12
        ppsf     = price / sqft_living
        st.divider()

        st.success("### Prediction Results")
        r1,r2,r3,r4 = st.columns(4)
        r1.metric("Lower Estimate",  f"${low:,.0f}")
        r2.metric(" Predicted Price", f"${price:,.0f}")
        r3.metric("Upper Estimate",  f"${high:,.0f}")
        r4.metric(" Price / sqft",    f"${ppsf:,.0f}")
        st.info(
            f" A **{sqft_living:,} sqft**, {bedrooms}bed/{bathrooms}bath, "
            f"Grade-**{grade}** home built in **{yr_built}**"
            + (" with **waterfront**" if waterfront else "")
            + f" → estimated at **${price:,.0f}**."
        )
        fig, ax = plt.subplots(figsize=(9, 1.5))
        ax.barh([''], [high-low], left=[low], color='steelblue', height=0.4, alpha=0.45)
        ax.plot([price], [0], 'r|', markersize=28, markeredgewidth=3,
                label=f"${price:,.0f} (predicted)")
        ax.set_xlabel("Price (USD)")
        ax.set_title("Prediction Confidence Range (±12%)")
        ax.legend(loc='upper right')
        plt.tight_layout()
        st.pyplot(fig); plt.close()
        with st.expander(" What's driving this price?"):
            factors = {
                "Living Area":     sqft_living * 150,
                "Grade Quality":   grade * 25_000,
                "Bathrooms":       bathrooms * 15_000,
                "Bedrooms":        bedrooms * 10_000,
                "Condition":       condition * 8_000,
                "View":            view * 30_000,
                "Waterfront":      400_000 if waterfront else 0,
            }
            fdf = (pd.DataFrame(factors.items(), columns=["Factor","Contribution ($)"])
                     .sort_values("Contribution ($)", ascending=False))
            fig2, ax2 = plt.subplots(figsize=(8,4))
            colors = ['gold' if v>80_000 else 'steelblue' for v in fdf["Contribution ($)"]]
            ax2.barh(fdf["Factor"], fdf["Contribution ($)"], color=colors, edgecolor='white')
            ax2.set_xlabel("Contribution ($)")
            ax2.set_title("Estimated Feature Contributions")
            ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"${x:,.0f}"))
            plt.tight_layout()
            st.pyplot(fig2); plt.close()

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.exception(e)







