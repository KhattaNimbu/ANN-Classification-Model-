import streamlit as st
import numpy as np
from keras.models import load_model
import pandas as pd
import pickle

# Load the trained model
model = load_model('model.h5')

# Load the encoders and scaler
with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open("onehot_encoder_geo.pkl",'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

# Streamlit app
st.set_page_config(
    page_title='Customer Churn Prediction',
    page_icon='◉',
    layout='wide'
)

st.markdown("""
<style>
    :root {
        --ink: #17211b;
        --muted: #68766d;
        --paper: #f4f1e8;
        --green: #1f6a50;
        --coral: #c95d45;
        --line: #d8d4c8;
    }

    .stApp {
        background:
            radial-gradient(circle at 92% 8%, rgba(245, 189, 105, 0.24), transparent 24rem),
            linear-gradient(135deg, #f7f5ed 0%, #eef3ed 100%);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2.25rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, p, label, span {
        color: var(--ink);
    }

    h1 {
        font-size: 2.6rem !important;
        line-height: 1.08;
        letter-spacing: 0;
        margin-bottom: 0.35rem;
    }

    .hero {
        border-bottom: 1px solid var(--line);
        padding-bottom: 1.25rem;
        margin-bottom: 1.4rem;
    }

    .hero-subtitle {
        color: var(--muted);
        font-size: 1.05rem;
        margin: 0;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid var(--line);
        border-radius: 8px;
        box-shadow: 0 10px 30px rgba(23, 33, 27, 0.06);
    }

    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-baseweb="select"] > div {
        border-radius: 6px;
        border-color: var(--line);
        background: rgba(255, 255, 255, 0.92);
    }

    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
        background: var(--green);
    }

    .stButton button {
        width: 100%;
        min-height: 3rem;
        border: 0;
        border-radius: 6px;
        background: var(--green);
        color: white;
        font-weight: 700;
        letter-spacing: 0;
    }

    .stButton button:hover {
        border: 0;
        background: #174f3c;
        color: white;
    }

    .probability {
        font-size: 3.2rem;
        font-weight: 750;
        line-height: 1;
        color: var(--ink);
    }

    .probability-label {
        color: var(--muted);
        margin-top: 0.5rem;
    }

    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem;
    }

    .result-safe,
    .result-risk {
        border-radius: 8px;
        padding: 1rem 1.1rem;
        font-weight: 650;
        margin-top: 1rem;
    }

    .result-safe {
        background: #dceadf;
        color: #24543b;
        border-left: 4px solid var(--green);
    }

    .result-risk {
        background: #f1ded8;
        color: #7a3528;
        border-left: 4px solid var(--coral);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>Customer Churn Prediction</h1>
    <p class="hero-subtitle">Assess retention risk from a customer's profile and account activity.</p>
</div>
""", unsafe_allow_html=True)

# User input
with st.form('prediction_form'):
    left, right = st.columns([1, 1], gap='large')

    with left:
        st.subheader('Customer profile')
        geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0])
        gender = st.selectbox('Gender', label_encoder_gender.classes_)
        age = st.slider('Age', 18, 100, 40)
        tenure = st.slider('Tenure (Years)', 0, 10, 3)

    with right:
        st.subheader('Account activity')
        balance = st.number_input('Balance', min_value=0.0, step=100.0, value=60000.0)
        credit_score = st.number_input('Credit Score', min_value=0, max_value=1000, step=1, value=600)
        estimated_salary = st.number_input('Estimated Salary', min_value=0.0, step=100.0, value=50000.0)
        num_of_products = st.slider('Number of Products', 1, 4, 2)
        has_cr_card = st.selectbox('Has Credit Card', ['Yes', 'No'], index=0)
        is_active_member = st.selectbox('Is Active Member', ['Yes', 'No'], index=0)

    predict = st.form_submit_button('Predict churn risk')

input_data = {
    'Geography': geography,
    'Gender': label_encoder_gender.transform([gender])[0],
    'Age': age,
    'Balance': balance,
    'CreditScore': credit_score,
    'EstimatedSalary': estimated_salary,
    'Tenure': tenure,
    'NumOfProducts': num_of_products,
    'HasCrCard': 1 if has_cr_card == 'Yes' else 0,
    'IsActiveMember': 1 if is_active_member == 'Yes' else 0
}

# OneHot encode the Geography feature
geo_encoded = onehot_encoder_geo.transform(
    pd.DataFrame([[geography]], columns=['Geography'])
).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)

# Combine all features and enforce the scaler's fitted column order
input_df = pd.DataFrame([input_data])
input_df = pd.concat(
    [input_df.drop(columns=['Geography']), geo_encoded_df],
    axis=1
)
input_df = input_df.reindex(columns=scaler.feature_names_in_)

input_data_scaled = scaler.transform(input_df)

prediction_probability = None
if predict:
    prediction = model.predict(input_data_scaled, verbose=0)
    prediction_probability = float(prediction[0][0])

if prediction_probability is not None:
    risk_column, summary_column = st.columns([1, 2], gap='large')

    with risk_column:
        st.markdown(
            f'<div class="probability">{prediction_probability:.1%}</div>'
            '<div class="probability-label">Churn probability</div>',
            unsafe_allow_html=True
        )

    with summary_column:
        if prediction_probability > 0.5:
            st.markdown(
                f'<div class="result-risk">High retention risk: this customer is likely to churn.</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result-safe">Low retention risk: this customer is likely to remain.</div>',
                unsafe_allow_html=True
            )

        st.metric(
            'Confidence margin',
            f'{abs(prediction_probability - 0.5):.1%}'
        )

