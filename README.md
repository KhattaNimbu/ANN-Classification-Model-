# Customer Churn Prediction

A Streamlit application that predicts whether a bank customer is likely to leave using a trained TensorFlow neural network.

## Features

- Interactive customer profile and account form
- Geography and gender preprocessing
- Standard-scaled model inputs
- Churn probability and risk classification
- Responsive Streamlit dashboard with custom styling

## Project Structure

```text
app.py                          Streamlit application
model.h5                        Trained TensorFlow/Keras model
scaler.pkl                      Fitted StandardScaler
label_encoder_gender.pkl        Fitted gender label encoder
onehot_encoder_geo.pkl          Fitted geography one-hot encoder
Churn_Modelling.csv             Customer churn dataset
experiments.ipynb               Model training experiments
prediction.ipynb                Prediction workflow notebook
requirements.txt                Python dependencies
```

## Requirements

- Python 3.10 or newer
- TensorFlow
- Streamlit
- pandas
- numpy
- scikit-learn

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

From the project directory, run:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`.

## How It Works

1. The app loads `model.h5`, the scaler, and both encoders.
2. The user enters customer profile and account details.
3. Geography is one-hot encoded and gender is label encoded.
4. Features are combined in the exact order used by the scaler.
5. The model returns a churn probability.
6. A probability above `0.5` is classified as high churn risk.

## Input Fields

- Geography
- Gender
- Age
- Tenure
- Balance
- Credit score
- Estimated salary
- Number of products
- Credit card ownership
- Active member status

## Notes

Keep `model.h5`, `scaler.pkl`, `label_encoder_gender.pkl`, and `onehot_encoder_geo.pkl` in the project directory. The model and preprocessing objects must be compatible with the app's feature order.
