# Artificial Neural Network Classification

This project contains TensorFlow/Keras experiments and applications for customer analytics. The main Streamlit app predicts customer churn, while the included notebook also covers estimated-salary regression.

## Features

- Interactive customer churn prediction dashboard
- Geography and gender preprocessing
- Standard-scaled model inputs
- Churn probability and risk classification
- TensorFlow/Keras model experiments and saved artifacts
- Salary regression notebook with train/test preprocessing

## Project Structure

```text
app.py                          Streamlit churn-prediction app
model.h5                        Trained churn classification model
salary_regression_model.h5      Trained salary regression model
scaler.pkl                      Fitted churn/scaler preprocessing artifact
label_encoder.pkl               Gender encoder used in salary experiments
label_encoder_gender.pkl        Gender encoder used by the churn app
onehot_encoder_geo.pkl          Geography one-hot encoder
Churn_Modelling.csv             Customer churn dataset
experiments.ipynb               ANN training experiments
prediction.ipynb                Churn prediction workflow
salaryRegression.ipynb          Estimated-salary regression workflow
requirements.txt                Python dependencies
README.md                       Project documentation
```

## Requirements

- Python 3.10 or newer
- TensorFlow
- Streamlit
- pandas
- numpy
- scikit-learn
- matplotlib
- tensorboard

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

## Run the Churn App

From the project directory, run:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`.

## Churn Prediction Flow

1. Load `model.h5`, `scaler.pkl`, `label_encoder_gender.pkl`, and `onehot_encoder_geo.pkl`.
2. Enter the customer's profile and account information.
3. Encode gender and geography.
4. Combine features in the exact order fitted by the scaler.
5. Scale the input and run model inference.
6. Display the churn probability. A probability above `0.5` is classified as high churn risk.

## Churn Input Fields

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

## Salary Regression Notebook

Open `salaryRegression.ipynb` to run the salary model workflow. The notebook:

- Loads `Churn_Modelling.csv`
- Encodes gender and geography
- Removes raw text columns from the feature matrix
- Splits data into training and test sets
- Fits scaling on training data only
- Saves encoders and the scaler for reuse

## Model Artifacts

Keep the saved model and preprocessing files in the project directory. The model and preprocessing objects must match the notebook or app's expected feature names and column order.

## Repository

GitHub: https://github.com/KhattaNimbu/ANN-Classification-Model-.git
