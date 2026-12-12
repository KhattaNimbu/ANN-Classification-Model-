# Artificial Neural Network Models

A TensorFlow/Keras project containing two neural network workflows:

- **Customer Churn Classification** - predicts whether a customer will leave the bank.
- **Estimated Salary Regression** - predicts a customer's estimated salary from profile and account attributes.

The classification model is deployed through a Streamlit app. The regression model and training workflow are available in a Jupyter notebook.

## Models

### 1. Customer Churn Classification

**Purpose:** Binary classification  
**Target:** Customer churn (`1` = churn, `0` = remain)  
**Model file:** `model.h5`

The app accepts a customer's details, preprocesses the categorical and numerical features, and returns a churn probability. A probability above `0.5` is presented as high churn risk.

#### Classification Inputs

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

#### Classification Preprocessing

- Gender is transformed with `label_encoder_gender.pkl`.
- Geography is one-hot encoded with `onehot_encoder_geo.pkl`.
- Features are ordered to match `scaler.pkl`.
- The scaled feature vector is passed to `model.h5`.

#### Run the Classification App

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, usually `http://localhost:8501`.

### 2. Estimated Salary Regression

**Purpose:** Regression  
**Target:** `EstimatedSalary`  
**Model file:** `salary_regression_model.h5`

The salary workflow uses customer demographic and account features to predict a continuous salary value. It is implemented in `salaryRegression.ipynb`.

#### Regression Preprocessing

- Gender is label encoded.
- Geography is one-hot encoded.
- The raw `Geography` text column is removed.
- Data is split into training and test sets.
- The scaler is fitted on training data only and reused for test data.
- Encoders and the fitted scaler are saved as pickle files.

## Project Structure

```text
app.py                          Streamlit churn classification app
model.h5                        Trained churn classification model
salary_regression_model.h5      Trained salary regression model
scaler.pkl                      Fitted scaler/preprocessing artifact
label_encoder.pkl               Gender encoder used in salary experiments
label_encoder_gender.pkl        Gender encoder used by the churn app
onehot_encoder_geo.pkl          Geography one-hot encoder
Churn_Modelling.csv             Customer dataset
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

## Notebooks

- `experiments.ipynb` - trains and experiments with the neural network models.
- `prediction.ipynb` - demonstrates the churn prediction workflow.
- `salaryRegression.ipynb` - prepares data and trains or experiments with the estimated-salary regression model.

Run the notebooks from Jupyter or VS Code after activating the project environment.

## Model Artifacts

Keep the saved model and preprocessing files in the project directory. The model and preprocessing objects must match the notebook or app's expected feature names and column order.

## Repository

GitHub: https://github.com/KhattaNimbu/ANN-Classification-Model-.git
