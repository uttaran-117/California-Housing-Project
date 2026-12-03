# California Housing Price Prediction

## Project Overview
This project predicts median house values across California using machine learning. By analyzing the California Housing dataset, I explored key housing trends, built a preprocessing pipeline, and trained a regression model to estimate property values based on local demographics and geography.

## The Dataset
The model relies on the California Housing dataset (`housing.csv`), which breaks down housing statistics by district.

**Input Features:**
* **Median Income:** Median income for households within a block group.
* **Housing Median Age:** Median age of a house within a block group.
* **Average Rooms:** Average number of rooms per household.
* **Average Bedrooms:** Average number of bedrooms per household.
* **Population:** Total block group population.
* **Average Occupancy:** Average number of household members.
* **Latitude & Longitude:** Geographic coordinates of the block group.

**Target Variable:** Median House Value

## Tech Stack
* **Language:** Python
* **Data Manipulation:** NumPy, Pandas
* **Machine Learning & Serialization:** Scikit-learn, Joblib

## Workflow
1. **Data Loading:** Loaded `housing.csv` into the workspace.
2. **Data Preprocessing:** Built an automated pipeline using `ColumnTransformer` to handle missing values and feature scaling.
3. **Model Selection & Training:** Evaluated algorithms (`main_model_selection.py`) and trained a Random Forest Regressor (`main.py`), saving the trained artifacts (`model.pkl` and `pipeline.pkl`).
4. **Inference & Evaluation:** Generated predictions (`output_housing.csv`) and evaluated performance using regression metrics.

## Model Performance

| Evaluation Metric | Result |
| :--- | :--- |
| **R² Score** | `0.82811` |

An R² score of roughly **0.828** means the model successfully accounts for about **82.81%** of the variance in California house prices on the test data.

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/uttaran-117/California-Housing-Project.git](https://github.com/uttaran-117/California-Housing-Project.git)