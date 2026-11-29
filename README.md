# ShopSmart E-Commerce Customer Purchase Prediction

**Student:** [Anuj Vishwakarma] | **Tool used:** Python (Google Colab, pandas, numpy, matplotlib, seaborn, scikit-learn)

## 1. Project overview
ShopSmart is an e-commerce platform that lacks an automated way to identify which website visitors will complete a purchase versus leave without buying. Using 10,000 historical customer session records, this project builds a supervised **Logistic Regression** binary classification model (`0` = No Purchase, `1` = Purchase) to predict purchase decisions, uncover key behavioural drivers, and help the marketing team improve targeting and sales conversion.

## 2. Dataset
* **Size:** 10,000 customer session records across 19 raw columns (`0` duplicate rows).
* **Target variable (`Purchase`):** **6,480 purchases (64.8%)** and **3,520 non-purchases (35.2%)**.
* **Features included:** Demographics (`Age`, `Gender`), channel and profile (`Device_Type`, `Traffic_Source`, `Membership_Type`, `Payment_Method`), browsing behaviour (`Session_Duration_Min`, `Pages_Viewed`, `Products_Viewed`), cart details (`Cart_Items`, `Cart_Value_INR`, `Discount_Percent`), and customer history (`Previous_Orders`, `Days_Since_Last_Visit`, `Email_Open_Rate`, `Customer_Rating`, `Returns_Last_Year`).
* **Project brief coverage:** Covers all four objectives—(1) Exploratory Data Analysis, (2) Data Preprocessing, (3) Logistic Regression model development, and (4) Model evaluation across six metrics plus new-customer purchase prediction.

## 3. Data preparation
* **Checks done:** Verified data types (8 `float64`, 5 `int64`, 6 `object`), confirmed `0` duplicate rows, and identified **2,514 missing values** across 11 columns (highest in `Cart_Value_INR` and `Customer_Rating` at 3.25% each).
* **Identifier removed:** Dropped `Customer_ID` since unique IDs carry no predictive signal.
* **Missing value treatment:** Imputed numerical columns using the **median** (resistant to extreme outliers) and categorical columns using the **mode** (most frequent category), reducing missing values to zero.
* **Outlier handling:** Applied the **IQR method** ($Q_1 - 1.5 \times \text{IQR}$ to $Q_3 + 1.5 \times \text{IQR}$) using `.clip()` to cap extreme right-skewed values (such as `Cart_Value_INR` up to ₹88,343 and `Days_Since_Last_Visit` up to 672 days) while preserving all 10,000 customer records.
* **Encoding & scaling:** Applied **One-Hot Encoding** (`drop_first=True`) to 5 categorical columns (producing 26 input features), performed a stratified **80/20 train-test split** (`stratify=y`, `random_state=42`), and fitted **`StandardScaler`** strictly on `X_train` before transforming `X_test` to prevent data leakage.

## 4. Metric definitions
Evaluated on 2,000 unseen test sessions (`1,296` buyers, `704` non-buyers):

* **Accuracy** $= \frac{TP + TN}{TP + TN + FP + FN} =$ **70.35%** *(1,407 of 2,000 sessions predicted correctly)*
* **Precision (Class 1)** $= \frac{TP}{TP + FP} =$ **72.63%** *(share of predicted buyers who actually purchased)*
* **Recall (Class 1)** $= \frac{TP}{TP + FN} =$ **87.04%** *(share of actual buyers successfully caught: 1,128 of 1,296)*
* **F1-Score (Class 1)** $= 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} =$ **79.19%** *(harmonic mean balancing Precision and Recall)*
* **ROC-AUC** $=$ Area under the True Positive Rate vs False Positive Rate curve $=$ **0.74** *(74% probability of assigning a higher score to a random buyer than a random non-buyer)*
* **Confusion Matrix counts:** `1,128` True Positives | `279` True Negatives | `425` False Positives | `168` False Negatives

## 5. Model evaluation visuals
![Confusion Matrix](Screenshots/Confusion_Matrix.png)

![ROC Curve](Screenshots/ROC_Curve.png)

*Executive report (readable without Colab):* [ShopSmart Project Report (PDF)](Screenshots/ShopSmart_E-Commerce_Customer_Purchase_Prediction_Report.pdf)

## 6. Key findings
1. **Cart depth and membership status are the top purchase drivers:** Standardised Logistic Regression coefficients show `Cart_Items` (**+0.58**), `Membership_Type_Premium` (**+0.54**), and `Cart_Value_INR` (**+0.41**) have the strongest positive impact on checkout completion.
2. **Mobile drives the most traffic but converts worse than Desktop:** Mobile accounts for roughly **62% of all sessions** (~6,200 visits), yet `Device_Type_Mobile` has a negative coefficient (**-0.22**) relative to Desktop.
3. **Email outperforms every other acquisition channel:** `Social Media` (**-0.34**), `Referral` (**-0.33**), `Organic` (**-0.32**), and `Paid Ads` (**-0.25**) all convert lower than `Email` (the baseline channel).
4. **Lapsed visits and past returns reduce conversion:** Higher `Days_Since_Last_Visit` (**-0.21**) and `Returns_Last_Year` (**-0.11**) both pull purchase probability down.
5. **Strong buyer recall with moderate false positives:** The model catches **87.04% of actual buyers**, while non-buyer recall is **40%** (425 False Positives) because 64.8% of historical sessions are purchases.

## 7. Recommendations
1. **Fix Mobile checkout friction and promote UPI:** Since Mobile drives ~62% of traffic but underperforms Desktop (-0.22), streamline mobile cart UX and make one-tap **UPI** (the most popular payment method at ~31% of sessions, +0.06 coefficient) the default checkout option.
2. **Convert New visitors into Regular or Premium members:** With `New` shoppers making up ~41% of sessions and `Premium` (+0.54) and `Regular` (+0.24) members converting significantly better, offer first-order sign-up perks or free-delivery trials.
3. **Scale automated Email retargeting using probability scores:** Expand Email campaigns (the highest-converting channel) to trigger cart reminders for shoppers with 2+ `Cart_Items` and win-back emails before `Days_Since_Last_Visit` crosses 14 days. Use `predict_proba` to target discounts at mid-probability shoppers (40%–70%) instead of discounting high-intent buyers.

## 8. How to run the project
1. Open `notebook/E-Commerce_Customer_Purchase_Prediction.ipynb` in Google Colab or Jupyter Notebook.
2. Load the original unedited dataset from `data/Ecommerce_Purchase_Prediction_DataSet.csv`.
3. Click **Runtime → Restart session and run all** to reproduce all EDA charts, preprocessing steps, evaluation metrics, and new-customer predictions.
4. For batch scoring on new customer CSVs without retraining, save the trained `model`, `scaler`, and `feature_columns` with `joblib` and append `Predicted_Purchase` and `Purchase_Probability_%` columns.

## 9. Limitations
* **Class imbalance bias:** Because 64.8% of historical sessions resulted in a purchase, the default `0.50` probability cutoff produces 425 False Positives (40% non-buyer recall). Raising the threshold to `0.60` or testing `class_weight='balanced'` can reduce wasted promotional spend.
* **Linear model assumption:** Logistic Regression assumes a linear relationship between features and log-odds; non-linear tree-based models (Random Forest, XGBoost) could capture deeper feature interactions.
* **Missing temporal and product context:** The dataset does not include timestamps, seasonal/festive sale flags, or product categories, which also influence e-commerce buying behaviour.
