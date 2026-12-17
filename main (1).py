# Logistic Regression
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot
df= pd.read_csv("loan.csv")
print(df.head())
print(df.columns)
del df["Loan_ID"]
print(df.isnull().sum())
# Handling The missing values

num_cols=df.select_dtypes(include="number").columns
print(num_cols)

# step 5-handling the missing values
for i in df.columns:
    if df[i].dtypes=="number":
        Q1 = df[i].quantile(0.25)
        Q3 = df[i].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[i] < lower) | (df[i] > upper)).sum()
        if outliers>0:
            df[i]=df[i].fillna(df[i].median())
        else:
            df[i]=df[i].fillna(df[i].mean())
    else:
        df[i]=df[i].fillna(df[i].mode()[0])
        
print(df.isnull().sum().sum())

from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
cat_cols=df.select_dtypes(include="object").columns
cat_cols
for i in cat_cols:
    df[i]=le.fit_transform(df[[i]])

print(df.head())

# Extract X and y
X=df.drop("Loan_Status",axis=1)
y=df["Loan_Status"]
# Splitting
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)
# Fit the model
from sklearn.linear_model import LogisticRegression
log=LogisticRegression()
# fit the model
model=log.fit(X_train,y_train)

 # Save the trained model as pickel file
import joblib
joblib.dump(model,"Logistic_model.pkl")
print("Model saved successfully")