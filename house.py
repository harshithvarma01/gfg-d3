import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb

sns.set_style('whitegrid')

train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
train_df.set_index('Id', inplace=True)
test_df.set_index('Id', inplace=True)

train_df['SalePrice'] = np.log1p(train_df['SalePrice'])

all_data = pd.concat((train_df.loc[:, :'SaleCondition'], test_df.loc[:, :'SaleCondition']))

num_cols_zero = ['MasVnrArea','BsmtFinSF1','BsmtFinSF2','BsmtUnfSF','TotalBsmtSF','GarageCars','GarageArea','BsmtFullBath','BsmtHalfBath']
for col in num_cols_zero:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna(0)

if 'LotFrontage' in all_data.columns:
    all_data['LotFrontage'] = all_data.groupby('Neighborhood')['LotFrontage'].transform(lambda x: x.fillna(x.median()))

cat_cols_none = ['Alley','Fence','MiscFeature','PoolQC','FireplaceQu','GarageType','GarageFinish','GarageQual','GarageCond','BsmtQual','BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2','MasVnrType']
for col in cat_cols_none:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna('None')

cat_cols_mode = ['Electrical','KitchenQual','Exterior1st','Exterior2nd','SaleType','Utilities','Functional','MSZoning']
for col in cat_cols_mode:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

if 'GarageYrBlt' in all_data.columns:
    all_data['GarageYrBlt'] = all_data['GarageYrBlt'].fillna(0)

all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
all_data['TotalBath'] = all_data['FullBath'] + (0.5*all_data['HalfBath']) + all_data['BsmtFullBath'] + (0.5*all_data['BsmtHalfBath'])
all_data['Age'] = all_data['YrSold'] - all_data['YearBuilt']

categorical_cols = all_data.select_dtypes(include=['object']).columns
all_data = pd.get_dummies(all_data, columns=categorical_cols, drop_first=True)

X = all_data[:len(train_df)]
y = train_df['SalePrice']
X_test_final = all_data[len(train_df):]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_final_scaled = scaler.transform(X_test_final)

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_val_scaled)

xgbr = xgb.XGBRegressor(objective='reg:squarederror',
                        n_estimators=1000,
                        learning_rate=0.05,
                        max_depth=3,
                        min_child_weight=1,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42)

xgbr.fit(X_train, y_train)
y_pred_xgb = xgbr.predict(X_val)

def evaluate(y_true, y_pred, name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"--- {name} ---")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R2:   {r2:.4f}\n")

evaluate(y_val, y_pred_lr, "Linear Regression")
evaluate(y_val, y_pred_xgb, "XGBoost")

final_predictions_log = xgbr.predict(X_test_final)
final_predictions = np.expm1(final_predictions_log)

submission = pd.DataFrame({"Id": test_df.index, "SalePrice": final_predictions})
submission.to_csv('submission.csv', index=False)
print("Submission file created: submission.csv")
