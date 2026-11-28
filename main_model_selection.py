import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LinearRegression,Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.svm import SVR

df=pd.read_csv('/Users/uttarankanungo/Desktop/1st_ml_model/housing.csv')
print(df)

df['income_cat']=pd.cut(df['median_income'],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])
print(df)

split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
for train_index,test_index in split.split(df,df['income_cat']):
    train_set=df.loc[train_index].drop('income_cat',axis=1)
    test_set=df.loc[test_index].drop('income_cat',axis=1)

print(train_set)

housing_feature=train_set.drop('median_house_value',axis=1)
housing_labels=train_set['median_house_value']

num_atr=housing_feature.drop('ocean_proximity',axis=1).columns.to_list()
#print(num_atr)
cat_atr=['ocean_proximity']

num_pipeline=Pipeline([('imputer',SimpleImputer(strategy='median')),
                       ('scaling',StandardScaler())])
cat_pipeline=Pipeline([('ohe',OneHotEncoder(handle_unknown='ignore'))])

full_pipeline=ColumnTransformer([('num',num_pipeline,num_atr),
                                 ('cat',cat_pipeline,cat_atr)])

final_housing_feature=full_pipeline.fit_transform(housing_feature)
# print(final_housing_feature)


#LinearRegression
model_lr=LinearRegression()
model_lr.fit(final_housing_feature,housing_labels)
lr_rmses=-cross_val_score(model_lr,final_housing_feature,housing_labels,scoring='neg_root_mean_squared_error',cv=10)
print(pd.Series(lr_rmses).describe())



#DecisionTreeRegressor
model_dt=DecisionTreeRegressor()
model_dt.fit(final_housing_feature,housing_labels)
dt_rmses=-cross_val_score(model_dt,final_housing_feature,housing_labels,scoring='neg_root_mean_squared_error',cv=10)
print(pd.Series(dt_rmses).describe())



#RandomForestRegressor
model_rf=RandomForestRegressor()
model_rf.fit(final_housing_feature,housing_labels)
rf_rmses=-cross_val_score(model_rf,final_housing_feature,housing_labels,scoring='neg_root_mean_squared_error',cv=10)
print(pd.Series(rf_rmses).describe())


model_svr=SVR()
model_svr.fit(final_housing_feature,housing_labels)
svr_rmses=-cross_val_score(model_svr,final_housing_feature,housing_labels,scoring='neg_root_mean_squared_error',cv=10)
print(pd.Series(svr_rmses).describe())

# model_lo=Lasso()
# model_lo.fit(final_housing_feature,housing_labels)
# lo_rmses=-cross_val_score(model_lo,final_housing_feature,housing_labels,scoring='neg_root_mean_squared_error',cv=10)
# print(pd.Series(lo_rmses).describe())
