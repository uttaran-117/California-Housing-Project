import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error

model_file='model.pkl'
pipeline_file='pipeline.pkl'

def build_pipeline(num_atr,cat_atr):
    num_pipeline=Pipeline([('imputer',SimpleImputer(strategy='median')),
                       ('scaling',StandardScaler())])
    cat_pipeline=Pipeline([('ohe',OneHotEncoder(handle_unknown='ignore'))])

    full_pipeline=ColumnTransformer([('num',num_pipeline,num_atr),
                                 ('cat',cat_pipeline,cat_atr)])
    return full_pipeline



if not os.path.exists(model_file):
    df=pd.read_csv('/Users/uttarankanungo/Desktop/1st_ml_model/housing.csv')
    df['income_cat']=pd.cut(df['median_income'],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])
    split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
    for train_index,test_index in split.split(df,df['income_cat']):
        train_set=df.loc[train_index].drop('income_cat',axis=1)
        test_set=df.loc[test_index].drop('income_cat',axis=1)

    housing_feature=train_set.drop('median_house_value',axis=1)
    test_features=test_set.drop('median_house_value',axis=1)
    test_labels=test_set['median_house_value']
    test_features.to_csv('input_housing.csv',index=False)
    housing_labels=train_set['median_house_value']

    num_atr=housing_feature.drop('ocean_proximity',axis=1).columns.to_list()
    cat_atr=['ocean_proximity']

    pipeline=build_pipeline(num_atr,cat_atr)
    final_housing_feature=pipeline.fit_transform(housing_feature)


    model=RandomForestRegressor()
    model.fit(final_housing_feature,housing_labels)
    joblib.dump(model,model_file)
    joblib.dump(pipeline,pipeline_file)
    
    print('Model Training Done')

else:

    model=joblib.load(model_file)
    pipeline=joblib.load(pipeline_file)

    input_data=pd.read_csv('input_housing.csv')
    tarnsformed_input=pipeline.transform(input_data)
    prediction=model.predict(tarnsformed_input)

    input_data['median_house_value']=prediction
    input_data.to_csv('output_housing.csv',index=False)

    

    print('Interference Complete, Results saved to output_housing.csv')





