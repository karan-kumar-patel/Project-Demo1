import numpy as np
import pandas as pd
import sklearn 
data=pd.read_csv('student_marks_dataset.csv')
print(data.head())
print(data.info())
print(data.describe())
print(data.tail())
print(data.columns)
print(data.shape)

#data cleaning
print("======missing values======")
print(data.isnull().sum())

print("===duplicate values===")
print(data.duplicated().sum())

print(data.dtypes)
print(data.index)
for col in data:
    print(col) 


#MISSING VALUES HANDALING
#METHODE 1
columns=[
    'Sleep_Hours',
    'Assignments_Completed',
    'Attendance'
]
for col in columns:
    data[col]=data[col].fillna(data[col].median())
data.loc[data['Student_ID']=="S001",'Final_Marks'] =67   
# data['Sleep_Hours']=data['Sleep_Hours'].fillna(data['Sleep_Hours'].mean())
# print(data['Sleep_Hours'])
print("after handaling mising values")
print(data.isnull().sum())

print(data.duplicated().sum())
data=data.drop_duplicates()
print()
print("after droping duplicates values")

print(data.duplicated().sum())
#cleaned data save
data.to_csv('student_marks_cleaned.csv',index=False)
print("file save succesfully")

data=pd.read_csv('student_marks_cleaned.csv')
#EDA MAKING PLOTSTO ANALYS DATA
# import matplotlib.pyplot as plt
# import seaborn as sns
# plt.figure(figsize=(8,5))

# sns.scatterplot(
#     data=data,
#     x='Student_ID',
#     y='Final_Marks'
# )

# plt.title("study_hour vs final marks")
# plt.xlabel("study_hour")
# plt.ylabel("final_marks")
# # plt.tight_layout()
# plt.show()

#correlatin do variables ke bich me kitna relation ha ye batata ha
#+1=positive perfect,0=no linearrelation,-1=perfect negative
correlatin=data.corr(numeric_only=True)
print(correlatin)

# #heatmap
# plt.figure(figsize=(10,7))
# sns.heatmap(
#     correlatin,
#     annot=True,
#     cmap='coolwarm',
#     fmt='.2f'
# )

# plt.title("student marks correlation heatmap")
# plt.tight_layout()
# plt.show()

#correlation with targetvalu
correlatin=data.corr(numeric_only=True)
target_corr=correlatin['Final_Marks'].sort_values(ascending=False)
print("correlation with final markas")
print(target_corr)
#independent variables(feature)
x=data.drop(['Student_ID','Final_Marks'],axis=1)

y=data['Final_Marks']

print("features")
print(x.head())
print(x.shape)
print("target")
print(y.head())
print(y.shape)

#MODEL TRAINING 

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,
                                               test_size=0.2,
                                               random_state=42)

print("x_train:",x_train.shape)
print("x_test:",x_test.shape)

print("y_train:",y_train.shape)
print("y_test:",y_test.shape)

#linearregression
from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(x_train,y_train)
print("model training succesfully")

#model predicion
y_pred=model.predict(x_test)
#compare
result=pd.DataFrame({
    "Actual_marks":y_test.values,
    'predicted_result':y_pred.round(2)
})
print(result.head(10))
#MODEL EVALUATION (MODEL PERFORMENCE CHECK)
from sklearn.metrics import(
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np
#MAE
mae=mean_absolute_error(y_test,y_pred)
#mse
mse=mean_squared_error(y_test,y_pred)

#rmse
rmse=np.sqrt(mse)
#r2 score
r2=r2_score(y_test,y_pred)

print("MAE:",mae)
print("MSE:",mse)
print("RMSE:",rmse)
print("R2_SCORE:",r2)

#MODEL SAVE USING PICKEL
import pickle
with open("student_marks_prediction.pkl",'wb') as file:
    pickle.dump(model,file)
print("=======Model save succesfully=======")    