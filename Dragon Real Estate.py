#!/usr/bin/env python
# coding: utf-8

# ## Dragon Real Estate Price Predictor
# 

# In[1]:


import pandas as pd


# In[2]:


housing = pd.read_csv("Data.csv")


# In[3]:


housing.head()


# In[4]:


housing.info()


# In[5]:


housing['CHAS'].value_counts()


# In[6]:


housing.describe()


# In[7]:


#get_ipython().run_line_magic('matplotlib', 'inline')


# In[8]:


#import matplotlib.pyplot as plt
#housing.hist(bins=50, figsize=(20, 15))


# ## Train - Test splitting

# In[9]:


# for learning purposes
import numpy as np
def split_train_test(data, test_ratio):
    np.random.seed(42)
    shuffled = np.random.permutation(len(data))
    print(shuffled)
    test_set_size = int(len(data) * test_ratio)
    test_indices = shuffled[:test_set_size]
    train_indices = shuffled[test_set_size:]
    return data.iloc[train_indices], data.iloc[test_indices]


# In[10]:


train_set, test_set = split_train_test(housing, 0.2)


# In[11]:


print(f"Rows in train set : {len(train_set)}\nRows in test set : {len(test_set)}\n")


# In[12]:


from sklearn.model_selection import train_test_split
train_set, test_set = train_test_split(housing, test_size=0.2, random_state=42)
print(f"Rows in train set : {len(train_set)}\nRows in test set : {len(test_set)}\n")


# In[13]:


from sklearn.model_selection import StratifiedShuffleSplit
split = StratifiedShuffleSplit (n_splits = 1, test_size = 0.2, random_state = 42)
for train_index, test_index in split.split(housing, housing['CHAS']):
    strat_train_set = housing.loc[train_index]
    strat_test_set = housing.loc[test_index]


# In[14]:


strat_test_set['CHAS'].value_counts()


# In[15]:


strat_train_set['CHAS'].value_counts()


# In[16]:


housing = strat_train_set.copy()


# ## Looking for Correlations

# In[17]:


corr_matrix = housing.corr()
corr_matrix['MEDV'].sort_values(ascending = False)


# In[18]:


from pandas.plotting import scatter_matrix
attributes = ["MEDV", "RM", "ZN", "LSTAT"]
scatter_matrix(housing[attributes], figsize = (12,8))


# In[19]:


housing.plot(kind="scatter", x="RM", y="MEDV", alpha = 0.8)


# ## Trying Out Attribute Combinations

# In[20]:


housing["TAXRM"] = housing['TAX']/housing['RM']


# In[21]:


housing.head()


# In[22]:


corr_matrix = housing.corr()
corr_matrix['MEDV'].sort_values(ascending = False)


# In[23]:


housing.plot(kind="scatter", x="TAXRM", y="MEDV", alpha = 0.8)


# In[24]:


housing = strat_train_set.drop("MEDV", axis=1)
housing_labels = strat_train_set["MEDV"].copy()


# ## Missing Attributes

# In[25]:


# To take care of missing attributes, you have three options:
#     1. Get rid of the missinf data points
#     2. Get rid of the whol attribute
#     3. Set the value to 0, mean or median


# In[26]:


a = housing.dropna(subset=['RM']) #Option 1
a.shape


# In[27]:


housing.drop("RM", axis = 1).shape #Option 2
#Note that there is no RM column and original housing dataframe will remain unchanged


# In[28]:


median = housing["RM"].median() #Compute median for option 3


# In[29]:


housing["RM"].fillna(median) #option 3
# Note that original housing dataframe will remain unchanged


# In[30]:


housing.shape


# In[31]:


housing.describe()


# In[32]:


from sklearn.impute import SimpleImputer
imputer = SimpleImputer (strategy = "median")
imputer.fit(housing)


# In[33]:


imputer.statistics_


# In[34]:


X = imputer.transform(housing)


# In[35]:


housing_tr = pd.DataFrame(X, columns = housing.columns)


# In[36]:


housing_tr.describe()


# ## Scikit-Learn Design

# Primarily, there types of objects
# 1. Estimators - It estimates some parameters based on a dataset. eg. imputer. It has a fit method and transform method. Fit method fits the dataset and calculates internal parameters
# 2. Transformers - It takes inpute and returns output based on the learnings from fit(). It also has a convenience function called fit_transform() which fits and then transforms.
# 3. Predictors - LinearRegression is an example of predictor. fit() and predict() are two common functions. It also gives score() function which will evaluate the predictions.

# ## Feature Scaling

# Two types of feature scaling method. Primarily, 
# 1. Min-max scaling (Normalization) : (value-min)\(max-min) SkLearn provides a class called MinMaxScaler for this.
# 2. Standardization : (value-min)\standard deviation Sklearn provides a class called Standard scaler for this.

# ## Creating a pipeline

# In[37]:


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
my_pipeline = Pipeline ([
    ('imputer', SimpleImputer(strategy = "median")),
    # ....... add as many as you want in your pipeline
    ('std_scaler', StandardScaler()),
     ])


# In[38]:


housing_num_tr = my_pipeline.fit_transform(housing)


# In[39]:


housing_num_tr.shape


# ## Selecting a Desired Model for Dragon Real Estates

# In[40]:


from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
#model = LinearRegression()
#model = DecisionTreeRegressor()
model = RandomForestRegressor(random_state=42)
model.fit(housing_num_tr, housing_labels)


# In[41]:


some_data = housing.iloc[:5]


# In[42]:


some_labels = housing_labels.iloc[:5]


# In[43]:


prepared_data = my_pipeline.transform(some_data)


# In[44]:


model.predict(prepared_data)


# In[45]:


list(some_labels)


# ## Evaluating The Model

# In[46]:


from sklearn.metrics import mean_squared_error
housing_predictions = model.predict(housing_num_tr)
mse = mean_squared_error(housing_labels, housing_predictions)
rmse = np.sqrt(mse)


# In[47]:


rmse


# ## Using better evaluation technique - Cross Validation

# In[48]:


from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, housing_num_tr, housing_labels, scoring = "neg_mean_squared_error", cv=10)
rmse_scores = np.sqrt(-scores)


# In[49]:


rmse_scores


# In[50]:


def print_scores(scores):
    print("Scores :", scores)
    print("Mean :", scores.mean())
    print("Standard Deviation: ", scores.std())


# In[51]:


print_scores(rmse_scores)


# ## Saving the model

# In[53]:


from joblib import dump, load
dump(model, 'Dragon.joblib')


# ## Testing the model on test data

# In[57]:


X_test = strat_test_set.drop("MEDV", axis =1)
Y_test = strat_test_set["MEDV"].copy()
X_test_prepared = my_pipeline.transform(X_test)
final_predictions = model.predict(X_test_prepared)
final_mse = mean_squared_error(Y_test, final_predictions)
final_rmse = np.sqrt(final_mse)
#print (final_predictions, list(Y_test))


# In[55]:


print("Final RMSE:", final_rmse)


# In[61]:


prepared_data[0]


# ## Using the model

# In[62]:


from joblib import dump,load
import numpy as np
model = load('Dragon.joblib')
features = np.array([[-0.43942006,  3.12628155, -1.12165014, -0.27288841, -1.42262747,
       -0.239959  , -1.31238772,  2.61111401, -1.0016859 , -0.5778192 ,
       -0.97491834,  0.41164221, -0.86091034]])
prediction = model.predict(features)
print("Predicted House Price:", prediction[0])


# In[ ]:




