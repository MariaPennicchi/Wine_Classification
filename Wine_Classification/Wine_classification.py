import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings as wr
wr.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, precision_score, recall_score

df = pd.read_csv('wine/wine_data.csv')

#EDA

# Rename the columns for clarity
df.columns = ['Wine_class','Alcohol','Malic_acid','Ash','Alcalinity_of_ash','Magnesium','Total_phenols','Flavanoids','Nonflavanoid_phenols','Proanthocyanins','Color_intensity','Hue','OD280/OD315_of_diluted_wines','Proline']

# Display the DataFrame
print(df.head())
print(df.info())
print(df.shape)
pd.set_option('display.max_columns', None)
print(df.describe())
pd.reset_option('display.max_columns')

# Check if there are any duplicates
df = df.drop_duplicates()
print(df.shape)

# Check if the values of the classes to be predicted are in [1,3]
temp = np.all(df['Wine_class'].isin([1, 2, 3]))
if temp:
    print("Le classi hanno valori validi.")
else:
    print("Le classi non hanno valori validi.")

# Check if there are values that exceed law limits
temp = np.all((df['Alcohol'] > 10) & (df['Alcohol'] < 21))   #° alcol
if temp:
    print("Le gradazioni alcoliche rispettano i limiti di legge.")
else:
    print("Ci sono gradazioni alcoliche non valide (sotto 10 o sopra 21).")

temp = np.all(df['Ash'] > 1)  #g
if temp:
    print("Le ceneri rispettano i limiti di legge.")
else:
    print("Le ceneri non rispettano i limiti di legge (sotto 1).")

# Heatmap and feature dropping
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='Pastel2', linewidths=2)
plt.title('Correlation Heatmap')
plt.show()

df = df.drop('Alcohol',axis=1)
df = df.drop('Ash',axis=1)
df = df.drop('Alcalinity_of_ash',axis=1)
df = df.drop('Magnesium',axis=1)
df = df.drop('Proanthocyanins',axis=1)
df = df.drop('Color_intensity',axis=1)

plt.close()
sns.set_style("whitegrid")
sns.pairplot(df, hue="Wine_class", height=3)
plt.show()

df = df.drop('Total_phenols',axis=1)
df = df.drop('OD280/OD315_of_diluted_wines',axis=1)

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='Pastel2', linewidths=2)
plt.title('Correlation Heatmap')
plt.show()

# Find and correct the outliers whit the mean value of each gaussian, depending on the class of wine
sns.boxplot(x='Wine_class', y='Malic_acid', data= df)
plt.show()
df.loc[(df['Wine_class']==1) & (df['Malic_acid']>2.5), 'Malic_acid'] = df.loc[df['Wine_class']==1, 'Malic_acid'].quantile(0.50)
df.loc[(df['Wine_class']==2) & (df['Malic_acid']>3.5), 'Malic_acid'] = df.loc[df['Wine_class']==2, 'Malic_acid'].quantile(0.50)
sns.boxplot(x='Wine_class', y='Malic_acid', data= df)
plt.show()

sns.boxplot(x='Wine_class', y='Flavanoids', data= df)
plt.show()
df.loc[(df['Wine_class']==2) & (df['Flavanoids']>4), 'Flavanoids'] = df.loc[df['Wine_class']==2, 'Flavanoids'].quantile(0.50)
df.loc[(df['Wine_class']==3) & (df['Flavanoids']>1.5), 'Flavanoids'] = df.loc[df['Wine_class']==3, 'Flavanoids'].quantile(0.50)
sns.boxplot(x='Wine_class', y='Flavanoids', data= df)
plt.show()

sns.boxplot(x='Wine_class', y='Nonflavanoid_phenols', data= df)
plt.show()
df.loc[(df['Wine_class']==1) & (df['Nonflavanoid_phenols']>0.41), 'Nonflavanoid_phenols'] = df.loc[df['Wine_class']==1, 'Nonflavanoid_phenols'].quantile(0.50)
df.loc[(df['Wine_class']==3) & (df['Nonflavanoid_phenols']<0.2), 'Nonflavanoid_phenols'] = df.loc[df['Wine_class']==3, 'Nonflavanoid_phenols'].quantile(0.50)
sns.boxplot(x='Wine_class', y='Nonflavanoid_phenols', data= df)
plt.show()

sns.boxplot(x='Wine_class', y='Hue', data= df)
plt.show()
df.loc[(df['Wine_class']==2) & (df['Hue']>1.5), 'Hue'] = df.loc[df['Wine_class']==2, 'Hue'].quantile(0.50)
sns.boxplot(x='Wine_class', y='Hue', data= df)
plt.show()

sns.boxplot(x='Wine_class', y='Proline', data= df)
plt.show()
df.loc[(df['Wine_class']==2) & (df['Proline']>950), 'Proline'] = df.loc[df['Wine_class']==2, 'Proline'].quantile(0.50)
sns.boxplot(x='Wine_class', y='Proline', data= df)
plt.show()

# Histogram to evaluate the distribution of wine classes
plt.hist(df['Wine_class'], color = 'red', edgecolor = 'black', bins = int(180/5))
plt.title('Histogram of wine classes')
plt.xlabel('Values')
plt.ylabel('Sample')
plt.show()

# Final Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='Pastel2', linewidths=2)
plt.title('Correlation Heatmap')
plt.show()


#MODEL SELECTION,MODEL ASSESMENT AND TEST

# Divide samples and labels
X, y = df.drop('Wine_class', axis=1), df['Wine_class']

# Divide the data in train and test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle= True)

# Divide the data in train and development set
X_tr, X_dev, y_tr, y_dev = train_test_split(X_train, y_train, test_size=0.125, random_state=21, shuffle= True) #0.8 * 0.125 = 0.1

# Reset the index of the train and dev set
X_train.reset_index(drop=True, inplace=True)
X_test.reset_index(drop=True, inplace=True)
y_train.reset_index(drop=True,inplace=True)
y_test.reset_index(drop=True,inplace=True)
X_tr.reset_index(drop=True,inplace=True)
X_dev.reset_index(drop=True,inplace=True)
y_tr.reset_index(drop=True,inplace=True)
y_dev.reset_index(drop=True,inplace=True)

# Display the train set shape and head
print(X_tr.shape)
print(X_dev.shape)
print(X_tr.head(10))
print(y_tr.head(10))

# Normalization
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_tr = scaler.transform(X_tr)
X_dev = scaler.transform(X_dev)


#CLASSIFICATION

# Logistic Regression

# Model
model = LogisticRegression()
# Param
param_list = {"C":np.logspace(-3,3,7), "penalty":["l1","l2"]}
# GridCV
gridCV = GridSearchCV(estimator=model, param_grid=param_list, cv=5)
# Fit the model
gridCV.fit(X_tr, y_tr)
# Model Assesment
y_pred = gridCV.predict(X_dev)
score = f1_score(y_dev,y_pred,average='micro')
# Best estimator
print("Best estimator paramateres for Logistic Regression: ", gridCV.best_params_)
print("Mean validation score: ", gridCV.best_score_)
print("Development score: ", score)

# KNN Classifier

#Model
knn = KNeighborsClassifier()
#Param list
k_range = list(range(1,50))
param_list = dict(n_neighbors=k_range)
#GridCV
gridCV = GridSearchCV(estimator=knn, param_grid=param_list, cv=10)
#Fit the model
gridCV.fit(X_tr, y_tr)
#Model Assesment
y_pred = gridCV.predict(X_dev)
score = f1_score(y_dev,y_pred,average='micro')
#Print the best estimator
print("Best estimator parameter for KNN Classifier: ", gridCV.best_params_)
print("Mean validation score: ", gridCV.best_score_)
print("Development score: ", score)

# SVM Classifier

#Model
model = SVC()
#Param
param_list = {'C': [0.1, 1, 10, 100, 1000], 'gamma': [1, 0.1, 0.01, 0.001, 0.0001], 'kernel': ['rbf']}
#GridCV
gridCV = GridSearchCV(estimator=model, param_grid=param_list, cv=5)
#Fit the model
gridCV.fit(X_tr, y_tr)
#Model Assesment
y_pred = gridCV.predict(X_dev)
score = f1_score(y_dev,y_pred,average='micro')
#Parameter
print("Best estimator paramaters for SVC: ", gridCV.best_params_)
print("Mean validation score: ", gridCV.best_score_)
print("Development score: ", score)

# Naive Bayes

#Model
model = GaussianNB()
#Param
param_list = {'var_smoothing': np.logspace(0,-9, num=100)}
#GridCV
gridCV = GridSearchCV(estimator=model, param_grid=param_list, cv=5)
#Fit the model
gridCV.fit(X_tr, y_tr)
#Model Assesment
y_pred = gridCV.predict(X_dev)
score = f1_score(y_dev,y_pred,average='micro')
#Parameter
print("Best estimator paramaters for Gaussian NB: ", gridCV.best_params_)
print("Mean validation score: ", gridCV.best_score_)
print("Development score: ", score)

# MLP Classifier

#Model
nn = MLPClassifier()
#Param
param_list = {"hidden_layer_sizes": [1,55], "activation": ["identity", "logistic", "tanh", "relu"], "solver": ["lbfgs", "sgd", "adam"], "alpha": [0.00005,0.05]}
#GridCV
gridCV = GridSearchCV(estimator=nn, param_grid=param_list, cv=5)
#Fit the model
gridCV.fit(X_tr, y_tr)
#Model Assesment
y_pred = gridCV.predict(X_dev)
score = f1_score(y_dev,y_pred,average='micro')
#Print the best estimator
print("Best estimator parameters for MLP Classifier: ", gridCV.best_params_)
print("Mean validation score: ", gridCV.best_score_)
print("Development score: ", score)


# TEST ON THE BEST ESTIMATOR

#Model
model = GaussianNB(var_smoothing=0.02848035868435802)
#Fit the model
model.fit(X_train,y_train)
#Prediction of the test label by the best estimator
y_pred = model.predict(X_test)
#Score
score_acc = accuracy_score(y_test,y_pred)
score = f1_score(y_test,y_pred,average='micro')
score_p = precision_score(y_test,y_pred,average='micro')
score_r = recall_score(y_test,y_pred,average='micro')
print("Precision Score: {:.5f}".format(score_p))
print("Recall Score: {:.5f}".format(score_r))
print("Accuracy Score: {:.5f}".format(score_acc))
print("F1 Score: {:.5f}".format(score))

# Show the result with confusion matrix
conf_mat = confusion_matrix(y_test,y_pred)

# Heatmap of confusion_matrix
plt.figure(figsize=(10, 8))
sns.heatmap(conf_mat, annot=True, linewidths=2)
plt.title('GaussianNB Score: {}'.format(score))
plt.xlabel('Actual values')
plt.ylabel('Predicted values')
plt.show()
