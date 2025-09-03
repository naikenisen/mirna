import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
import random


df_mirna = pd.read_csv(r"C:\Users\in156281\Documents\base_HSPpathies\MIRNA\mirna.csv")



df_mirna.columns
print(df_mirna.shape)
#df_mirna.drop(df_mirna[df_mirna["statut"] ==2].index, inplace=True)
#df_mirna.drop(df_mirna[df_mirna["statut"] ==1].index, inplace=True)



df_mirna_2 = df_mirna[df_mirna["statut"] == 2]


indices = df_mirna_2.index.tolist()
random.shuffle(indices)
counter = 0
# Itération sur les indices mélangés
for i in indices:
    while counter <= 45 :
        df_mirna_2.drop(index=i)
        counter = counter + 1


print(df_mirna_2.shape())

# In[]
X = df_mirna.drop(["statut"], axis=1).copy()
y = df_mirna["statut"]




# In[dataset split]
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=5)
print('Train set:', X_train.shape)
print('Test set:', X_test.shape)

# In[Normaliser]
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X = scaler.fit_transform(X)
# In[validation curve]
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import validation_curve
model = GradientBoostingClassifier()
n_estimators = np.arange(1, 50)

train_score, val_score = validation_curve(
    GradientBoostingClassifier(),
    X_train, y_train,
    param_name='n_estimators', 
    param_range=n_estimators,
    cv=5
)
plt.plot(n_estimators, val_score.mean(axis=1), label='validation')
plt.plot(n_estimators, train_score.mean(axis=1), label='train')

plt.ylabel('score')
plt.xlabel('n_estimators')
plt.legend()
plt.show()
# In[learning curve]
from sklearn.model_selection import learning_curve
N, train_score, val_score = learning_curve(model, X_train, y_train,
                                           train_sizes=np.linspace(0.1, 1, 10), cv=5)
print(N)
plt.plot(N, train_score.mean(axis=1), label='train')
plt.plot(N, val_score.mean(axis=1), label='validation')
plt.xlabel('train_sizes')
plt.legend()
plt.show()
# In[gridsearch CV]
from sklearn.model_selection import GridSearchCV
param_grid = {'n_estimators': np.arange(1, 20),
              'criterion':['friedman_mse', 'squared_error']}
grid = GridSearchCV(GradientBoostingClassifier(), param_grid, cv=5)
grid.fit(X_train, y_train)
print(grid.best_params_)
print(grid.best_params_)
model = grid.best_estimator_


# In[testing model]
model.fit(X_train, y_train)
print('train score:', model.score(X_train, y_train))
print('test score:', model.score(X_test, y_test))

# In[confusion matrix plot]
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Setting up the figure and subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Confusion matrix on test set
y_pred_test = model.predict(X_test)
conf_matrix_test = confusion_matrix(y_test, y_pred_test)
disp_test = ConfusionMatrixDisplay(confusion_matrix=conf_matrix_test, display_labels=model.classes_)
disp_test.plot(ax=axes[0], cmap='Blues', colorbar=False)
axes[0].set_title("Confusion Matrix on Test Set", fontsize=14)

# Confusion matrix on train set
y_pred_train = model.predict(X_train)
conf_matrix_train = confusion_matrix(y_train, y_pred_train)
disp_train = ConfusionMatrixDisplay(confusion_matrix=conf_matrix_train, display_labels=model.classes_)
disp_train.plot(ax=axes[1], cmap='Blues', colorbar=False)
axes[1].set_title("Confusion Matrix on Train Set", fontsize=14)

# Adjust layout and save the figure
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=300, bbox_inches='tight')
plt.show()


