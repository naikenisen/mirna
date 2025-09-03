#!/usr/bin/env python
# coding: utf-8

# In[2]:


import sklearn
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


# In[3]:


df = pd.read_csv("mirna.csv")


# In[4]:


df.shape


# In[5]:


df.head()


# In[6]:


df.tail()


# In[7]:


df.info()


# In[8]:


df.describe()


# In[9]:


df["statut"].value_counts()


# In[10]:


X = df.iloc[:,:-1]
y = df.iloc[:,-1]


# In[11]:


X.shape


# In[12]:


y.shape


# In[13]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test= train_test_split(X,y,random_state=99)


# In[14]:


from sklearn.ensemble import RandomForestClassifier


# In[15]:


from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=100)  # Keep 100 components
X_pca = pca.fit_transform(X_scaled)
pca = PCA(n_components=0.98)  # Retain 95% of the variance
X_pca = pca.fit_transform(X_scaled)
explained_variance = pca.explained_variance_ratio_
cumulative_variance = explained_variance.cumsum()

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
plt.plot(range(1,len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
plt.title('Cumulative Explained Variance by Principal Components')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid()
plt.show()
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Split the PCA-transformed data
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=100)

# Train a model
clf = RandomForestClassifier(class_weight='balanced', random_state=100)
clf.fit(X_train, y_train)

# Predict and evaluate
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy after PCA: {accuracy}')
from sklearn.model_selection import GridSearchCV


# In[22]:


from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Step 1: Split the PCA-transformed data
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.3, random_state=100)

# Step 2: Train a Linear SVM model
clf = SVC(kernel='linear', class_weight='balanced', random_state=10)
clf.fit(X_train, y_train)

# Step 3: Predict and evaluate
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy with Linear SVM after PCA: {accuracy}')


# In[18]:


from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 1: Normalize the data
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Step 2: Apply PCA to reduce dimensions
pca = PCA(n_components=0.98)  # Retain 98% of the variance
X_pca = pca.fit_transform(X_scaled)

# Step 3: Plot cumulative explained variance
explained_variance = pca.explained_variance_ratio_
cumulative_variance = explained_variance.cumsum()

plt.figure(figsize=(8, 6))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
plt.title('Cumulative Explained Variance by Principal Components')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid()
plt.show()

# Step 4: Split the PCA-transformed data
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=100)

# Step 5: Hyperparameter tuning for KNN using GridSearchCV
param_grid = {'n_neighbors': range(1, 21)}  # Test values from 1 to 20 neighbors
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)

# Step 6: Evaluate the best model
best_knn = grid_search.best_estimator_
y_pred = best_knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Print the best number of neighbors and accuracy
print(f'Best number of neighbors: {grid_search.best_params_["n_neighbors"]}')
print(f'Accuracy with KNN after GridSearch: {accuracy}')


# In[26]:


from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 1: Normalize the data
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Step 2: Split the data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=100)

# Step 3: Train a KNN model with a fixed number of neighbors
k = 5  # You can adjust this value
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)

# Step 4: Predict and evaluate
y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy with KNN (k={k}): {accuracy}')

# Optional: Evaluate for different values of k
k_values = range(1, 5)
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

# Step 5: Plot Accuracy vs. Number of Neighbors
plt.figure(figsize=(10, 6))
plt.plot(k_values, accuracies, marker='o', linestyle='--', color='b')
plt.title('Accuracy vs. Number of Neighbors (K)')
plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Accuracy')
plt.grid()
plt.show()


# In[33]:


from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 1: Normalize the data
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Step 2: Split the data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=100)

# Step 3: Train a Polynomial SVC model
degree = 3  # You can adjust the polynomial degree
svc = SVC(kernel='poly', degree=degree, class_weight='balanced', random_state=100)
svc.fit(X_train, y_train)

# Step 4: Predict and evaluate
y_pred = svc.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy with Polynomial SVC (degree={degree}): {accuracy}')

# Optional: Evaluate for different polynomial degrees
degrees = [2, 3, 4, 5]
accuracies = []

for d in degrees:
    svc = SVC(kernel='poly', degree=d, class_weight='balanced', random_state=100)
    svc.fit(X_train, y_train)
    y_pred = svc.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

# Step 5: Plot Accuracy vs. Polynomial Degree
plt.figure(figsize=(10, 6))
plt.plot(degrees, accuracies, marker='o', linestyle='--', color='b')
plt.title('Accuracy vs. Polynomial Degree')
plt.xlabel('Polynomial Degree')
plt.ylabel('Accuracy')
plt.grid()
plt.show()


# In[34]:


# Try RBF kernel
svc_rbf = SVC(kernel='rbf', class_weight='balanced', random_state=100)
svc_rbf.fit(X_train, y_train)
y_pred_rbf = svc_rbf.predict(X_test)
accuracy_rbf = accuracy_score(y_test, y_pred_rbf)
print(f'Accuracy with RBF SVC: {accuracy_rbf}')

# Try Sigmoid kernel
svc_sigmoid = SVC(kernel='sigmoid', class_weight='balanced', random_state=100)
svc_sigmoid.fit(X_train, y_train)
y_pred_sigmoid = svc_sigmoid.predict(X_test)
accuracy_sigmoid = accuracy_score(y_test, y_pred_sigmoid)
print(f'Accuracy with Sigmoid SVC: {accuracy_sigmoid}')


# In[35]:


svc_poly = SVC(kernel='poly', degree=4, C=1.0, coef0=1.0, class_weight='balanced', random_state=100)
svc_poly.fit(X_train, y_train)
y_pred_poly = svc_poly.predict(X_test)
accuracy_poly = accuracy_score(y_test, y_pred_poly)
print(f'Accuracy with Polynomial SVC (degree=4): {accuracy_poly}')


# In[37]:


from sklearn.feature_selection import RFE

# Use SVC as the base model
svc = SVC(kernel='linear', random_state=100)
selector = RFE(svc, n_features_to_select=10)  # Select top 10 features
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)

# Train the model with selected features
svc_poly = SVC(kernel='poly', degree=3, class_weight='balanced', random_state=100)
svc_poly.fit(X_train_selected, y_train)
y_pred_poly = svc_poly.predict(X_test_selected)
accuracy_poly = accuracy_score(y_test, y_pred_poly)
print(f'Accuracy with Polynomial SVC after feature selection: {accuracy_poly}')


# In[38]:


from sklearn.model_selection import cross_val_score

svc_poly = SVC(kernel='poly', degree=3, class_weight='balanced', random_state=100)
cv_scores = cross_val_score(svc_poly, X_scaled, y, cv=5)
print(f'Cross-validated accuracy: {cv_scores.mean()}')


# In[40]:


import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

# Étape 1 : Normalisation des données
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Étape 2 : Séparation des données
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=100)

# Étape 3 : Entraînement du modèle SVC Polynomial
degree = 3  # Tu peux ajuster le degré du polynôme
svc = SVC(kernel='poly', degree=degree, class_weight='balanced', random_state=100)
svc.fit(X_train, y_train)

# Étape 4 : Visualisation des frontières de décision
# Sélectionner seulement les 2 premières dimensions pour la visualisation
X_vis = X_scaled[:, :2]

# Création d'une grille de points pour tracer la frontière de décision
x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                     np.arange(y_min, y_max, 0.01))

# Prédiction sur la grille de points
Z = svc.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Tracer la frontière de décision
plt.figure(figsize=(10, 6))
plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.coolwarm)
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y, edgecolors='k', marker='o', cmap=plt.cm.coolwarm)
plt.title(f'Frontière de Décision SVC Polynomial (degree={degree})')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()


# In[ ]:




