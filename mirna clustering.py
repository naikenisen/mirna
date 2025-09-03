#!/usr/bin/env python
# coding: utf-8

# In[133]:


import sklearn
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


# In[134]:


# Load the CSV file into a pandas DataFrame
df = pd.read_csv('exomel.csv')

# Extract the two columns and convert them to a numpy array
X = df[['pdl1', 'hsp70']].values

# Show the shape of the resulting array
print("Shape of X:", X.shape)

# Display the first 5 rows for verification
print("First 5 rows of X:")
print(X[:5])


# In[135]:


plt.scatter(X[:,0], X[:,1])


# In[140]:


from sklearn.cluster import KMeans
inertia = []
K_range = range(1, 20)
for k in K_range:
    model = KMeans(n_clusters=k).fit(X)
    inertia.append(model.inertia_)

plt.plot(K_range, inertia)
plt.xlabel('nombre de clusters')
plt.ylabel('Cout du modele (Inertia)')


# In[141]:


model = KMeans(n_clusters=2)
model.fit(X)
model.predict(X)
plt.scatter(X[:,0], X[:,1], c=model.predict(X))
plt.scatter(model.cluster_centers_[:,0], model.cluster_centers_[:,1], c='r')
model.score(X)

