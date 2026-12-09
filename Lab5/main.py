import numpy as np
import matplotlib.pyplot as plt

date =  np.random.multivariate_normal(mean = (5, 10, 2), cov = np.array([[3, 2, 2], [2, 10, 1], [2, 1, 2]]), size = 500)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(1, 1, 1, projection='3d')

ax.scatter(date[:, 0], date[:, 1], date[:, 2], alpha = 0.5)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
plt.show()

medie = np.mean(date, axis = 0)
date_centrate = date - medie
cov = date_centrate.T @ date_centrate / 500
EVD = np.linalg.eigh(cov)
print(EVD)

valori_proprii = EVD[0]
vectori_proprii = EVD[1]
valori_proprii = valori_proprii[::-1]
vectori_proprii = vectori_proprii[:, ::-1]

varianta_explained = valori_proprii / np.sum(valori_proprii)
varianta_cumulative = np.cumsum(varianta_explained)
componente = np.linspace(1, len(valori_proprii), len(valori_proprii))

plt.figure(figsize = (10, 8))
plt.bar(componente, varianta_explained, alpha = 0.7, label = 'Varianta individuala')
plt.step(componente, varianta_cumulative, where = 'mid', color = 'blue', label = 'Varianta cumulata')
plt.xticks(componente)
plt.xlabel('Componenta principala')
plt.ylabel('Proportia variantei')
plt.title('Varianta explicata individuala si cumulata')
plt.legend()
plt.show()

date_proiectate = date_centrate @ vectori_proprii
cp3 = date_proiectate[:, 2]
deviatie_3 = np.abs(cp3 - np.mean(cp3))

prag_3 = np.quantile(deviatie_3, 1 - 0.1)
anomalii_3 = deviatie_3 > prag_3

culori_3 = ['red' if a else 'blue' for a in anomalii_3]
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(1, 1, 1, projection='3d')
ax.scatter(date[:, 0], date[:, 1], date[:, 2], c = culori_3, s= 20,alpha = 0.5)
ax.set_title('Outlieri pe a 3-a componenta principala')
plt.show()

cp2 = date_proiectate[:, 1]
deviatie_2 = np.abs(cp2 - np.mean(cp2))

prag_2 = np.quantile(deviatie_2, 1 - 0.1)
anomalii_2 = deviatie_2 > prag_2

culori_2 = ['red' if a else 'blue' for a in anomalii_2]
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(1, 1, 1, projection = '3d')
ax.scatter(date[:, 0], date[:, 1], date[:, 2], c = culori_2, s= 20,alpha = 0.5)
ax.set_title('Outlieri pe a 2-a componenta principala')
plt.show()

date_normalizate = date_proiectate @ np.diag(1 / np.sqrt(valori_proprii))
centroid = np.mean(date_normalizate, axis = 0)
scoruri = np.sum((date_normalizate - centroid) ** 2, axis = 1)

prag_total = np.quantile(scoruri, 1 - 0.1)
anomalii_total = scoruri > prag_total

culori_total = ['red' if a else 'blue' for a in anomalii_total]
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(1, 1, 1, projection='3d')
ax.scatter(date[:, 0], date[:, 1], date[:, 2], c = culori_total, s= 20,alpha = 0.5)
ax.set_title('Outlieri pe toate compoenentele simultan')
plt.show()
