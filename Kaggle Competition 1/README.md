# Kaggle Competition 1: FMI Anomaly Detection 2026-2027

Detectarea anomaliilor fara etichete: 234.385 de randuri, 37 de caracteristici.
Metrica: Average Precision.

| Notebook | Metoda | Scor public |
|---|---|---|
| `PCA_16.12.2026.ipynb` | PCA cu albire, scor = abaterea pe ultima componenta | 0.7297 |
| `PCA_2praguri_17.12.ipynb` | la fel, cu o curatare suplimentara inainte de PCA | **0.73204** |
| `familia_cea_mai_mare_18.12.ipynb` | directia anomaliilor (PCA + K-Means pe directii) | 0.687 |

- **PCA_16.12:** un prim PCA cu albire pe toate randurile da distanta Mahalanobis; se elimina cel mai extrem 1%, apoi PCA-ul este invatat doar pe randurile ramase, dar aplicat pe toate; scorul este abaterea pe ultima componenta, unde datele normale aproape nu variaza.
- **PCA_2praguri_17.12:** doua eliminari (cel mai extrem 1% dupa Mahalanobis, apoi inca 1% de pe ultima componenta); PCA-ul final este invatat fara ele si aplicat pe toate randurile; scorul se calculeaza la fel.
- **familia_cea_mai_mare_18.12:** K-Means pe directiile celor mai extreme randuri gaseste directia anomaliilor; scorul este mare pentru randurile aflate departe de centrul datelor, dar aproape de aceasta directie (si in acelasi sens).

`data.csv` si submisiile anterioare nu sunt incluse.
