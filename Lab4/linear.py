from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import matplotlib.pyplot as plt

x_ant, x_test, y_ant, y_test = generate_data(n_train = 300, n_test = 200, n_features = 3, contamination=0.15, offset=1)

clf = OCSVM(kernel = 'linear', contamination = 0.15)
clf.fit(x_ant)
pred_test_labeluri = clf.predict(x_test)
pred_test_scoruri = clf.decision_function(x_test)

scor_ba = balanced_accuracy_score(y_test, pred_test_labeluri)
scor_roc_auc = roc_auc_score(y_test, pred_test_scoruri)

print(scor_ba)
print(scor_roc_auc)

pred_ant_labeluri = clf.predict(x_ant)

fig, axe = plt.subplots(2, 2, figsize=(10, 10), subplot_kw={'projection': '3d'})

axe[0, 0].scatter(x_ant[y_ant == 0, 0], x_ant[y_ant == 0, 1], x_ant[y_ant == 0, 2], c='blue', label='Inliers')
axe[0, 0].scatter(x_ant[y_ant == 1, 0], x_ant[y_ant == 1, 1], x_ant[y_ant == 1, 2], c='red', label='Outliers')
axe[0, 0].set_title("Train - Real")
axe[0, 0].legend()

axe[0, 1].scatter(x_ant[pred_ant_labeluri == 0, 0], x_ant[pred_ant_labeluri == 0, 1], x_ant[pred_ant_labeluri == 0, 2], c='blue', label='Inliers')
axe[0, 1].scatter(x_ant[pred_ant_labeluri == 1, 0], x_ant[pred_ant_labeluri == 1, 1], x_ant[pred_ant_labeluri == 1, 2], c='red', label='Outliers')
axe[0, 1].set_title("Train - Prezis")
axe[0, 1].legend()

axe[1, 0].scatter(x_test[y_test == 0, 0], x_test[y_test == 0, 1], x_test[y_test == 0, 2], c='blue', label='Inliers')
axe[1, 0].scatter(x_test[y_test == 1, 0], x_test[y_test == 1, 1], x_test[y_test == 1, 2], c='red', label='Outliers')
axe[1, 0].set_title("Test - Real")
axe[1, 0].legend()

axe[1, 1].scatter(x_test[pred_test_labeluri == 0, 0], x_test[pred_test_labeluri == 0, 1], x_test[pred_test_labeluri == 0, 2], c='blue', label='Inliers')
axe[1, 1].scatter(x_test[pred_test_labeluri == 1, 0], x_test[pred_test_labeluri == 1, 1], x_test[pred_test_labeluri == 1, 2], c='red', label='Outliers')
axe[1, 1].set_title("Test - Prezis")
axe[1, 1].legend()

fig.suptitle('OCSVM cu kernel linear')
plt.tight_layout()
plt.show()

#La offset=10 (implicit), ambele merg perfect pentru ca punctele normale sunt izolate intr-un colt si pot fi
#separate printr-un simplu plan. La offset mic (ex. offset=1), outlierii inconjoara norul normal:
#linear greseste deoarece taie spatiul doar printr-un plan drept, pe cand RBF izoleaza zona normala intr-o bula stransa.

