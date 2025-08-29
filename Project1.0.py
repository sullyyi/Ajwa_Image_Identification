import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.linear_model import LinearRegression

df = pd.read_csv("Embedded images - Inception V3.csv")
df = df.iloc[2:].copy() #drop metadata rows
#convert all numeric feature columns from strings to floats
numeric_columns = [col for col in df.columns if col.startswith('n')]
df[numeric_columns] = df[numeric_columns].astype(float)

#keep only useful numeric features and target label column
df = df[numeric_columns + ['category']]
df.reset_index(drop=True, inplace=True) #reset indexing

#count dates
counts = df['category'].value_counts()
print(counts)

#encode labels for ajwa or medjool
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['category'])

#standardize features
X = df.drop(columns=['category'])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
#cross-validation
cv = StratifiedKFold(n_splits=10, shuffle=True)

#regularization and timing comparison
C_values = [0.1, 1, 10]
svm_results = []
linreg_results = []
#track times
for c in C_values:
    svm_times = []
    linreg_times = []
    svm_scores = []
    linreg_scores = []
    for train_idx, test_idx in cv.split(X_scaled, y):
        X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        #train svm
        svm = LinearSVC(C=c, max_iter=1000)
        start = time.time()
        svm.fit(X_train, y_train)
        svm_times.append(time.time() - start)
        svm_scores.append(svm.score(X_test, y_test))
        #train linear regression
        linreg = LinearRegression()
        start = time.time()
        linreg.fit(X_train, y_train)
        linreg_times.append(time.time() - start)
        y_pred_linreg = linreg.predict(X_test) #y_pred_linreg becomes float point numbers
        y_pred_linreg = np.where(y_pred_linreg < 0.5, 0, 1) #<0.5 is ajwa, >0.5 is medjool
        linreg_accuracy = np.mean(y_pred_linreg == y_test)
        linreg_scores.append(linreg_accuracy)
    svm_results.append((c, np.mean(svm_scores), np.mean(svm_times)))
    linreg_results.append((c, np.mean(linreg_scores), np.mean(linreg_times)))

#print model results for each C
print("SVM Regularization & Timing:")
for c, acc, time_taken in svm_results:
    print(f"  C={c}: Accuracy = {acc:.4f}, Avg Time = {time_taken:.4f} sec")

print("\nLinear Regression & Timing:")
for c, acc, time_taken in linreg_results:
    print(f"  C={c}: Accuracy = {acc:.4f}, Avg Time = {time_taken:.4f} sec")

#capture change over iterations
iteration_values = list(range(100, 2100, 200))
svm_scores_list = []
linreg_scores_list = []
for iters in iteration_values:
    svm_model = LinearSVC(C=1.0, max_iter=iters)
    linreg_model = LinearRegression()
    svm_score = np.mean([
        svm_model.fit(X_scaled[train], y[train]).score(X_scaled[test], y[test])
        for train, test in cv.split(X_scaled, y)
    ])
    linreg_score = np.mean([
        np.mean(
            np.where(linreg_model.fit(X_scaled[train], y[train]).predict(X_scaled[test]) < 0.5, 0, 1)
            == y[test]
        )
        for train, test in cv.split(X_scaled, y)
    ])
    svm_scores_list.append(svm_score)
    linreg_scores_list.append(linreg_score)

#plotting
plt.figure(figsize=(10, 6))
plt.plot(iteration_values, svm_scores_list, marker='o', label='Linear SVM')
plt.plot(iteration_values, linreg_scores_list, marker='s', label='Linear Regression')
plt.title('Model Accuracy vs. Iterations')
plt.xlabel('max_iter')
plt.ylabel('Cross-Validation Accuracy')
plt.ylim(0.9, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
