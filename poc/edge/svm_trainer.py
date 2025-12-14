import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
import joblib

df = pd.read_csv('kaggle_data.csv')
pos = df[df['label'] == 1]
neg = df[df['label'] == 0]

#EDA
#plt.scatter(pos['total_distance'], pos['y_amp'], label='pos', alpha=0.5)
#plt.scatter(neg['total_distance'], neg['y_amp'], label='neg', alpha=0.5)
#plt.legend()
#plt.xlabel('total_distance')
#plt.ylabel('y_amp')
#plt.show()

X = df[['x_amp', 'total_distance', 'mean_optical_flow', 'motion_pixel_ratio']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=0)

model = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(C=1, gamma=1, kernel='rbf', random_state=1))
    ])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

filename = "edge_svm.pkl"
joblib.dump(model, filename)

