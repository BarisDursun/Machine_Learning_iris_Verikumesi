#iris veri kümesi yaprağın özelliğinde yaprağın türünü bulamaya yarar
# en başarılı algoritma  yontemini ve modifikasyonunu bulucaz
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

veriler = pd.read_excel("Iris.xls") #excel dosyası okuma
print(veriler)

x = veriler.iloc[:,0:4].values #bağımsız değişkenler
y = veriler.iloc[:,4:].values #bağımlı değişken
print(x)
print(y)


#verilerin egitim ve test icin bolunmesi:
from sklearn.model_selection import train_test_split

x_train, x_test,y_train,y_test = train_test_split(x,y,test_size=0.33, random_state=0)



#verilerin olceklenmesi:
from sklearn.preprocessing import StandardScaler

sc=StandardScaler()
X_train = sc.fit_transform(x_train) #fit_transform olur çünlü öğren ve kullan anlamı taşır
X_test = sc.transform(x_test)


#Logistic Regression:
from sklearn.linear_model import LogisticRegression
logr = LogisticRegression(random_state=0)
logr.fit(X_train, y_train.ravel())

y_pred = logr.predict(X_test)
print(y_pred)
print(y_test)


#Confision Matrix ve Siniflandirma Sablonu:
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred)
print("LNR")
print(cm)



#Kn en yakin komsu:
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=3, metric='minkowski')
knn.fit(X_train, y_train.ravel())
y_pred = knn.predict(X_test)

cm = confusion_matrix(y_test,y_pred)
print('KNN')
print(cm) # 2 false




#Suport Vector Clasificatiy:
from sklearn.svm import SVC

svc = SVC(kernel='rbf')
svc.fit(X_train, y_train.ravel())

y_pred = svc.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print('SVC')
print(cm)  #48-2 rbf   poly 44-6



#Naive Bayers(koşulllu olasılık):
from sklearn.naive_bayes import GaussianNB

gnb = GaussianNB()
gnb.fit(X_train, y_train.ravel())
y_pred = gnb.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print('GNB')
print(cm)   #48-2



#Desicion Tree(clasification için uygun):
from sklearn.tree import DecisionTreeClassifier

dtc = DecisionTreeClassifier(criterion='gini')   #paremetre vermessek "gini" kullanır
dtc.fit(X_train, y_train.ravel())
y_pred = dtc.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print('DTC')
print(cm)   #entropy 48-2   gini 49-1




#Random Forest Classifier:
from sklearn.ensemble import RandomForestClassifier

rfc = RandomForestClassifier(n_estimators=6, criterion='gini')  #desicion tree deki gibi criterion---10 alt ağaç sayısı
rfc.fit(X_train, y_train.ravel())

y_pred = rfc.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
print('RFC')
print(cm)    # 10 entropy 49-1   6 gini 49-1


#sonuc:
#en iyi tahminler DTC ve RFC de çıktı  49-1
