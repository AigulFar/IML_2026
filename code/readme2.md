Task 2 – High‑Dimensional Tabular Classification (L1 feature selection)
Что сделано:
2000 признаков, но только ~0.1% несут сигнал.
Применила логистическую регрессию с L1-штрафом (SGDClassifier, penalty='l1').
Подобрала гиперпараметры через GridSearchCV (alpha, eta0, class_weight).
Упаковала в Pipeline с StandardScaler – масштабирование на тесте автоматически.
Результат:
1998 признаков обнулено,  Accuracy на скрытом тесте - 0.8467,  F1-Class0: 0.8487, F1-Class1: 0.8446.