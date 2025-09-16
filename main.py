import pandas as pd
import matplotlib.pyplot as plt
import datetime
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX

#todo:Добавляем данные инфляции 20-ых в массив

infl_20 = []
file = open('Инфляция20.txt', encoding='utf-8')
kolvo_strok_20 = 0

for line in open('Инфляция20.txt', encoding='utf-8'):
    kolvo_strok_20 += 1

for i in range(kolvo_strok_20):
    infl_20.append((file.readline().strip('\n')))
infl_20 = list(map(float, infl_20))

#Создал даты для 20-ых

time_20 = []

n = 0
while n <= 9:
    a = 1
    while a <= 12:
        date_obj = datetime.datetime(int('200' + (str(n))), a, 1)
        time_20.append(date_obj)
        a += 1
    n += 1
n=0
while n <= 9:
    a = 1
    while a <= 12:
        date_obj = datetime.datetime(int('201' + (str(n))), a, 1)
        time_20.append(date_obj)
        a += 1
    n += 1
n=0
while n <= 4:
    a = 1
    while a <= 12:
        date_obj = datetime.datetime(int('202' + (str(n))), a, 1)
        time_20.append(date_obj)
        a += 1
    n += 1

# Объединил все в один DataFrame

time_20_1= pd.Series(time_20)

infl_20=pd.Series(infl_20)

table_all = pd.DataFrame({'year':time_20_1,'inf':infl_20})
# print(table_all)

# Создал Series для прогноза с датами
time_inf_20=[]
n = 5
while n < 10:
    a = 1
    while a <= 12:
        date_obj = datetime.datetime(int('202' + (str(n))), a, 1)
        time_inf_20.append(date_obj)
        a += 1
    n += 1
time_all=time_20+time_inf_20
time_all = pd.Series(time_all)
time_inf_20=pd.Series(time_inf_20)

ts=table_all['inf']
ls=table_all['year']


# Создал первый график изменения инфляции
# Задал размер графика
plt.figure(figsize=(12, 6))

# Построение линейчатого графика временного ряда
plt.plot(table_all['year'], table_all['inf'], label='Процент')

# Устанавил заголовки и легенду
plt.title('График изменения инфляции в период с 2000 по 2024 гг.')
plt.xlabel('Год')
plt.ylabel('Изменения значений процента')
plt.legend()
plt.show()

# Задал размер графика
plt.figure(figsize=(12, 6))

# Построение линейчатого графика временного ряда
plt.plot(table_all['year'], table_all['inf'], label='Процент', color='green', marker='o', markersize=7)

# Установил заголовки и легенду
plt.title('График изменения инфляции в период с 2000 по 2024 гг.')
plt.xlabel('Год')
plt.ylabel('Изменения значений процента')
plt.legend()
plt.show()


result = adfuller(table_all['inf'])
print('ADF Statistic:', result[0])
print('p-value:', result[1])


table_all = pd.DataFrame(table_all)
table_all=table_all.set_index('year')

plot_acf(table_all)
plot_pacf(table_all)
plt.show()


p, d, q = 1, 0, 0
P, D, Q, s = 1, 1, 1, 60

model = SARIMAX(table_all, order=(p, d, q), seasonal_order=(P, D, Q, s))
results = model.fit() # обучения модели машинного обучения

forecast_periods = 60
forecast = results.get_forecast(steps=forecast_periods)
forecast_mean = forecast.predicted_mean
forecast_ci = forecast.conf_int()

plt.figure(figsize=(12, 6))
plt.plot(table_all, label='Исторические значения')
plt.plot(forecast_mean, label='Прогноз', color='red')
plt.fill_between(forecast_ci.index, forecast_ci.iloc[:, 0], forecast_ci.iloc[:, 1], color='white')
plt.title("Прогноз измениния процента инфляции")
plt.xlabel("Год")
plt.ylabel("Измениение величины процента")
plt.legend()
plt.show()


#Атрибут get_forecast() объекта временного ряда может вычислить значения на указанное количество шагов.
 #forecast.predicted_mean — это среднее значение прогноза
# #Получение доверительных интервалов для прогноза

# #Доверительный интервал - это допустимое отклонение
# наблюдаемых значений от истинных. Размер этого
# допущения определяется исследователем с учетом
# требований к точности информации. Если увеличивается
# допустимая ошибка, размер выборки уменьшается, даже
# если уровень доверительной вероятности останется
# равным 95%.
# # #Todo: Строим четвертый график с прогнозом (ARMA)
# #
# p = 1  # Порядок авторегрессии (AR)
# d = 0  # Порядок разностей (d)
# q = 1  # Порядок скользящего среднего (MA)
# model_arima = sm.tsa.ARIMA(ts, order=(p, d, q)).fit()
#
# # Прогноз на 119 месяцев вперед
# forecast_horizon = 59
# forecast_arma = model_arima.predict(start=0, end=len(ts) + forecast_horizon)
#
# # Создание индекса для прогнозного периода
# forecast_index_arima = pd.date_range(start=ts.index[0], periods=len(forecast_arma))

# # Визуализация исторических данных и прогноза
# plt.figure(figsize=(12, 6))
# plt.plot(ls, ts, label='Исторические данные')
# plt.plot(time_all, forecast_arma, label='Прогноз ARIMA', color='red')
# plt.title('Прогнозирование временного ряда с использованием модели ARIMA')
# plt.xlabel('Дата')
# plt.ylabel('Продажи')
# plt.legend()
# plt.show()
#
