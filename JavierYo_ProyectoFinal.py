import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import durbin_watson    # Paso 19
from statsmodels.stats.diagnostic import het_breuschpagan # Paso 20
import scipy.stats as stats                              # Paso 21 (QQ-plot)

# Cargar datos
df = pd.read_excel(r"C:\Users\jasso\Downloads\Ejercicio4_INEGI_CLEAN_Javier.xlsx")

# Extraer año de fecha_alta
df["año_alta"] = pd.to_datetime(df["fecha_alta"]).dt.year
df = df.dropna(subset=["año_alta", "latitud", "per_ocu"])

# Separar variables
X = df[["año_alta", "latitud"]]
y = df["per_ocu"]

print("\n*** ETAPA O FASE 1 Entrenar el modelo ***")
# Paso 1 Calcular las tres medias
media_x1 = X["año_alta"].mean()
media_x2 = X["latitud"].mean()
media_y  = y.mean()
print("\nMPaso 1 Calcular las tres medias")
print("Media X1:", media_x1)
print("Media X2:", media_x2)
print("Media Y:", media_y)

# Agregar constante para calcular "a"
X_const = sm.add_constant(X)

# Pasos 2, 3 y 4 OLS calcula internamente las desviaciones y cuadrados para obtener los coeficientes
modelo = sm.OLS(y, X_const).fit()

# Pasos 5, 6 y 7 Obtener b1, b2 y a
a  = modelo.params["const"]
b1 = modelo.params["año_alta"]
b2 = modelo.params["latitud"]
print("\na:", a)
print("b1:", b1)
print("b2:", b2)

# Paso 8 Ecuación final
print(f"\nY = {a:.2f} + {b1:.2f}*X1 + {b2:.2f}*X2")

# Paso 9 Predicciones con la ecuación
print("\n*** ETAPA O FASE 4 Predecir ***")
predicciones = modelo.predict(X_const)
print("\nPaso 9 Predicciones con la ecuación (primeras 10):")
print(predicciones.values[:10])

print("\nPaso 9 Predicciones para los tres casos solicitados:")
nuevos_casos = pd.DataFrame({
    "año_alta": [2010, 2015, 2020],
    "latitud":  [21.88, 22.14, 21.86]
})
nuevos_casos_const = sm.add_constant(nuevos_casos, has_constant="add")
predicciones_nuevas = modelo.predict(nuevos_casos_const)
print(f" anio_alta=2010, latitud=21.88 -> per_ocu predicho = {predicciones_nuevas.iloc[0]:.2f}")
print(f" anio_alta=2015, latitud=22.14 -> per_ocu predicho = {predicciones_nuevas.iloc[1]:.2f}")
print(f" anio_alta=2020, latitud=21.86 -> per_ocu predicho = {predicciones_nuevas.iloc[2]:.2f}")

print("\n*** ETAPA O FASE 5 Evaluar ***")
# Paso 11 Residuales
residuales = y - predicciones
print("\nPaso 11 Primeros 10 residuales:")
print(residuales.values[:10])
print(f"\nPaso 12 Desviación estándar de residuales : {residuales.std():.4f}")

# Paso 13 Correlación de Pearson
print("\nCorrelación de Pearson:")
print(df[["año_alta", "latitud", "per_ocu"]].corr())

# Paso 14 R²
print(f"\nPaso 14 R² : {modelo.rsquared:.6f}")

# Paso 15 RMSE
rmse = np.sqrt(mean_squared_error(y, predicciones))
print(f"Paso 15 RMSE : {rmse:.4f}")

# Pasos 16-17 Resumen completo del modelo
print("\nPasos 16-17 Resumen del modelo:")
print("\n")
print(modelo.summary())

print("\n*** ETAPA O FASE 6 Diagnosticar ***")
# Paso 18 Linealidad: gráfica residuos vs predichos  (sin plt.show() individual)
print("\nPaso 18 Gráfica de linealidad: residuos vs valores predichos")

# Paso 19 Durbin-Watson (independencia de residuos)
dw = durbin_watson(residuales)
print(f"\nPaso 19  Durbin-Watson : {dw:.4f}")
if 1.5 <= dw <= 2.5:
    print("  -> Los residuos son independientes, el supuesto se cumple")
else:
    print("  -> Los residuos NO son independientes, el supuesto falla")

# Paso 20 Breusch-Pagan (homocedasticidad)
bp_test = het_breuschpagan(residuales, X_const)
print(f"\nPaso 20  P-value Breusch-Pagan : {bp_test[1]:.6f}")
if bp_test[1] > 0.05:
    print("  -> Hay homocedasticidad, el supuesto se cumple")
else:
    print("  -> Hay heterocedasticidad, el supuesto falla")

# Paso 21 QQ-plot normalidad de residuos
print("\nPaso 21  QQ-plot: normalidad de residuales")

# Paso 10 Dashboard de las 4 gráficas juntas, se ejecuta DESPUÉS del paso 21
print("\nPaso 10  Dashboard de gráficas (2x2)")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Dashboard MLM | INEGI | año_alta + latitud ~ per_ocu", fontsize=14, fontweight="bold")

# Gráfica 1 (arriba izquierda): Residuos vs Predichos  [Paso 18]
axes[0, 0].scatter(predicciones, residuales, color='steelblue', alpha=0.3, s=10)
axes[0, 0].axhline(y=0, color='red', linestyle='--')
axes[0, 0].set_xlabel("Valores predichos (per_ocu)")
axes[0, 0].set_ylabel("Residuales")
axes[0, 0].set_title("Paso 18 | Residuos vs Predichos")

# Gráfica 2 (arriba derecha): QQ-plot  [Paso 21]
stats.probplot(residuales, dist="norm", plot=axes[0, 1])
axes[0, 1].set_title("Paso 21 | QQ-plot de residuales")

# Gráfica 3 (abajo izquierda): Dispersión año_alta vs per_ocu
axes[1, 0].scatter(df["año_alta"], y, color='steelblue', edgecolor='white', alpha=0.5, s=10)
axes[1, 0].set_xlabel("año_alta (X1)")
axes[1, 0].set_ylabel("per_ocu")
axes[1, 0].set_title("Dispersión: año_alta vs per_ocu")

# Gráfica 4 (abajo derecha): per_ocu real vs predicho
axes[1, 1].scatter(y, predicciones, color='mediumseagreen', alpha=0.3, s=10)
axes[1, 1].plot([y.min(), y.max()], [y.min(), y.max()], color='red', linestyle='--')
axes[1, 1].set_xlabel("per_ocu real")
axes[1, 1].set_ylabel("per_ocu predicho")
axes[1, 1].set_title("Real vs Predicho")

plt.tight_layout()
plt.savefig(r"C:\Users\jasso\Downloads\dashboard_Jasso.png", dpi=150, bbox_inches='tight')
print("Dashboard guardado como: dashboard_Jasso.png")
plt.show()