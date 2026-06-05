import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="ML Dashboard - Регрессия отказов", layout="wide")

# ------------------- ЗАГРУЗКА МОДЕЛЕЙ -------------------
@st.cache_resource
def load_models():
    models = {}
    
    sklearn_files = [
        ("ML1_LR.pkl", "Logistic Regression"),
        ("ML4_Bagging.pkl", "Random Forest"),
        ("ML5_Stacking.pkl", "Stacking"),
        ("ML6_NN.keras", "Neuroal Network")
    ]
    
    for file_name, model_name in sklearn_files:
        try:
            with open(file_name, "rb") as f:
                models[model_name] = pickle.load(f)
        except:
            pass
    
    try:    
        from xgboost import XGBRegressor
        xgb = XGBRegressor()
        xgb.load_model("ML2_XGB.json")
        models["XGBoost"] = xgb
    except:
        pass
    
    try:
        from catboost import CatBoostRegressor
        cat = CatBoostRegressor()
        cat.load_model("ML3_CatBoost.cbm")
        models["CatBoost"] = cat
    except:
        pass
    
    return models

models = load_models()

def calculate_metrics(y_true, y_pred):
    """Рассчитывает метрики качества регрессии"""
    metrics = {
        'r2': r2_score(y_true, y_pred),
        'mae': mean_absolute_error(y_true, y_pred),
        'mse': mean_squared_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred))
    }
    return metrics

def prepare_features_as_array(type_, air_temp, process_temp, rotational_speed, torque, tool_wear):
    type_h = 1 if type_ == 'H' else 0
    type_l = 1 if type_ == 'L' else 0
    type_m = 1 if type_ == 'M' else 0
    
    features = np.array([[
        air_temp,          
        process_temp,      
        rotational_speed,   
        torque,             
        tool_wear,         
        0,                 
        0,                 
        0,                 
        0,
        0,
        type_h,
        type_l,
        type_m 
    ]])
    
    return features

def prepare_dataframe_for_prediction(df):
    features_list = []
    
    for idx, row in df.iterrows():
        type_ = row['Type']
        type_h = 1 if type_ == 'H' else 0
        type_l = 1 if type_ == 'L' else 0
        type_m = 1 if type_ == 'M' else 0
        
        features = [
            row['Air temperature [K]'],
            row['Process temperature [K]'],
            row['Rotational speed [rpm]'],
            row['Torque [Nm]'],
            row['Tool wear [min]'],
            0, 0, 0, 0, 0,
            type_h, type_l, type_m
        ]
        features_list.append(features)
    
    return np.array(features_list)

# ------------------- СТРАНИЦА 1 -------------------
def page_about():
    st.title("О разработчике")
    st.markdown("---")
    st.markdown("**ФИО:** Кудинов Константин Владимирович")
    st.markdown("**Группа:** ФИТ-241")
    st.markdown("**Тема РГР:** Разработка Web-приложения для инференса ML-моделей и анализа данных")
    st.markdown("---")
    st.info("Проект выполнен в рамках РГР по дисциплине «Машинное обучение и большие данные»")

# ------------------- СТРАНИЦА 2 -------------------
def page_dataset():
    st.title("Описание набора данных")
    st.markdown("---")
    st.markdown("""
    ### Предметная область
    **Прогнозирование отказов промышленного оборудования**
    
    ### Признаки:
    - **Type** (L, M, H) – тип оборудования
    - **Air temperature [K]** – температура воздуха
    - **Process temperature [K]** – температура процесса
    - **Rotational speed [rpm]** – скорость вращения
    - **Torque [Nm]** – крутящий момент
    - **Tool wear [min]** – износ инструмента
    
    ### Целевая переменная
    **Machine failure** – отказ оборудования (0 – исправен, 1 – отказ)
    """)
    
    try:
        df = pd.read_csv("data_fail_full.csv")
        st.subheader("Статистика")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Всего записей", len(df))
        with col2:
            st.metric("Количество отказов", df['Machine failure'].sum())
        with col3:
            st.metric("Доля отказов", f"{df['Machine failure'].mean()*100:.2f}%")
    except FileNotFoundError:
        st.error("Файл data_fail_full.csv не найден")

# ------------------- СТРАНИЦА 3 -------------------
def page_viz():
    st.title("Визуализация данных")
    
    try:
        df = pd.read_csv("data_fail_full.csv")
        
        st.subheader("1. Распределение отказов")
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        counts = df['Machine failure'].value_counts()
        bars = ax1.bar(['Исправен (0)', 'Отказ (1)'], counts.values, color=['#2ecc71', '#e74c3c'])
        ax1.set_ylabel('Количество')
        for bar, count in zip(bars, counts.values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, str(count), 
                    ha='center', va='bottom')
        st.pyplot(fig1)
        
        st.subheader("2. Зависимость отказа от скорости вращения")
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=df, x='Machine failure', y='Rotational speed [rpm]', ax=ax2)
        ax2.set_xticklabels(['Исправен', 'Отказ'])
        st.pyplot(fig2)
        
        st.subheader("3. Зависимость отказа от крутящего момента")
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=df, x='Machine failure', y='Torque [Nm]', ax=ax3)
        ax3.set_xticklabels(['Исправен', 'Отказ'])
        st.pyplot(fig3)
        
        st.subheader("4. Корреляционная матрица")
        numeric_cols = ['Air temperature [K]', 'Process temperature [K]', 
                       'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]',
                       'Machine failure']
        corr_matrix = df[numeric_cols].corr()
        fig4, ax4 = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax4)
        st.pyplot(fig4)
        
    except FileNotFoundError:
        st.error("Файл data_fail_full.csv не найден")

# ------------------- СТРАНИЦА 4 -------------------
def page_inference():
    st.title("Инференс ML-моделей регрессии")
    
    if not models:
        st.error("Нет загруженных моделей")
        return
    
    model_name = st.selectbox("Выберите модель", list(models.keys()))
    model = models[model_name]
    
    tab1, tab2 = st.tabs(["Ручной ввод", "Загрузка CSV для оценки"])
    
    # ========== РУЧНОЙ ВВОД ==========
    with tab1:
        st.subheader("Введите данные для предсказания вероятности отказа")
        
        col1, col2 = st.columns(2)
        with col1:
            type_ = st.selectbox("Type", ["L", "M", "H"])
            air_temp = st.number_input("Air temperature [K]", 295.0, 305.0, 298.5, 0.1)
            process_temp = st.number_input("Process temperature [K]", 305.0, 315.0, 308.5, 0.1)
        with col2:
            rotational_speed = st.number_input("Rotational speed [rpm]", 1000, 3000, 1500, 10)
            torque = st.number_input("Torque [Nm]", 0.0, 100.0, 40.0, 0.1)
            tool_wear = st.number_input("Tool wear [min]", 0, 300, 100, 5)
        
        if st.button("Предсказать вероятность отказа"):
            features = prepare_features_as_array(type_, air_temp, process_temp, rotational_speed, torque, tool_wear)
            prediction = model.predict(features)[0]
            
            st.markdown("---")
            col_res1, col_res2, col_res3 = st.columns([1, 2, 1])
            with col_res2:
                if prediction >= 0.5:
                    st.error(f"**ВЫСОКАЯ ВЕРОЯТНОСТЬ ОТКАЗА: {prediction*100:.2f}%**")
                else:
                    st.success(f"**НИЗКАЯ ВЕРОЯТНОСТЬ ОТКАЗА: {prediction*100:.2f}%**")
                
                st.caption(f"Модель: {model_name}")
    
    # ========== ЗАГРУЗКА CSV ==========
    with tab2:
        st.subheader("Загрузите CSV файл для оценки точности регрессии")
        st.markdown("""
        **Файл должен содержать:**
        - Признаки: `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`
        - Целевую переменную: **`Machine failure`** (0 или 1)
        """)
        
        uploaded_file = st.file_uploader("Выберите CSV файл", type=["csv"])
        
        if uploaded_file is not None:
            df_input = pd.read_csv(uploaded_file)
            st.success(f"Загружено {len(df_input)} строк")
            st.dataframe(df_input.head(10))
            
            required_cols = ['Type', 'Air temperature [K]', 'Process temperature [K]', 
                           'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
            
            missing = [c for c in required_cols if c not in df_input.columns]
            if missing:
                st.error(f"Отсутствуют колонки: {missing}")
            elif 'Machine failure' not in df_input.columns:
                st.warning("Нет колонки 'Machine failure' для оценки точности")
            else:
                if st.button("Предсказать и оценить точность"):
                    features_array = prepare_dataframe_for_prediction(df_input)
                    predictions = model.predict(features_array)
                    
                    y_true = df_input['Machine failure'].values
                    y_pred = predictions
                    
                    metrics = calculate_metrics(y_true, y_pred)
                    
                    st.markdown("---")
                    st.subheader("Метрики качества регрессии")
                    
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("R²", f"{metrics['r2']*100:.2f}%", help="Коэффициент детерминации")
                    with c2:
                        st.metric("MAE", f"{metrics['mae']:.4f}", help="Средняя абсолютная ошибка")
                    with c3:
                        st.metric("MSE", f"{metrics['mse']:.4f}", help="Среднеквадратичная ошибка")
                    with c4:
                        st.metric("RMSE", f"{metrics['rmse']:.4f}", help="Корень из MSE")
                    
                    if metrics['r2'] >= 0.7:
                        st.success(f"Хорошая модель! R² = {metrics['r2']*100:.1f}%")
                    elif metrics['r2'] >= 0.4:
                        st.warning(f"Средняя модель. R² = {metrics['r2']*100:.1f}%")
                    else:
                        st.error(f"Плохая модель. R² = {metrics['r2']*100:.1f}%")
                    
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.scatter(y_true, y_pred, alpha=0.5)
                    ax.plot([0, 1], [0, 1], 'r--', label='Идеал')
                    ax.set_xlabel('Реальный Machine failure')
                    ax.set_ylabel('Предсказанный Machine failure')
                    ax.set_title('Реальные vs Предсказанные значения')
                    ax.legend()
                    st.pyplot(fig)
                    
                    df_input['Predicted Failure'] = predictions
                    df_input['Error'] = np.abs(y_true - predictions)
                    st.dataframe(df_input[['Type', 'Machine failure', 'Predicted Failure', 'Error']].head(20))
                    
                    csv_output = df_input.to_csv(index=False).encode('utf-8')
                    st.download_button("Скачать результаты", csv_output, "regression_results.csv", "text/csv")

# ------------------- НАВИГАЦИЯ -------------------
st.sidebar.title("Навигация")
st.sidebar.markdown("---")
page = st.sidebar.radio("Выберите страницу:", 
                        ["О разработчике", "О данных", "EDA и графики", "Инференс моделей"])

if page == "О разработчике":
    page_about()
elif page == "О данных":
    page_dataset()
elif page == "EDA и графики":
    page_viz()
else:
    page_inference()

st.sidebar.markdown("---")
st.sidebar.caption("РГР по дисциплине «Машинное обучение и большие данные»")
