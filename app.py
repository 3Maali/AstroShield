import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import joblib
from tensorflow.keras.models import load_model
import os

# قاموس النصوص لدعم اللغتين
TEXTS = {
    'ar': {
        'title': '🛡️ AstroShield AI - مراقبة نمو البكتيريا في ISS',
        'overview': '📊 نظرة عامة على البيئة',
        'co2': 'CO2 (ppm)',
        'temp': 'درجة الحرارة (°C)',
        'humidity': 'الرطوبة (%)',
        'radiation': 'الإشعاع (mGy/day)',
        'prediction': '🔬 توقع نمو البكتيريا',
        'input_header': '📏 إدخال الظروف البيئية',
        'threshold': 'عتبة التنبيه (% زيادة النمو)',
        'threshold_help': 'اختر النسبة التي عندها يتم إطلاق التنبيه (مثل 25% زيادة عن المتوسط).',
        'environment': 'البيئة',
        'environment_help': 'اختر البيئة: Spaceflight للفضاء، Ground للأرض.',
        'collection_days': 'أيام التجميع',
        'collection_days_help': 'عدد أيام تجميع العينة، يؤثر على نمو البكتيريا.',
        'sample_name': 'اسم العينة (ترميز)',
        'sample_name_help': 'ترميز رقمي للعينة، يمثل موقع العينة (مثل هواء أو سطح).',
        'storage_temp': 'درجة حرارة التخزين (°C)',
        'storage_temp_help': 'درجة حرارة تخزين العينة، تؤثر على استقرار البكتيريا.',
        'co2_help': 'تركيز ثاني أكسيد الكربون، قد يزيد النمو إذا تجاوز 3200 ppm.',
        'temp_help': 'درجة حرارة البيئة في ISS، تؤثر على انتشار البكتيريا.',
        'humidity_help': 'الرطوبة النسبية، تزيد النمو إذا تجاوزت 60%.',
        'radiation_help': 'جرعة الإشعاع اليومية، تؤثر على نمو البكتيريا.',
        'read_depth': 'Read Depth المتوقع (كثافة البكتيريا)',
        'alert': '⚠️ تنبيه للطاقم: نمو البكتيريا يتجاوز {threshold}%! قم بـ: \n- تشغيل تعقيم UV. \n- تحسين التهوية. \n- فحص الأسطح.',
        'safe': '✅ النمو ضمن الحدود ({threshold}%). استمر في المراقبة.',
        'heatmap': '📈 خريطة حرارية للأسطح',
        'heatmap_title': 'خريطة حرارية لنمو البكتيريا على الأسطح',
        'surface': 'السطح',
        'growth_percent': 'نسبة النمو (%)',
        'prevention': '💡 توصيات الوقاية',
        'prevention_1': '- إذا تجاوز النمو عتبتك المخصصة: استخدم UV للتعقيم.',
        'prevention_2': '- حافظ على الرطوبة <60% لتقليل النمو.',
        'prevention_3': '- افحص الأسطح كل 7 أيام.',
        'model_performance': '📊 أداء النموذج',
        'mse': '- MSE: 715,121,747,657.60',
        'rmse': '- RMSE: 845,648.71',
        'mape': '- MAPE: 18.82%',
        'pred_growth': '- زيادة النمو المتوقعة في الفضاء: 20.42%',
        'true_growth': '- زيادة النمو الحقيقية في الفضاء: 5.97%',
        'alert_log_title': '📜 سجل التنبيهات التاريخية',
        'no_alerts': 'لا توجد تنبيهات سابقة.',
        'clear_log': 'مسح السجل',
        'log_cleared': 'تم مسح سجل التنبيهات!',
        'navigation': 'التنقل',
        'main_page': 'الرئيسية',
        'alert_log_page': 'سجل التنبيهات',
        'footer': 'AstroShield AI - بناءً على بيانات OSD-65 وRR-1 من ناسا | NASA Space Apps Challenge 2025',
        'language': 'اللغة'
    },
    'en': {
        'title': '🛡️ AstroShield AI - Bacterial Growth Monitoring in ISS',
        'overview': '📊 Environmental Overview',
        'co2': 'CO2 (ppm)',
        'temp': 'Temperature (°C)',
        'humidity': 'Humidity (%)',
        'radiation': 'Radiation (mGy/day)',
        'prediction': '🔬 Bacterial Growth Prediction',
        'input_header': '📏 Input Environmental Conditions',
        'threshold': 'Alert Threshold (% Growth Increase)',
        'threshold_help': 'Choose the percentage at which an alert is triggered (e.g., 25% above average).',
        'environment': 'Environment',
        'environment_help': 'Select environment: Spaceflight for space, Ground for Earth.',
        'collection_days': 'Collection Days',
        'collection_days_help': 'Number of days for sample collection, affects bacterial growth.',
        'sample_name': 'Sample Name (Encoded)',
        'sample_name_help': 'Encoded sample identifier, represents sample location (e.g., air or surface).',
        'storage_temp': 'Storage Temperature (°C)',
        'storage_temp_help': 'Sample storage temperature, affects bacterial stability.',
        'co2_help': 'CO2 concentration, may increase growth if above 3200 ppm.',
        'temp_help': 'Environmental temperature in ISS, affects bacterial spread.',
        'humidity_help': 'Relative humidity, increases growth if above 60%.',
        'radiation_help': 'Daily radiation dose, impacts bacterial growth.',
        'read_depth': 'Predicted Read Depth (Bacterial Abundance)',
        'alert': '⚠️ Crew Alert: Bacterial growth exceeds {threshold}%! Actions: \n- Activate UV sterilization. \n- Improve ventilation. \n- Inspect surfaces.',
        'safe': '✅ Growth within limits ({threshold}%). Continue monitoring.',
        'heatmap': '📈 Surface Heatmap',
        'heatmap_title': 'Heatmap of Bacterial Growth on Surfaces',
        'surface': 'Surface',
        'growth_percent': 'Growth Percentage (%)',
        'prevention': '💡 Prevention Recommendations',
        'prevention_1': '- If growth exceeds your custom threshold: Use UV sterilization.',
        'prevention_2': '- Keep humidity <60% to reduce growth.',
        'prevention_3': '- Inspect surfaces every 7 days.',
        'model_performance': '📊 Model Performance',
        'mse': '- MSE: 715,121,747,657.60',
        'rmse': '- RMSE: 845,648.71',
        'mape': '- MAPE: 18.82%',
        'pred_growth': '- Predicted Growth Increase in Space: 20.42%',
        'true_growth': '- Actual Growth Increase in Space: 5.97%',
        'alert_log_title': '📜 Historical Alerts Log',
        'no_alerts': 'No previous alerts.',
        'clear_log': 'Clear Log',
        'log_cleared': 'Alert log cleared successfully!',
        'navigation': 'Navigation',
        'main_page': 'Main',
        'alert_log_page': 'Alert Log',
        'footer': 'AstroShield AI - Based on NASA OSD-65 and RR-1 Data | NASA Space Apps Challenge 2025',
        'language': 'Language'
    }
}

# اختيار اللغة
language = st.sidebar.selectbox(TEXTS['ar']['language'], ['العربية', 'English'], key='language')
lang = 'ar' if language == 'العربية' else 'en'

# تحميل النموذج والـ scalers
try:
    model = load_model('lstm_improved.h5')
    scaler_X = joblib.load('scaler_X.pkl')
    scaler_y = joblib.load('scaler_y.pkl')
except Exception as e:
    st.error(f"{TEXTS[lang]['no_alerts']}: {e}")
    st.stop()

# تحميل البيانات المدمجة
try:
    df = pd.read_csv('osd65_environmental.csv')
except Exception as e:
    st.error(f"{TEXTS[lang]['no_alerts']}: {e}")
    st.stop()

# إعداد الصفحات
st.sidebar.markdown("---")
st.sidebar.header(TEXTS[lang]['navigation'])
page = st.sidebar.radio(TEXTS[lang]['navigation'], [TEXTS[lang]['main_page'], TEXTS[lang]['alert_log_page']])

if page == TEXTS[lang]['main_page']:
    st.title(TEXTS[lang]['title'])

    st.header(TEXTS[lang]['overview'])
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(TEXTS[lang]['co2'], f"{df['CO2_ppm_ISS'].mean():.2f}", delta=f"{df['CO2_ppm_ISS'].max() - df['CO2_ppm_ISS'].min():.1f}")
    col2.metric(TEXTS[lang]['temp'], f"{df['Temp_degC_ISS'].mean():.2f}", delta=f"{df['Temp_degC_ISS'].max() - df['Temp_degC_ISS'].min():.1f}")
    col3.metric(TEXTS[lang]['humidity'], f"{df['RH_percent_ISS'].mean():.2f}", delta=f"{df['RH_percent_ISS'].max() - df['RH_percent_ISS'].min():.1f}")
    col4.metric(TEXTS[lang]['radiation'], f"{df['Total_Dose_mGy_d'].mean():.2f}", delta=f"{df['Total_Dose_mGy_d'].max() - df['Total_Dose_mGy_d'].min():.2f}")

    st.header(TEXTS[lang]['prediction'])
    st.sidebar.header(TEXTS[lang]['input_header'])
    threshold = st.sidebar.slider(TEXTS[lang]['threshold'], 10, 50, 25, help=TEXTS[lang]['threshold_help'])
    spaceflight = st.sidebar.selectbox(TEXTS[lang]['environment'], ['Spaceflight', 'Ground'], index=0, help=TEXTS[lang]['environment_help'])
    collection_days = st.sidebar.slider(TEXTS[lang]['collection_days'], 0, 100, 72, help=TEXTS[lang]['collection_days_help'])
    sample_name = st.sidebar.slider(TEXTS[lang]['sample_name'], 0, 20, 1, help=TEXTS[lang]['sample_name_help'])
    storage_temp = st.sidebar.slider(TEXTS[lang]['storage_temp'], -80, 4, 4, help=TEXTS[lang]['storage_temp_help'])
    co2 = st.sidebar.slider(TEXTS[lang]['co2'], 2000, 4000, 3197, help=TEXTS[lang]['co2_help'])
    temperature = st.sidebar.slider(TEXTS[lang]['temp'], 18, 27, 22, help=TEXTS[lang]['temp_help'])
    humidity = st.sidebar.slider(TEXTS[lang]['humidity'], 30, 76, 44, help=TEXTS[lang]['humidity_help'])
    radiation = st.sidebar.slider(TEXTS[lang]['radiation'], 0.0, 0.5, 0.2, help=TEXTS[lang]['radiation_help'])

    # تحويل المدخلات
    spaceflight_val = 1 if spaceflight == 'Spaceflight' else 0
    input_data = np.array([[spaceflight_val, collection_days, sample_name, storage_temp, temperature, humidity, co2, radiation]])
    input_scaled = scaler_X.transform(input_data).reshape((1, 1, len(input_data[0])))
    prediction_scaled = model.predict(input_scaled)
    prediction = scaler_y.inverse_transform(prediction_scaled)[0][0]

    st.metric(TEXTS[lang]['read_depth'], f"{prediction:.0f}", delta=f"{prediction - df['Parameter Value[Read Depth]'].mean():.0f}")

    # تسجيل التنبيهات تلقائيًا
    if prediction > df['Parameter Value[Read Depth]'].mean() * (1 + threshold / 100):
        log_entry = pd.DataFrame({
            'Date': [datetime.now()],
            'Predicted Read Depth': [prediction],
            'Growth Percentage (%)': [(prediction / df['Parameter Value[Read Depth]'].mean() - 1) * 100],
            'Action': ['UV sterilization, improve ventilation, inspect surfaces' if lang == 'en' else 'تعقيم UV، تحسين التهوية، فحص الأسطح']
        })
        if os.path.exists('alerts_log.csv'):
            log_df = pd.read_csv('alerts_log.csv')
            log_df = pd.concat([log_df, log_entry], ignore_index=True)
        else:
            log_df = log_entry
        log_df.to_csv('alerts_log.csv', index=False)

    # تنبيهات ديناميكية
    if prediction > df['Parameter Value[Read Depth]'].mean() * (1 + threshold / 100):
        st.error(TEXTS[lang]['alert'].format(threshold=threshold))
    else:
        st.success(TEXTS[lang]['safe'].format(threshold=threshold))

    st.header(TEXTS[lang]['heatmap'])
    # خريطة حرارية تفاعلية
    heat_data = pd.DataFrame({
        TEXTS[lang]['surface']: [f'Surface {i+1}' for i in range(len(df))],
        TEXTS[lang]['growth_percent']: (df['Parameter Value[Read Depth]'] / df['Parameter Value[Read Depth]'].mean() - 1) * 100
    })
    fig = px.bar(heat_data, x=TEXTS[lang]['surface'], y=TEXTS[lang]['growth_percent'],
                 color=TEXTS[lang]['growth_percent'], color_continuous_scale='reds',
                 title=TEXTS[lang]['heatmap_title'])
    fig.update_layout(xaxis_title=TEXTS[lang]['surface'], yaxis_title=TEXTS[lang]['growth_percent'], showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.header(TEXTS[lang]['prevention'])
    st.write(TEXTS[lang]['prevention_1'])
    st.write(TEXTS[lang]['prevention_2'])
    st.write(TEXTS[lang]['prevention_3'])

    st.header(TEXTS[lang]['model_performance'])
    st.write(TEXTS[lang]['mse'])
    st.write(TEXTS[lang]['rmse'])
    st.write(TEXTS[lang]['mape'])
    st.write(TEXTS[lang]['pred_growth'])
    st.write(TEXTS[lang]['true_growth'])

elif page == TEXTS[lang]['alert_log_page']:
    st.title(TEXTS[lang]['alert_log_title'])
    if os.path.exists('alerts_log.csv'):
        log_df = pd.read_csv('alerts_log.csv')
        st.dataframe(log_df)
    else:
        st.write(TEXTS[lang]['no_alerts'])
    if st.button(TEXTS[lang]['clear_log']):
        if os.path.exists('alerts_log.csv'):
            os.remove('alerts_log.csv')
            st.success(TEXTS[lang]['log_cleared'])
            st.experimental_rerun()

st.markdown("---")
st.caption(TEXTS[lang]['footer'])
