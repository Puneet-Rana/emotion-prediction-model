import streamlit as st
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(page_title="Emotional Well-being Prediction", page_icon="😊", layout="centered")

# Title
st.title("Emotional Well-being Prediction")
st.write("Predict emotional well-being based on social media usage and behavioral indicators")

# Load models and preprocessors
@st.cache_resource
def load_models():
    label_encoder = joblib.load('label_encoder.pkl')
    scaler = joblib.load('scaler.pkl')
    model = joblib.load('best_model.pkl')
    model_type = "RandomForest"
    return label_encoder, scaler, model, model_type

label_encoder, scaler, model, model_type = load_models()

# Input fields
st.header("Enter Your Social Media Usage Data:")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=10, max_value=80, step=1, value=25)
    daily_usage_time = st.number_input("Daily Usage Time (minutes)", min_value=0, max_value=1440, step=1, value=120)
    posts_per_day = st.number_input("Posts Per Day", min_value=0, max_value=50, step=1, value=3)
    likes_received_per_day = st.number_input("Likes Received Per Day", min_value=0, max_value=500, step=1, value=45)

with col2:
    comments_received_per_day = st.number_input("Comments Received Per Day", min_value=0, max_value=100, step=1, value=10)
    messages_sent_per_day = st.number_input("Messages Sent Per Day", min_value=0, max_value=200, step=1, value=12)
    gender = st.selectbox("Gender", ["Female", "Male", "Non-binary"])
    platform = st.selectbox("Platform", ["Instagram", "Twitter", "Facebook"])

# Create input dataframe
user_data = {
    'Age': [age],
    'Daily_Usage_Time (minutes)': [daily_usage_time],
    'Posts_Per_Day': [posts_per_day],
    'Likes_Received_Per_Day': [likes_received_per_day],
    'Comments_Received_Per_Day': [comments_received_per_day],
    'Messages_Sent_Per_Day': [messages_sent_per_day],
    'Gender': [gender],
    'Platform': [platform]
}
user_df = pd.DataFrame(user_data)

# Apply one-hot encoding
user_df_encoded = pd.get_dummies(user_df, columns=['Gender', 'Platform'])

# Ensure all expected columns are present (from retrained model)
expected_columns = ['Age', 'Daily_Usage_Time (minutes)', 'Posts_Per_Day', 'Likes_Received_Per_Day', 'Comments_Received_Per_Day', 'Messages_Sent_Per_Day', 'Gender_Female', 'Gender_Male', 'Gender_Non-binary', 'Platform_Facebook', 'Platform_Instagram', 'Platform_LinkedIn', 'Platform_Snapchat', 'Platform_Telegram', 'Platform_Twitter', 'Platform_Whatsapp']
for col in expected_columns:
    if col not in user_df_encoded.columns:
        user_df_encoded[col] = 0

user_df_encoded = user_df_encoded[expected_columns]

numeric_cols = ['Age', 'Daily_Usage_Time (minutes)', 'Posts_Per_Day', 'Likes_Received_Per_Day', 'Comments_Received_Per_Day', 'Messages_Sent_Per_Day']
user_df_encoded[numeric_cols] = scaler.transform(user_df_encoded[numeric_cols])

# Prepare for prediction
user_input = user_df_encoded.values

# Predict button
if st.button("Predict Emotion", type="primary", use_container_width=True):
    try:
        # Use already-preprocessed input
        user_input_scaled = user_input
        
        # Predict
        if model_type == "RandomForest":
            prediction = model.predict(user_input_scaled)
            pred_class = prediction[0]
            confidence = model.predict_proba(user_input_scaled)[0][pred_class] * 100
        else:
            user_input_reshaped = np.expand_dims(user_input_scaled, axis=1).astype('float32')
            prediction = model.predict(user_input_reshaped, verbose=0)
            pred_class = np.argmax(prediction[0])
            confidence = np.max(prediction[0]) * 100
        
        # Decode
        emotion = label_encoder.inverse_transform([pred_class])[0]
        
        # Display results
        st.success("Prediction Complete!")
        
        result_col1, result_col2 = st.columns(2)
        with result_col1:
            st.metric("Predicted Emotion", emotion)
        with result_col2:
            st.metric("Confidence", f"{confidence:.1f}%")
        
        st.info(f"Model Used: {model_type}")
        
    except Exception as e:
        st.error(f"Error: {str(e)}")