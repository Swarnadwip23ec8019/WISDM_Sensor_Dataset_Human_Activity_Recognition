import streamlit as st
import pandas as pd
import joblib

# Load trained model and selectors
model = joblib.load("model_rfe")
selector = joblib.load("k_best_selector")
rfe_selector = joblib.load("rfe_selector")

# Label mapping
label_map = {
    0: 'Standing',
    1: 'Sitting',
    2: 'Laying',
    3: 'Walking_downstairs',
    4: 'Walking_upstairs',
    5: 'Walking'
}

# Streamlit UI
st.set_page_config(page_title="Human Activity Recognition", layout="centered")

st.title("🤖 Human Activity Recognition")
st.write("""
Upload a **CSV file** containing sensor data from smartphones.
Click **Predict** to classify each record into one of six activities.
""")

# Upload CSV
uploaded_file = st.file_uploader("📂 Choose a CSV file", type="csv")

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
        st.write("✅ Uploaded Data Preview:")
        st.dataframe(data.head())

        # Drop Activity column if present
        if 'Activity' in data.columns:
            data = data.drop('Activity', axis=1)

        # Remove duplicate columns
        duplicated_columns = data.columns[data.T.duplicated()].tolist()
        data_cleaned = data.drop(duplicated_columns, axis=1)

        # Add predict button
        if st.button("🔍 Predict"):
            try:
                # Transform using SelectKBest and RFE
                X_selected = selector.transform(data_cleaned)
                X_selected_rfe = rfe_selector.transform(X_selected)

                # Predict activities
                y_pred = model.predict(X_selected_rfe)
                y_pred_mapped = pd.Series(y_pred).map(label_map)
                data['Predicted_Activity'] = y_pred_mapped

                st.success("🎯 Prediction Complete!")
                st.dataframe(data.head())

                # Show summary
                st.subheader("📊 Activity Count Summary")
                st.bar_chart(data['Predicted_Activity'].value_counts())

                # Download results
                csv = data.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="⬇️ Download Predictions as CSV",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Error during prediction: {e}")

    except Exception as e:
        st.error(f"Error processing file: {e}")
