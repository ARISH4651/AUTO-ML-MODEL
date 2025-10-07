import os
import streamlit as st
# NOTE: streamlit_option_menu is not used, so it's commented out for clean code
# from streamlit_option_menu import option_menu 

# Import models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Import custom utility functions
from ml_utility import (read_data,
                        preprocess_data,
                        train_model,
                        evaluate_model)


# Get the parent directory (assuming 'data' is outside the directory containing main.py)
working_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(working_dir)


# ==============================================================================
# 1. PAGE CONFIGURATION AND HEADER (Wider Layout for professional feel)
# ==============================================================================

st.set_page_config(
    page_title="Automate ML",
    page_icon="🧠",
    # Changed layout to 'wide' for a more spacious, professional look
    layout="wide")

st.title("🤖 No Code ML Model Training")
st.markdown("---") # Visual separator

# ==============================================================================
# 2. DATASET SELECTION
# ==============================================================================

# Use a container for the data selection section
with st.container():
    st.subheader("1. Select Your Dataset")
    
    # NOTE: Using a file uploader is generally more 'pro' than listing local files,
    # but we'll stick to your current file system logic for now.
    
    # Try to list files, handle if the directory doesn't exist
    try:
        data_path = f"{parent_dir}/data"
        if not os.path.exists(data_path):
             st.error(f"Data directory not found at: {data_path}. Please create a 'data' folder next to your 'working_dir'.")
             st.stop()
             
        dataset_list = os.listdir(data_path)
        dataset = st.selectbox("Select a dataset from the dropdown", dataset_list, index=None)
        
    except Exception as e:
        st.error(f"Error reading data folder: {e}")
        st.stop()


df = read_data(dataset)

if df is not None:
    # ==============================================================================
    # 3. DATA PREVIEW AND MODEL SELECTION
    # ==============================================================================
    
    st.subheader("2. Data Preview")
    # Use st.dataframe with wide container width
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("3. Configuration")
    
    # Use columns to group selection controls horizontally
    col_target, col_scaler, col_model, col_name = st.columns([1.5, 1, 1.5, 1.5])

    scaler_type_list = ["standard", "minmax"]

    model_dictionary = {
        "Logistic Regression": LogisticRegression(),
        "Support Vector Classifier": SVC(),
        "Random Forest Classifier": RandomForestClassifier(),
        "XGBoost Classifier": XGBClassifier(use_label_encoder=False, eval_metric="logloss") # Added default params for stability
    }

    with col_target:
        target_column = st.selectbox("Select the Target Column", list(df.columns))
    with col_scaler:
        scaler_type = st.selectbox("Select a Scaler", scaler_type_list)
    with col_model:
        selected_model = st.selectbox("Select a Model", list(model_dictionary.keys()))
    with col_name:
        # Give a default model name based on the dataset
        default_model_name = dataset.replace('.csv', '') if dataset else "my_model"
        model_name = st.text_input("Model Name", value=default_model_name)
    
    st.markdown("---")

    # ==============================================================================
    # 4. TRAINING BUTTON AND RESULTS (Use a dedicated column for the button)
    # ==============================================================================
    
    # Use columns to position the button cleanly beside the results area
    col_result, col_button = st.columns([4, 1])

    with col_button:
        # Use primary type and container width for a noticeable, professional button
        train_button = st.button("🚀 Train Model", type="primary", use_container_width=True)

    if train_button:
        # Use st.spinner for professional feedback during the long training process
        with st.spinner(f"Training {selected_model} on {dataset}..."):

            # 1. Preprocess Data
            X_train, X_test, y_train, y_test = preprocess_data(df, target_column, scaler_type)

            # 2. Train Model
            model_to_be_trained = model_dictionary[selected_model]
            model = train_model(X_train, y_train, model_to_be_trained, model_name)

            # 3. Evaluate Model
            accuracy = evaluate_model(model, X_test, y_test)
            
            # Use st.toast for quick, non-intrusive feedback
            st.toast('Model training complete!', icon='✅')

        # 4. Display Results using st.metric for a dashboard feel
        with col_result:
            # Display success message and final metric prominently
            st.metric(
                label="Model Test Accuracy", 
                value=f"{accuracy:.4f}", 
                delta="Trained Successfully!" # Use delta for status
            )

            # Use an expander to show detailed technical steps (optional)
            with st.expander("Training Details"):
                st.write(f"**Model:** {selected_model}")
                st.write(f"**Target:** {target_column}")
                st.write(f"**Scaler:** {scaler_type}")
                st.write(f"**Accuracy:** {accuracy:.4f}")