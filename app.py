import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load saved models
@st.cache_resource
def load_models():
    reg = joblib.load("/content/EGFR_RF_Regressor.pkl")
    clf = joblib.load("/content/EGFR_RF_Classifier.pkl")
    features = joblib.load("/content/EGFR_feature_names.pkl")
    return reg, clf, features

try:
    reg_model, clf_model, feature_names = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")

# App title
st.title("EGFR QSAR Prediction")
st.write("Predict EGFR inhibitory activity using Machine Learning with either a CSV upload or a SMILES string.")

# Input method selection
input_method = st.radio("Choose Input Method:", ("Upload CSV", "Input SMILES"))

if input_method == "Upload CSV":
    # Upload molecular features
    uploaded_file = st.file_uploader(
        "Upload CSV containing 1028 molecular features",
        type=["csv"]
    )

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)

        # Check and arrange features
        if all(col in data.columns for col in feature_names):
            X = data[feature_names]

            # Predictions
            pic50 = reg_model.predict(X)
            activity = clf_model.predict(X)

            st.subheader("Prediction Results")
            results = pd.DataFrame({
                "Predicted pIC50": pic50,
                "Predicted Class": activity
            })
            st.dataframe(results)
            st.success("Prediction completed!")
        else:
            st.error("CSV does not contain all required features.")

else:
    smiles_input = st.text_input("Enter SMILES string (e.g., CN1CCN(CC1)Cc2ccc(cc2)Nc3nccc(n3)c4ccc(cc4)Cl)")
    
    if smiles_input:
        st.info(f"Analyzing SMILES: {smiles_input}")
        
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors
            # Attempt to compute features if rdkit is installed
            mol = Chem.MolFromSmiles(smiles_input)
            if mol is None:
                st.error("Invalid SMILES string.")
            else:
                # Mock calculation for 1028 features (substitute with your real descriptor calculation pipeline)
                st.warning("To predict accurately, SMILES must be converted into the exact 1028 descriptors used during training.")
                
                # Create dummy data matching training features for demonstration
                dummy_features = np.zeros((1, len(feature_names)))
                X = pd.DataFrame(dummy_features, columns=feature_names)
                
                # Fill in basic descriptors if they exist in feature_names
                if 'MW' in X.columns:
                    X['MW'] = Descriptors.MolWt(mol)
                if 'LogP' in X.columns:
                    X['LogP'] = Descriptors.MolLogP(mol)
                if 'NumHDonors' in X.columns:
                    X['NumHDonors'] = Descriptors.NumHDonors(mol)
                if 'NumHAcceptors' in X.columns:
                    X['NumHAcceptors'] = Descriptors.NumHAcceptors(mol)
                
                # Predict
                pic50 = reg_model.predict(X)
                activity = clf_model.predict(X)
                
                st.subheader("Prediction Results (Single Molecule)")
                st.write(f"**Predicted pIC50:** {pic50[0]:.4f}")
                st.write(f"**Predicted Class:** {activity[0]}")
                st.success("Single prediction complete!")
        except ImportError:
            st.error("RDKit is required to process raw SMILES strings. Please run `pip install rdkit` in Colab.")
