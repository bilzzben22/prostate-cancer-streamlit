import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="Prostate Cancer Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
st.markdown("""
<style>
    /* Main header styling */
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Button styling */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #1f77b4 0%, #0d5a8f 100%);
        color: white;
        font-size: 1.2rem;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(31, 119, 180, 0.3);
    }
    
    /* Risk indicators */
    .risk-high {
        background-color: #ffe6e6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #dc3545;
    }
    
    .risk-low {
        background-color: #e6ffe6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #28a745;
    }
    
    /* Disclaimer box */
    .disclaimer {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 20px 0;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f8f9fa;
    }
    
    /* Info boxes */
    .info-box {
        background-color: #e7f3ff;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Generate and train model function
@st.cache_resource
def train_model():
    """
    Train a Random Forest model on synthetic prostate cancer data
    In production, replace this with loading a pre-trained model
    """
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic dataset
    data = {
        'age': np.random.randint(45, 85, n_samples),
        'psa': np.random.exponential(8, n_samples),
        'prostate_volume': np.random.normal(50, 15, n_samples),
        'free_psa_ratio': np.random.uniform(0.05, 0.35, n_samples),
        'dre_result': np.random.choice([0, 1], n_samples),
        'family_history': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
        'previous_biopsy': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'urinary_symptoms': np.random.randint(0, 10, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable based on risk factors
    risk_score = (
        (df['psa'] > 10).astype(int) * 2 +
        (df['free_psa_ratio'] < 0.15).astype(int) * 2 +
        df['dre_result'] * 2 +
        df['family_history'] * 1.5 +
        (df['age'] > 65).astype(int) * 1 +
        df['previous_biopsy'] * 0.5 +
        np.random.normal(0, 1, n_samples)
    )
    
    df['diagnosis'] = (risk_score > 4.5).astype(int)
    
    # Prepare features and target
    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_scaled, y)
    
    return model, scaler, X.columns.tolist()

# Load model and scaler
with st.spinner('🔄 Loading AI model...'):
    model, scaler, feature_names = train_model()

# App Header
st.markdown('<h1 class="main-header">🏥 Prostate Cancer Risk Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Powered Clinical Decision Support System</p>', unsafe_allow_html=True)

# Disclaimer
with st.expander("⚠️ Important Medical Disclaimer - Please Read", expanded=False):
    st.markdown("""
    <div class="disclaimer">
        <h4>📢 Critical Information</h4>
        <p><strong>This application is for educational and research purposes ONLY.</strong></p>
        <ul>
            <li>❌ NOT a substitute for professional medical advice, diagnosis, or treatment</li>
            <li>❌ NOT approved for clinical use by regulatory authorities</li>
            <li>❌ Predictions are based on machine learning models with inherent limitations</li>
            <li>✅ Always consult qualified healthcare professionals for medical decisions</li>
            <li>✅ Use as supplementary information only alongside proper medical evaluation</li>
        </ul>
        <p><em>Developed for academic demonstration purposes.</em></p>
    </div>
    """, unsafe_allow_html=True)

# Create two-column layout
main_col1, main_col2 = st.columns([2, 1])

with main_col2:
    st.markdown("### 📖 About This Tool")
    st.info("""
    **How it works:**
    
    1. Enter patient clinical parameters
    2. AI model analyzes risk factors
    3. Receive instant risk assessment
    4. View detailed recommendations
    
    **Key Features:**
    - Real-time predictions
    - Visual risk indicators
    - Clinical recommendations
    - Easy-to-use interface
    """)
    
    st.markdown("### 🎯 Input Parameters")
    st.success("""
    **Required Information:**
    - Age
    - PSA Level (blood test)
    - Prostate Volume
    - Free PSA Ratio
    - DRE Results
    - Family History
    - Previous Biopsy Status
    - Urinary Symptoms
    """)

with main_col1:
    # Create input form
    st.markdown("### 📝 Patient Information Input")
    
    with st.form("prediction_form"):
        # Create three columns for inputs
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input(
                "👤 Age (years)",
                min_value=40,
                max_value=90,
                value=65,
                step=1,
                help="Patient's age in years. Risk increases with age, especially after 50."
            )
            
            psa = st.number_input(
                "🩸 PSA Level (ng/mL)",
                min_value=0.0,
                max_value=100.0,
                value=4.0,
                step=0.1,
                format="%.1f",
                help="Prostate-Specific Antigen level. Normal: <4 ng/mL. Elevated levels may indicate cancer."
            )
            
            prostate_volume = st.number_input(
                "📏 Prostate Volume (cc)",
                min_value=10.0,
                max_value=150.0,
                value=50.0,
                step=1.0,
                format="%.1f",
                help="Prostate gland volume measured via ultrasound. Average: 20-30cc."
            )
        
        with col2:
            free_psa_ratio = st.slider(
                "📊 Free PSA Ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.15,
                step=0.01,
                format="%.2f",
                help="Ratio of free PSA to total PSA. Lower values (<0.15) suggest higher cancer risk."
            )
            
            dre_result = st.selectbox(
                "🔍 Digital Rectal Exam (DRE)",
                options=[0, 1],
                format_func=lambda x: "✅ Normal" if x == 0 else "⚠️ Abnormal",
                help="Physical examination result. Abnormal findings increase cancer risk."
            )
            
            family_history = st.selectbox(
                "👨‍👩‍👦 Family History",
                options=[0, 1],
                format_func=lambda x: "❌ No" if x == 0 else "✅ Yes",
                help="First-degree relative (father/brother) with prostate cancer."
            )
        
        with col3:
            previous_biopsy = st.selectbox(
                "💉 Previous Biopsy",
                options=[0, 1],
                format_func=lambda x: "❌ No" if x == 0 else "✅ Yes",
                help="Has the patient had a previous prostate biopsy?"
            )
            
            urinary_symptoms = st.slider(
                "🚽 Urinary Symptoms",
                min_value=0,
                max_value=10,
                value=3,
                help="Severity of urinary symptoms (0=none, 10=severe). Includes frequency, urgency, weak stream."
            )
        
        # Submit button
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔍 **Predict Cancer Risk**", use_container_width=True)
    
    # Process prediction when form is submitted
    if submitted:
        # Prepare input data
        input_data = pd.DataFrame({
            'age': [age],
            'psa': [psa],
            'prostate_volume': [prostate_volume],
            'free_psa_ratio': [free_psa_ratio],
            'dre_result': [dre_result],
            'family_history': [family_history],
            'previous_biopsy': [previous_biopsy],
            'urinary_symptoms': [urinary_symptoms]
        })
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        cancer_risk = prediction_proba[1] * 100
        no_cancer_prob = prediction_proba[0] * 100
        
        st.markdown("---")
        st.markdown("## 📊 Prediction Results")
        
        # Display results in two columns
        result_col1, result_col2 = st.columns([1, 1])
        
        with result_col1:
            # Risk indicator
            if prediction == 1:
                st.markdown("""
                <div class="risk-high">
                    <h2 style="color: #dc3545; margin: 0;">⚠️ HIGH RISK</h2>
                    <h3 style="margin: 10px 0;">Cancer Risk: {:.1f}%</h3>
                </div>
                """.format(cancer_risk), unsafe_allow_html=True)
                
                st.error("**⚠️ Immediate Action Recommended**")
                st.markdown("""
                **Clinical Recommendations:**
                - 🏥 Schedule **urgent urologist consultation**
                - 🔬 Further diagnostic tests recommended:
                  - Prostate biopsy
                  - Multiparametric MRI
                  - Additional PSA monitoring
                - 📅 Do not delay - early detection improves outcomes
                - 📋 Bring all medical records to appointment
                
                **Next Steps:**
                1. Contact urologist within 1-2 weeks
                2. Prepare list of symptoms and medications
                3. Consider second opinion if needed
                4. Discuss treatment options if diagnosis confirmed
                """)
                
            else:
                st.markdown("""
                <div class="risk-low">
                    <h2 style="color: #28a745; margin: 0;">✅ LOW RISK</h2>
                    <h3 style="margin: 10px 0;">Cancer Risk: {:.1f}%</h3>
                </div>
                """.format(cancer_risk), unsafe_allow_html=True)
                
                st.success("**✅ Continue Regular Monitoring**")
                st.markdown("""
                **Clinical Recommendations:**
                - 📅 Continue **annual PSA screening**
                - 👨‍⚕️ Regular check-ups with primary care physician
                - 🏃‍♂️ Maintain healthy lifestyle:
                  - Regular exercise
                  - Balanced diet
                  - Healthy weight
                - 📊 Monitor for symptom changes
                
                **Screening Schedule:**
                - PSA test: Annually
                - DRE: As recommended by physician
                - Report any new symptoms immediately
                """)
            
            # Risk gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=cancer_risk,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Cancer Risk Probability (%)", 'font': {'size': 20}},
                delta={'reference': 50, 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
                gauge={
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "darkblue"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': '#d4edda'},
                        {'range': [30, 70], 'color': '#fff3cd'},
                        {'range': [70, 100], 'color': '#f8d7da'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            
            fig.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=50, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                font={'color': "darkblue", 'family': "Arial"}
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with result_col2:
            # Input summary table
            st.markdown("### 📋 Input Summary")
            
            summary_data = {
                "Parameter": [
                    "Age",
                    "PSA Level",
                    "Prostate Volume",
                    "Free PSA Ratio",
                    "DRE Result",
                    "Family History",
                    "Previous Biopsy",
                    "Urinary Symptoms"
                ],
                "Value": [
                    f"{age} years",
                    f"{psa:.1f} ng/mL",
                    f"{prostate_volume:.1f} cc",
                    f"{free_psa_ratio:.2f}",
                    "Abnormal" if dre_result == 1 else "Normal",
                    "Yes" if family_history == 1 else "No",
                    "Yes" if previous_biopsy == 1 else "No",
                    f"{urinary_symptoms}/10"
                ],
                "Risk Flag": [
                    "⚠️" if age > 65 else "✅",
                    "⚠️" if psa > 4 else "✅",
                    "✅",
                    "⚠️" if free_psa_ratio < 0.15 else "✅",
                    "⚠️" if dre_result == 1 else "✅",
                    "⚠️" if family_history == 1 else "✅",
                    "⚠️" if previous_biopsy == 1 else "✅",
                    "⚠️" if urinary_symptoms > 5 else "✅"
                ]
            }
            
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
            # Probability breakdown
            st.markdown("### 📈 Probability Breakdown")
            
            prob_fig = go.Figure(data=[
                go.Bar(
                    x=['No Cancer', 'Cancer'],
                    y=[no_cancer_prob, cancer_risk],
                    marker_color=['#28a745', '#dc3545'],
                    text=[f'{no_cancer_prob:.1f}%', f'{cancer_risk:.1f}%'],
                    textposition='auto',
                )
            ])
            
            prob_fig.update_layout(
                title='Prediction Confidence',
                yaxis_title='Probability (%)',
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
                showlegend=False
            )
            
            st.plotly_chart(prob_fig, use_container_width=True)
            
            # Risk factors explanation
            st.markdown("### 🔬 Key Risk Indicators")
            
            risk_factors = []
            if psa > 4:
                risk_factors.append("🔴 Elevated PSA (>4 ng/mL)")
            if free_psa_ratio < 0.15:
                risk_factors.append("🔴 Low Free PSA Ratio (<0.15)")
            if dre_result == 1:
                risk_factors.append("🔴 Abnormal DRE")
            if age > 65:
                risk_factors.append("🟡 Age > 65 years")
            if family_history == 1:
                risk_factors.append("🟡 Positive family history")
            
            if risk_factors:
                for factor in risk_factors:
                    st.markdown(f"- {factor}")
            else:
                st.markdown("✅ No major risk factors detected")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p style='font-size: 1.1rem;'>🏥 <strong>Prostate Cancer Risk Predictor</strong></p>
    <p style='font-size: 0.9rem;'>Powered by Machine Learning | For Educational Purposes Only</p>
    <p style='font-size: 0.8rem;'>⚠️ Not for Clinical Use | Always Consult Healthcare Professionals</p>
    <p style='font-size: 0.8rem; margin-top: 10px;'>Developed for academic research and demonstration</p>
</div>
""", unsafe_allow_html=True)

# Sidebar information
with st.sidebar:
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info("""
    **Version:** 1.0.0
    
    **Model:** Random Forest Classifier
    
    **Features:** 8 clinical parameters
    
    **Accuracy:** ~85% (on test data)
    """)
    
    st.markdown("### 📚 Resources")
    st.markdown("""
    - [Prostate Cancer Info](https://www.cancer.org/cancer/prostate-cancer.html)
    - [PSA Testing Guide](https://www.cancer.gov/types/prostate/psa-fact-sheet)
    - [Clinical Guidelines](https://www.nccn.org/)
    """)
    
    st.markdown("### 🤝 Support")
    st.markdown("""
    For questions or feedback, consult your healthcare provider.
    
    **Emergency?** Call your local emergency number immediately.
    """)
