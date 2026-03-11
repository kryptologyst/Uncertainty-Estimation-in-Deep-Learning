"""
Streamlit demo for uncertainty estimation in deep learning.

This interactive demo allows users to explore uncertainty estimation methods
including Monte Carlo Dropout, Deep Ensembles, and Temperature Scaling.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
from torch.utils.data import DataLoader

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.handler import create_data_loaders, get_device, set_seed
from src.models.networks import create_model
from src.models.training import Trainer, train_ensemble
from src.methods.uncertainty import (
    MonteCarloDropout,
    DeepEnsemble,
    TemperatureScaling
)
from src.eval.metrics import UncertaintyEvaluator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Uncertainty Estimation Demo",
    page_icon="🔮",
    layout="wide"
)

# Title and description
st.title("🔮 Uncertainty Estimation in Deep Learning")
st.markdown("""
This demo showcases various uncertainty estimation methods for neural networks, 
including Monte Carlo Dropout, Deep Ensembles, and Temperature Scaling.

**⚠️ DISCLAIMER**: This is a research/educational tool. Uncertainty estimates may be 
unstable or misleading and should not be used for regulated decisions without human review.
""")

# Sidebar configuration
st.sidebar.header("Configuration")

# Dataset selection
dataset = st.sidebar.selectbox(
    "Dataset",
    ["iris", "synthetic"],
    help="Choose the dataset for the experiment"
)

# Model parameters
st.sidebar.subheader("Model Parameters")
epochs = st.sidebar.slider("Training Epochs", 10, 200, 50)
ensemble_size = st.sidebar.slider("Ensemble Size", 3, 10, 5)
mc_samples = st.sidebar.slider("Monte Carlo Samples", 50, 200, 100)

# Random seed
seed = st.sidebar.number_input("Random Seed", value=42, min_value=0, max_value=1000)

# Run experiment button
if st.sidebar.button("🚀 Run Experiment", type="primary"):
    with st.spinner("Running experiment..."):
        # Set seed
        set_seed(seed)
        
        # Get device
        device = get_device()
        st.sidebar.success(f"Using device: {device}")
        
        # Load data
        train_loader, val_loader, test_loader, metadata = create_data_loaders(
            dataset_name=dataset,
            random_state=seed
        )
        
        input_dim = next(iter(train_loader))[0].shape[1]
        output_dim = len(metadata["target_names"])
        
        # Initialize evaluator
        evaluator = UncertaintyEvaluator()
        
        # Store results in session state
        st.session_state.evaluator = evaluator
        st.session_state.metadata = metadata
        st.session_state.device = device
        
        # Experiment 1: Monte Carlo Dropout
        with st.expander("Monte Carlo Dropout", expanded=True):
            st.write("Training model with dropout layers...")
            
            mc_model = create_model(
                "dropout",
                input_dim=input_dim,
                output_dim=output_dim,
                dropout_rate=0.2
            )
            
            mc_trainer = Trainer(mc_model, device)
            mc_trainer.train(train_loader, val_loader, epochs=epochs, verbose=False)
            
            # Evaluate MC Dropout
            mc_estimator = MonteCarloDropout(n_samples=mc_samples)
            mc_results = mc_estimator.estimate_uncertainty(mc_model, test_loader, device)
            
            evaluator.evaluate_method(
                "Monte Carlo Dropout",
                mc_results["predictions"],
                mc_results["targets"],
                mc_results["epistemic_uncertainty"],
                mc_results["aleatoric_uncertainty"],
                mc_results["raw_predictions"]
            )
            
            st.success("Monte Carlo Dropout completed!")
        
        # Experiment 2: Deep Ensemble
        with st.expander("Deep Ensemble", expanded=True):
            st.write(f"Training ensemble of {ensemble_size} models...")
            
            ensemble_models = train_ensemble(
                lambda **kwargs: create_model("ensemble", **kwargs),
                train_loader,
                val_loader,
                device,
                n_models=ensemble_size,
                epochs=epochs,
                input_dim=input_dim,
                output_dim=output_dim,
                dropout_rate=0.1
            )
            
            # Evaluate Deep Ensemble
            ensemble_estimator = DeepEnsemble(ensemble_models)
            ensemble_results = ensemble_estimator.estimate_uncertainty(
                None, test_loader, device
            )
            
            evaluator.evaluate_method(
                "Deep Ensemble",
                ensemble_results["predictions"],
                ensemble_results["targets"],
                ensemble_results["epistemic_uncertainty"],
                ensemble_results["aleatoric_uncertainty"],
                ensemble_results["raw_predictions"]
            )
            
            st.success("Deep Ensemble completed!")
        
        # Experiment 3: Temperature Scaling
        with st.expander("Temperature Scaling", expanded=True):
            st.write("Training model and calibrating temperature...")
            
            ts_model = create_model(
                "ensemble",
                input_dim=input_dim,
                output_dim=output_dim,
                dropout_rate=0.1
            )
            
            ts_trainer = Trainer(ts_model, device)
            ts_trainer.train(train_loader, val_loader, epochs=epochs, verbose=False)
            
            # Calibrate temperature
            ts_estimator = TemperatureScaling()
            ts_estimator.calibrate(ts_model, val_loader, device)
            
            # Evaluate Temperature Scaling
            ts_results = ts_estimator.estimate_uncertainty(ts_model, test_loader, device)
            
            evaluator.evaluate_method(
                "Temperature Scaling",
                ts_results["predictions"],
                ts_results["targets"],
                ts_results["epistemic_uncertainty"],
                ts_results["aleatoric_uncertainty"]
            )
            
            st.success("Temperature Scaling completed!")
        
        st.success("🎉 All experiments completed successfully!")

# Display results if available
if hasattr(st.session_state, 'evaluator') and st.session_state.evaluator.results:
    st.header("📊 Results")
    
    # Metrics comparison
    st.subheader("Metrics Comparison")
    
    # Create metrics dataframe
    methods = list(st.session_state.evaluator.results.keys())
    metrics = ["accuracy", "ece", "brier_score", "nll", "mean_epistemic_uncertainty"]
    
    metrics_data = []
    for method in methods:
        row = {"Method": method}
        for metric in metrics:
            value = st.session_state.evaluator.results[method]["metrics"].get(metric, 0.0)
            row[metric.replace("_", " ").title()] = value
        metrics_data.append(row)
    
    df_metrics = pd.DataFrame(metrics_data)
    st.dataframe(df_metrics, use_container_width=True)
    
    # Visualizations
    st.subheader("📈 Visualizations")
    
    # Reliability diagrams
    st.write("**Reliability Diagrams**")
    cols = st.columns(len(methods))
    
    for i, method in enumerate(methods):
        with cols[i]:
            predictions = st.session_state.evaluator.results[method]["predictions"]
            targets = st.session_state.evaluator.results[method]["targets"]
            
            # Calculate reliability data
            bin_boundaries = np.linspace(0, 1, 11)
            bin_lowers = bin_boundaries[:-1]
            bin_uppers = bin_boundaries[1:]
            bin_centers = (bin_lowers + bin_uppers) / 2
            
            accuracies = []
            confidences = []
            
            for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                in_bin = (predictions.max(axis=1) > bin_lower) & (predictions.max(axis=1) <= bin_upper)
                if in_bin.sum() > 0:
                    accuracy_in_bin = (targets == predictions.argmax(axis=1))[in_bin].mean()
                    avg_confidence_in_bin = predictions.max(axis=1)[in_bin].mean()
                    accuracies.append(accuracy_in_bin)
                    confidences.append(avg_confidence_in_bin)
                else:
                    accuracies.append(0)
                    confidences.append(0)
            
            # Create plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                line=dict(dash='dash', color='black'),
                name='Perfect Calibration'
            ))
            fig.add_trace(go.Scatter(
                x=confidences, y=accuracies,
                mode='markers+lines',
                name=method,
                marker=dict(size=8)
            ))
            
            fig.update_layout(
                title=f"{method}",
                xaxis_title="Confidence",
                yaxis_title="Accuracy",
                width=300,
                height=250
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Uncertainty distributions
    st.write("**Uncertainty Distributions**")
    
    for method in methods:
        st.write(f"**{method}**")
        
        epistemic_uncertainty = st.session_state.evaluator.results[method]["epistemic_uncertainty"]
        aleatoric_uncertainty = st.session_state.evaluator.results[method]["aleatoric_uncertainty"]
        
        # Create subplot
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Epistemic Uncertainty", "Aleatoric Uncertainty"),
            horizontal_spacing=0.1
        )
        
        # Epistemic uncertainty
        fig.add_trace(
            go.Histogram(
                x=epistemic_uncertainty.max(axis=1),
                nbinsx=30,
                name="Epistemic",
                marker_color="blue",
                opacity=0.7
            ),
            row=1, col=1
        )
        
        # Aleatoric uncertainty
        if aleatoric_uncertainty is not None:
            fig.add_trace(
                go.Histogram(
                    x=aleatoric_uncertainty,
                    nbinsx=30,
                    name="Aleatoric",
                    marker_color="red",
                    opacity=0.7
                ),
                row=1, col=2
            )
        
        fig.update_layout(
            height=400,
            showlegend=False,
            title_text=f"{method} - Uncertainty Distributions"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Sample predictions
    st.subheader("🔍 Sample Predictions")
    
    method_choice = st.selectbox("Select method to view predictions:", methods)
    
    if method_choice:
        results = st.session_state.evaluator.results[method_choice]
        predictions = results["predictions"]
        targets = results["targets"]
        epistemic_uncertainty = results["epistemic_uncertainty"]
        aleatoric_uncertainty = results["aleatoric_uncertainty"]
        
        # Create sample dataframe
        n_samples = min(20, len(predictions))
        sample_indices = np.random.choice(len(predictions), n_samples, replace=False)
        
        sample_data = []
        for idx in sample_indices:
            predicted_class = np.argmax(predictions[idx])
            confidence = predictions[idx].max()
            epistemic_unc = epistemic_uncertainty[idx].max()
            aleatoric_unc = aleatoric_uncertainty[idx] if aleatoric_uncertainty is not None else 0
            
            sample_data.append({
                "Sample": idx,
                "True Class": st.session_state.metadata["target_names"][targets[idx]],
                "Predicted Class": st.session_state.metadata["target_names"][predicted_class],
                "Confidence": f"{confidence:.3f}",
                "Epistemic Uncertainty": f"{epistemic_unc:.3f}",
                "Aleatoric Uncertainty": f"{aleatoric_unc:.3f}",
                "Correct": "✓" if predicted_class == targets[idx] else "✗"
            })
        
        df_samples = pd.DataFrame(sample_data)
        st.dataframe(df_samples, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
**Note**: This demo is for educational and research purposes only. 
Uncertainty estimates should be interpreted carefully and not used 
for critical decision-making without proper validation.
""")
