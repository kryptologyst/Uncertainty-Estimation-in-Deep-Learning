#!/usr/bin/env python3
"""
Simple test script to verify the uncertainty estimation framework works correctly.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.handler import get_device, set_seed
from src.models.networks import create_model
from src.models.training import Trainer
from src.methods.uncertainty import MonteCarloDropout
from src.eval.metrics import UncertaintyEvaluator


def test_basic_functionality():
    """Test basic functionality of the uncertainty estimation framework."""
    print("Testing basic functionality...")
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create dummy data
    X = torch.randn(100, 4)
    y = torch.randint(0, 3, (100,))
    
    # Create datasets
    train_dataset = TensorDataset(X[:70], y[:70])
    val_dataset = TensorDataset(X[70:85], y[70:85])
    test_dataset = TensorDataset(X[85:], y[85:])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    print("Data loaders created successfully")
    
    # Create model
    model = create_model("dropout", input_dim=4, output_dim=3, dropout_rate=0.2)
    print("Model created successfully")
    
    # Train model
    trainer = Trainer(model, device)
    trainer.train(train_loader, val_loader, epochs=10, verbose=False)
    print("Model trained successfully")
    
    # Estimate uncertainty
    mc_estimator = MonteCarloDropout(n_samples=20)
    results = mc_estimator.estimate_uncertainty(model, test_loader, device)
    print("Uncertainty estimation completed successfully")
    
    # Evaluate results
    evaluator = UncertaintyEvaluator()
    metrics = evaluator.evaluate_method(
        "Test Method",
        results["predictions"],
        results["targets"],
        results["epistemic_uncertainty"],
        results["aleatoric_uncertainty"],
        results["raw_predictions"]
    )
    print("Evaluation completed successfully")
    
    # Print results
    print("\nResults:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"ECE: {metrics['ece']:.4f}")
    print(f"Brier Score: {metrics['brier_score']:.4f}")
    print(f"Mean Epistemic Uncertainty: {metrics['mean_epistemic_uncertainty']:.4f}")
    
    print("\n✅ All tests passed successfully!")
    return True


if __name__ == "__main__":
    try:
        test_basic_functionality()
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        sys.exit(1)
