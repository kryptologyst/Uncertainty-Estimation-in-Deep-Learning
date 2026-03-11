#!/usr/bin/env python3
"""
Main experiment script for uncertainty estimation in deep learning.

This script demonstrates various uncertainty estimation methods including
Monte Carlo Dropout, Deep Ensembles, and Temperature Scaling on the Iris dataset.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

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
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_experiment(
    dataset_name: str = "iris",
    n_epochs: int = 100,
    n_ensemble_models: int = 5,
    n_mc_samples: int = 100,
    random_seed: int = 42
) -> Dict[str, Dict]:
    """
    Run complete uncertainty estimation experiment.

    Args:
        dataset_name: Name of dataset to use
        n_epochs: Number of training epochs
        n_ensemble_models: Number of models for ensemble
        n_mc_samples: Number of Monte Carlo samples
        random_seed: Random seed for reproducibility

    Returns:
        Dictionary containing all experiment results
    """
    logger.info("Starting uncertainty estimation experiment")
    
    # Set random seed
    set_seed(random_seed)
    
    # Get device
    device = get_device()
    
    # Load data
    logger.info(f"Loading {dataset_name} dataset")
    train_loader, val_loader, test_loader, metadata = create_data_loaders(
        dataset_name=dataset_name,
        random_state=random_seed
    )
    
    # Get input dimensions
    input_dim = next(iter(train_loader))[0].shape[1]
    output_dim = len(metadata["target_names"])
    
    logger.info(f"Dataset: {input_dim} features, {output_dim} classes")
    
    # Initialize evaluator
    evaluator = UncertaintyEvaluator()
    
    # Experiment 1: Monte Carlo Dropout
    logger.info("Experiment 1: Monte Carlo Dropout")
    mc_model = create_model(
        "dropout",
        input_dim=input_dim,
        output_dim=output_dim,
        dropout_rate=0.2
    )
    
    mc_trainer = Trainer(mc_model, device)
    mc_trainer.train(train_loader, val_loader, epochs=n_epochs, verbose=False)
    
    # Evaluate MC Dropout
    mc_estimator = MonteCarloDropout(n_samples=n_mc_samples)
    mc_results = mc_estimator.estimate_uncertainty(mc_model, test_loader, device)
    
    evaluator.evaluate_method(
        "Monte Carlo Dropout",
        mc_results["predictions"],
        mc_results["targets"],
        mc_results["epistemic_uncertainty"],
        mc_results["aleatoric_uncertainty"],
        mc_results["raw_predictions"]
    )
    
    # Experiment 2: Deep Ensemble
    logger.info("Experiment 2: Deep Ensemble")
    ensemble_models = train_ensemble(
        lambda **kwargs: create_model("ensemble", **kwargs),
        train_loader,
        val_loader,
        device,
        n_models=n_ensemble_models,
        epochs=n_epochs,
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
    
    # Experiment 3: Temperature Scaling
    logger.info("Experiment 3: Temperature Scaling")
    ts_model = create_model(
        "ensemble",
        input_dim=input_dim,
        output_dim=output_dim,
        dropout_rate=0.1
    )
    
    ts_trainer = Trainer(ts_model, device)
    ts_trainer.train(train_loader, val_loader, epochs=n_epochs, verbose=False)
    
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
    
    # Generate evaluation report
    logger.info("Generating evaluation report")
    report = evaluator.generate_report()
    print(report)
    
    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    with open(results_dir / "evaluation_report.txt", "w") as f:
        f.write(report)
    
    # Create visualizations
    logger.info("Creating visualizations")
    assets_dir = Path("assets")
    assets_dir.mkdir(exist_ok=True)
    
    # Reliability diagrams
    for method in evaluator.results.keys():
        evaluator.plot_reliability_diagram(
            method,
            save_path=str(assets_dir / f"reliability_diagram_{method.lower().replace(' ', '_')}.png")
        )
        
        evaluator.plot_uncertainty_distribution(
            method,
            save_path=str(assets_dir / f"uncertainty_distribution_{method.lower().replace(' ', '_')}.png")
        )
    
    # Comparison plot
    evaluator.plot_comparison(
        save_path=str(assets_dir / "method_comparison.png")
    )
    
    logger.info("Experiment completed successfully")
    
    return {
        "evaluator": evaluator,
        "metadata": metadata,
        "models": {
            "mc_model": mc_model,
            "ensemble_models": ensemble_models,
            "ts_model": ts_model
        }
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Uncertainty Estimation Experiment")
    parser.add_argument(
        "--dataset",
        type=str,
        default="iris",
        choices=["iris", "synthetic"],
        help="Dataset to use for experiment"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--ensemble-models",
        type=int,
        default=5,
        help="Number of models for ensemble"
    )
    parser.add_argument(
        "--mc-samples",
        type=int,
        default=100,
        help="Number of Monte Carlo samples"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results"
    )
    
    args = parser.parse_args()
    
    # Run experiment
    results = run_experiment(
        dataset_name=args.dataset,
        n_epochs=args.epochs,
        n_ensemble_models=args.ensemble_models,
        n_mc_samples=args.mc_samples,
        random_seed=args.seed
    )
    
    logger.info(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
