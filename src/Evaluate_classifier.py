import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, \
    average_precision_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')
import json
from datetime import datetime

# Import your models
import sys

sys.path.append('.')  # Add current directory to path
from models import Simple3DCNN, ResNet3D18

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
CONFIG = {
    "patch_dataset_dir": "patch_dataset",
    "labels_csv": "patch_dataset/labels.csv",
    "model_dir": "runs/exp1",
    "best_model_path": "runs/exp1/best_model.pt",
    "batch_size": 32,
    "num_workers": 4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "input_channels": 1,
    "patch_size": 64,
    "model_type": "simple",  # "simple" or "resnet18" - matches your training script
    "output_dir": "evaluation_results",
    "test_split": 0.2,
    "random_seed": 42,
    "threshold": 0.5
}

# Set random seed for reproducibility
torch.manual_seed(CONFIG['random_seed'])
np.random.seed(CONFIG['random_seed'])


# ------------------------------------------------------------------------------
# Patch Dataset Class (similar to your training)
# ------------------------------------------------------------------------------
class PatchDataset(Dataset):
    """Dataset for loading pre-extracted patches - matches your training dataset."""

    def __init__(self, patch_dir, labels_df, transform=None):
        self.patch_dir = patch_dir
        self.labels_df = labels_df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        # Get filename and label from dataframe
        row = self.labels_df.iloc[idx]
        filename = row['filename']
        label = row['label']

        # Load patch
        patch_path = os.path.join(self.patch_dir, filename)
        patch = np.load(patch_path)

        # Add channel dimension if needed
        if patch.ndim == 3:
            patch = np.expand_dims(patch, 0)

        # Convert to tensor
        patch_tensor = torch.from_numpy(patch).float()

        # Normalize HU values (match your training preprocessing)
        patch_tensor = torch.clamp(patch_tensor, -1000, 400)
        patch_tensor = (patch_tensor + 1000) / 1400  # Normalize to [0, 1]

        # Apply transforms if any
        if self.transform:
            patch_tensor = self.transform(patch_tensor)

        # Convert label to float for BCE loss compatibility
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return patch_tensor, label_tensor, filename


# ------------------------------------------------------------------------------
# Model Loader (fixed for your checkpoint format)
# ------------------------------------------------------------------------------
def load_model(model_path, model_type="simple", device="cpu"):
    """Load trained model from checkpoint - matches your training format."""
    print(f"Loading model from: {model_path}")

    # Initialize model based on type
    if model_type == "simple":
        model = Simple3DCNN(in_channels=1, base_filters=16, dropout=0.3)
    elif model_type == "resnet18":
        model = ResNet3D18(in_channels=1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)

    print(f"Checkpoint keys: {list(checkpoint.keys())}")

    # Your checkpoints are saved with 'model' key containing state_dict
    if 'model' in checkpoint:
        model_state = checkpoint['model']

        # Handle DataParallel if needed
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in model_state.items():
            if k.startswith('module.'):
                name = k[7:]  # remove 'module.' prefix
            else:
                name = k
            new_state_dict[name] = v

        model.load_state_dict(new_state_dict)
        print(f"Loaded model state dict from 'model' key")

        # Print checkpoint info
        if 'epoch' in checkpoint:
            print(f"Checkpoint from epoch: {checkpoint['epoch']}")
        if 'val_auc' in checkpoint:
            print(f"Checkpoint validation AUC: {checkpoint['val_auc']:.4f}")

    elif 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded from 'model_state_dict'")
    else:
        # Try direct loading as state_dict
        try:
            model.load_state_dict(checkpoint)
            print(f"Loaded raw model weights")
        except:
            print("Warning: Could not load model weights directly")
            raise

    # Move to device
    model = model.to(device)
    model.eval()

    print(f"Model loaded successfully on {device}")
    return model


# ------------------------------------------------------------------------------
# Evaluation Function
# ------------------------------------------------------------------------------
def evaluate_model(model, dataloader, device, threshold=0.5):
    """Evaluate model on dataset."""
    model.eval()

    all_predictions = []
    all_labels = []
    all_probs = []
    all_filenames = []

    with torch.no_grad():
        for patches, labels, filenames in tqdm(dataloader, desc="Evaluating"):
            patches = patches.to(device)
            labels = labels.to(device)

            # Forward pass (model outputs logits)
            logits = model(patches).view(-1)

            # Get probabilities using sigmoid
            probs = torch.sigmoid(logits).cpu().numpy()

            # Convert to binary predictions
            predictions = (probs > threshold).astype(int)

            all_predictions.extend(predictions)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)
            all_filenames.extend(filenames)

    return all_predictions, all_labels, all_probs, all_filenames


# ------------------------------------------------------------------------------
# Metrics Calculation (Fixed)
# ------------------------------------------------------------------------------
def calculate_metrics(y_true, y_pred, y_probs):
    """Calculate comprehensive evaluation metrics."""

    metrics = {}

    # Convert labels to integers for sklearn functions
    y_true_int = np.array(y_true).astype(int)
    y_pred_int = np.array(y_pred).astype(int)

    # Classification report - handle edge cases
    try:
        report = classification_report(y_true_int, y_pred_int, output_dict=True, zero_division=0)

        # Get class labels from report
        class_labels = [str(k) for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        class_labels = sorted(class_labels)  # Sort to ensure consistent order

        # Get metrics for each class
        for i, label in enumerate(class_labels):
            metrics[f'class_{i}'] = {
                'precision': float(report[label]['precision']),
                'recall': float(report[label]['recall']),
                'f1_score': float(report[label]['f1-score']),
                'support': int(report[label]['support'])
            }
    except Exception as e:
        print(f"Warning: Could not generate full classification report: {e}")
        # Create default values
        metrics['class_0'] = {'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0, 'support': 0}
        metrics['class_1'] = {'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0, 'support': 0}

    # Confusion matrix
    cm = confusion_matrix(y_true_int, y_pred_int)

    # Handle different confusion matrix shapes
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    elif cm.shape == (1, 1):
        # Only one class predicted
        if y_pred_int[0] == 0:
            tn, fp, fn, tp = cm[0, 0], 0, 0, 0
        else:
            tn, fp, fn, tp = 0, 0, 0, cm[0, 0]
    else:
        # Unexpected shape
        tn, fp, fn, tp = 0, 0, 0, 0

    # ROC-AUC
    try:
        auc = roc_auc_score(y_true_int, y_probs)
        fpr, tpr, _ = roc_curve(y_true_int, y_probs)
    except:
        auc = 0.0
        fpr, tpr = np.array([]), np.array([])

    # Precision-Recall AUC
    try:
        pr_auc = average_precision_score(y_true_int, y_probs)
        precision, recall, _ = precision_recall_curve(y_true_int, y_probs)
    except:
        pr_auc = 0.0
        precision, recall = np.array([]), np.array([])

    # Calculate metrics
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * (precision_val * sensitivity) / (precision_val + sensitivity) if (precision_val + sensitivity) > 0 else 0.0

    # Compile metrics
    metrics['overall'] = {
        'accuracy': float(accuracy),
        'auc': float(auc),
        'pr_auc': float(pr_auc),
        'f1_score': float(f1),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'precision': float(precision_val)
    }

    metrics['confusion_matrix'] = {
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp),
        'matrix': cm.tolist()
    }

    metrics['curves'] = {
        'roc_curve': {'fpr': fpr.tolist(), 'tpr': tpr.tolist()},
        'pr_curve': {'precision': precision.tolist(), 'recall': recall.tolist()}
    }

    return metrics
# ------------------------------------------------------------------------------
# Visualization Functions
# ------------------------------------------------------------------------------
def plot_metrics(metrics, output_dir, model_name="model"):
    """Generate visualization plots."""

    plt.figure(figsize=(15, 5))

    # 1. Confusion Matrix
    plt.subplot(1, 3, 1)
    cm = np.array(metrics['confusion_matrix']['matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # 2. ROC Curve
    plt.subplot(1, 3, 2)
    fpr = metrics['curves']['roc_curve']['fpr']
    tpr = metrics['curves']['roc_curve']['tpr']
    auc = metrics['overall']['auc']
    plt.plot(fpr, tpr, label=f'ROC (AUC = {auc:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random', alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    # 3. Precision-Recall Curve
    plt.subplot(1, 3, 3)
    precision = metrics['curves']['pr_curve']['precision']
    recall = metrics['curves']['pr_curve']['recall']
    pr_auc = metrics['overall']['pr_auc']
    plt.plot(recall, precision, label=f'PR (AUC = {pr_auc:.3f})', linewidth=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{model_name}_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 4. Metrics Bar Chart
    plt.figure(figsize=(10, 6))
    overall = metrics['overall']
    metrics_to_plot = ['accuracy', 'auc', 'f1_score', 'sensitivity', 'specificity']
    values = [overall[m] for m in metrics_to_plot]
    labels = ['Accuracy', 'ROC-AUC', 'F1 Score', 'Sensitivity', 'Specificity']

    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f1c40f']
    bars = plt.bar(labels, values, color=colors)
    plt.ylim([0, 1.0])
    plt.title('Model Performance Metrics')
    plt.ylabel('Score')
    plt.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                 f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{model_name}_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()


def print_metrics(metrics, model_name="Model"):
    """Print formatted metrics."""
    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS - {model_name}")
    print("=" * 60)

    overall = metrics['overall']
    cm = metrics['confusion_matrix']

    print(f"\nOverall Metrics:")
    print(f"  Accuracy:      {overall['accuracy']:.4f}")
    print(f"  ROC-AUC:       {overall['auc']:.4f}")
    print(f"  PR-AUC:        {overall['pr_auc']:.4f}")
    print(f"  F1 Score:      {overall['f1_score']:.4f}")
    print(f"  Sensitivity:   {overall['sensitivity']:.4f}")
    print(f"  Specificity:   {overall['specificity']:.4f}")
    print(f"  Precision:     {overall['precision']:.4f}")

    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {cm['true_negatives']}")
    print(f"  False Positives: {cm['false_positives']}")
    print(f"  False Negatives: {cm['false_negatives']}")
    print(f"  True Positives:  {cm['true_positives']}")

    print(f"\nPer-class Metrics:")
    print(f"  Class 0 (Negative):")
    print(f"    Precision: {metrics['class_0']['precision']:.4f}")
    print(f"    Recall:    {metrics['class_0']['recall']:.4f}")
    print(f"    F1-Score:  {metrics['class_0']['f1_score']:.4f}")
    print(f"    Support:   {metrics['class_0']['support']}")

    print(f"  Class 1 (Positive):")
    print(f"    Precision: {metrics['class_1']['precision']:.4f}")
    print(f"    Recall:    {metrics['class_1']['recall']:.4f}")
    print(f"    F1-Score:  {metrics['class_1']['f1_score']:.4f}")
    print(f"    Support:   {metrics['class_1']['support']}")


# ------------------------------------------------------------------------------
# Main Evaluation Function
# ------------------------------------------------------------------------------
def main():
    """Main evaluation pipeline."""

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(CONFIG['output_dir'], f"eval_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Evaluation started at: {timestamp}")
    print(f"Output directory: {output_dir}")
    print(f"Device: {CONFIG['device']}")
    print(f"Model type: {CONFIG['model_type']}")

    # Load dataset
    print("\nLoading dataset...")
    labels_df = pd.read_csv(CONFIG['labels_csv'])
    print(f"Total samples: {len(labels_df)}")

    # Show class distribution
    class_dist = labels_df['label'].value_counts()
    print(f"Class distribution:")
    print(f"  Positive (1): {class_dist.get(1, 0)} samples")
    print(f"  Negative (0): {class_dist.get(0, 0)} samples")
    print(f"  Ratio: {class_dist.get(1, 0) / class_dist.get(0, 1):.2f}")

    # Create dataset (use full dataset for evaluation)
    dataset = PatchDataset(CONFIG['patch_dataset_dir'], labels_df)
    dataloader = DataLoader(dataset,
                            batch_size=CONFIG['batch_size'],
                            shuffle=False,
                            num_workers=CONFIG['num_workers'])

    # Evaluate best model
    print("\n" + "=" * 60)
    print("EVALUATING BEST MODEL")
    print("=" * 60)

    if os.path.exists(CONFIG['best_model_path']):
        # Load model
        model = load_model(CONFIG['best_model_path'], CONFIG['model_type'], CONFIG['device'])

        # Evaluate
        predictions, labels, probs, filenames = evaluate_model(
            model, dataloader, CONFIG['device'], threshold=CONFIG['threshold']
        )

        # Calculate metrics
        metrics = calculate_metrics(labels, predictions, probs)

        # Print results
        print_metrics(metrics, "Best Model")

        # Save detailed results
        results_df = pd.DataFrame({
            'filename': filenames,
            'true_label': labels,
            'predicted_label': predictions,
            'probability': probs,
            'correct': [int(p == l) for p, l in zip(predictions, labels)]
        })

        # Add confidence level
        results_df['confidence'] = results_df.apply(
            lambda x: x['probability'] if x['predicted_label'] == 1 else 1 - x['probability'],
            axis=1
        )

        results_csv = os.path.join(output_dir, 'predictions.csv')
        results_df.to_csv(results_csv, index=False)
        print(f"\nDetailed predictions saved to: {results_csv}")

        # Save metrics to JSON
        metrics_json = os.path.join(output_dir, 'metrics.json')
        with open(metrics_json, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"Metrics saved to: {metrics_json}")

        # Generate plots
        plot_metrics(metrics, output_dir, "best_model")
        print(f"Visualizations saved to: {output_dir}")

        # Find most confident correct/incorrect predictions
        print(f"\nAnalysis of predictions:")

        # Most confident correct predictions
        correct_high_conf = results_df[results_df['correct'] == 1].nlargest(5, 'confidence')
        print(f"\nMost confident correct predictions:")
        for _, row in correct_high_conf.iterrows():
            print(
                f"  {row['filename']}: True={row['true_label']}, Pred={row['predicted_label']}, Prob={row['probability']:.4f}, Conf={row['confidence']:.4f}")

        # Most confident incorrect predictions (potential model errors)
        incorrect = results_df[results_df['correct'] == 0]
        if len(incorrect) > 0:
            incorrect_high_conf = incorrect.nlargest(5, 'confidence')
            print(f"\nMost confident incorrect predictions (errors):")
            for _, row in incorrect_high_conf.iterrows():
                print(
                    f"  {row['filename']}: True={row['true_label']}, Pred={row['predicted_label']}, Prob={row['probability']:.4f}, Conf={row['confidence']:.4f}")

        # Performance by probability threshold
        print(f"\nPerformance by threshold:")
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        for threshold in thresholds:
            threshold_preds = (np.array(probs) > threshold).astype(int)
            acc = (threshold_preds == labels).mean()
            print(f"  Threshold {threshold:.1f}: Accuracy = {acc:.4f}")

    else:
        print(f"Warning: Best model not found at {CONFIG['best_model_path']}")

        # Try to find and evaluate all epoch checkpoints
        print("\nLooking for epoch checkpoints...")
        checkpoint_files = []
        if os.path.exists(CONFIG['model_dir']):
            checkpoint_files = sorted([f for f in os.listdir(CONFIG['model_dir'])
                                       if f.startswith('epoch') and f.endswith('.pt')])

        if checkpoint_files:
            print(f"Found {len(checkpoint_files)} checkpoint files")

            checkpoint_results = []
            for checkpoint_file in checkpoint_files[:5]:  # Evaluate first 5 for speed
                checkpoint_path = os.path.join(CONFIG['model_dir'], checkpoint_file)
                try:
                    epoch_num = int(checkpoint_file[5:-3])
                    print(f"\nEvaluating {checkpoint_file} (Epoch {epoch_num})...")

                    model = load_model(checkpoint_path, CONFIG['model_type'], CONFIG['device'])
                    predictions, labels, probs, _ = evaluate_model(
                        model, dataloader, CONFIG['device']
                    )

                    auc = roc_auc_score(labels, probs)
                    acc = (np.array(predictions) == np.array(labels)).mean()

                    checkpoint_results.append({
                        'epoch': epoch_num,
                        'auc': auc,
                        'accuracy': acc,
                        'checkpoint': checkpoint_file
                    })

                    del model
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None

                except Exception as e:
                    print(f"Error evaluating {checkpoint_file}: {e}")

            if checkpoint_results:
                results_df = pd.DataFrame(checkpoint_results)
                results_csv = os.path.join(output_dir, 'checkpoint_analysis.csv')
                results_df.to_csv(results_csv, index=False)
                print(f"\nCheckpoint analysis saved to: {results_csv}")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"\nResults saved to: {output_dir}")
    print(f"\nFiles generated:")
    for file in os.listdir(output_dir):
        if file.endswith('.csv') or file.endswith('.json') or file.endswith('.png'):
            print(f"  - {file}")


# ------------------------------------------------------------------------------
# Command Line Interface
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate 3D CNN models on patch dataset')
    parser.add_argument('--model_type', type=str, default='simple',
                        choices=['simple', 'resnet18'],
                        help='Type of model to evaluate (simple or resnet18)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to specific model checkpoint (optional)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Classification threshold')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--data_root', type=str, default='patch_dataset',
                        help='Root directory of patch dataset')
    parser.add_argument('--labels_csv', type=str, default='patch_dataset/labels.csv',
                        help='Path to labels CSV file')

    args = parser.parse_args()

    # Update config with command line arguments
    CONFIG['model_type'] = args.model_type
    CONFIG['batch_size'] = args.batch_size
    CONFIG['threshold'] = args.threshold
    CONFIG['patch_dataset_dir'] = args.data_root
    CONFIG['labels_csv'] = args.labels_csv

    if args.model_path:
        CONFIG['best_model_path'] = args.model_path
        CONFIG['model_dir'] = os.path.dirname(args.model_path) if os.path.dirname(args.model_path) else 'runs/exp1'

    main()
