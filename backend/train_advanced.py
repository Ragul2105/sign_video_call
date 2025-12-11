"""
Advanced ISL Sign Language Model Training

Features:
1. Comprehensive data augmentation
2. Multiple model ensemble (Random Forest + Gradient Boosting + Neural Network)
3. Cross-validation for robust evaluation
4. Feature importance analysis
5. Regularization to prevent overfitting
"""

import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    VotingClassifier,
    AdaBoostClassifier
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import joblib

warnings.filterwarnings('ignore')

# Seed for reproducibility
np.random.seed(42)


def augment_data(X: np.ndarray, y: np.ndarray, augment_factor: int = 2) -> tuple:
    """
    Augment training data with realistic variations
    
    Techniques:
    1. Add small Gaussian noise
    2. Scale features slightly
    3. Small rotations in feature space
    """
    X_augmented = [X]
    y_augmented = [y]
    
    for i in range(augment_factor):
        # Gaussian noise augmentation
        noise_level = 0.02 + 0.01 * i
        X_noisy = X + np.random.normal(0, noise_level, X.shape)
        X_augmented.append(X_noisy)
        y_augmented.append(y)
        
        # Scale augmentation (simulate different hand sizes/distances)
        scale_factor = 1.0 + np.random.uniform(-0.1, 0.1)
        X_scaled = X * scale_factor
        X_augmented.append(X_scaled)
        y_augmented.append(y)
    
    return np.vstack(X_augmented), np.hstack(y_augmented)


def create_ensemble_model():
    """Create an ensemble of diverse models"""
    
    # Random Forest with regularization
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,           # Limit depth to prevent overfitting
        min_samples_split=5,    # Require more samples to split
        min_samples_leaf=3,     # Require more samples in leaf
        max_features='sqrt',    # Use subset of features
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    
    # Gradient Boosting with regularization
    gb = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=8,
        learning_rate=0.1,
        min_samples_split=5,
        min_samples_leaf=3,
        subsample=0.8,          # Use subset of data (stochastic)
        max_features='sqrt',
        random_state=42
    )
    
    # Neural Network with regularization
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.01,             # L2 regularization
        batch_size=32,
        learning_rate='adaptive',
        max_iter=500,
        early_stopping=True,    # Stop when validation score doesn't improve
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42
    )
    
    # AdaBoost for diversity
    ada = AdaBoostClassifier(
        n_estimators=100,
        learning_rate=0.5,
        random_state=42
    )
    
    # Voting ensemble
    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf),
            ('gb', gb),
            ('mlp', mlp),
            ('ada', ada)
        ],
        voting='soft',  # Use probability predictions
        n_jobs=-1
    )
    
    return ensemble


def train_model(csv_path: str, output_path: str):
    """Train and save the model"""
    
    print("=" * 60)
    print("ISL Sign Language Model Training")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading dataset...")
    df = pd.read_csv(csv_path)
    print(f"   Total samples: {len(df)}")
    print(f"   Total signs: {df['Gesture_Name'].nunique()}")
    print(f"   Signs: {sorted(df['Gesture_Name'].unique().tolist())}")
    
    # Prepare features and labels
    X = df.drop(['Gesture_Name'], axis=1).values
    y = df['Gesture_Name'].values
    
    print(f"\n2. Feature shape: {X.shape}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split data
    print("\n3. Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, 
        test_size=0.2, 
        random_state=42, 
        stratify=y_encoded
    )
    
    # Augment training data
    print("\n4. Augmenting training data...")
    X_train_aug, y_train_aug = augment_data(X_train, y_train, augment_factor=2)
    print(f"   Original training samples: {len(X_train)}")
    print(f"   Augmented training samples: {len(X_train_aug)}")
    
    # Scale features
    print("\n5. Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_aug)
    X_test_scaled = scaler.transform(X_test)
    
    # Cross-validation
    print("\n6. Performing 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Train individual models for comparison
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_split=5,
            min_samples_leaf=3, class_weight='balanced', n_jobs=-1, random_state=42
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=150, max_depth=8, learning_rate=0.1,
            subsample=0.8, random_state=42
        ),
        'Neural Network': MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), alpha=0.01,
            early_stopping=True, max_iter=500, random_state=42
        ),
    }
    
    print("\n   Model Performance (Cross-Validation):")
    print("   " + "-" * 45)
    
    best_model = None
    best_score = 0
    
    for name, model in models.items():
        scores = cross_val_score(model, X_train_scaled, y_train_aug, cv=cv, scoring='accuracy')
        mean_score = scores.mean()
        std_score = scores.std()
        print(f"   {name:20s}: {mean_score:.4f} (+/- {std_score:.4f})")
        
        if mean_score > best_score:
            best_score = mean_score
            best_model = model
    
    # Train ensemble
    print("\n7. Training ensemble model...")
    ensemble = create_ensemble_model()
    ensemble.fit(X_train_scaled, y_train_aug)
    
    # Evaluate on test set
    print("\n8. Evaluating on test set...")
    y_pred = ensemble.predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"\n   Ensemble Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Also train best individual model
    print(f"\n9. Training best individual model ({type(best_model).__name__})...")
    best_model.fit(X_train_scaled, y_train_aug)
    y_pred_best = best_model.predict(X_test_scaled)
    best_accuracy = accuracy_score(y_test, y_pred_best)
    print(f"   Best Model Test Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    
    # Choose the better model
    if test_accuracy >= best_accuracy:
        final_model = ensemble
        final_accuracy = test_accuracy
        model_type = "Ensemble"
    else:
        final_model = best_model
        final_accuracy = best_accuracy
        model_type = type(best_model).__name__
    
    print(f"\n   Selected Model: {model_type}")
    
    # Classification report for selected model
    y_pred_final = final_model.predict(X_test_scaled) if model_type == "Ensemble" else y_pred_best
    
    print("\n10. Per-class Performance (Test Set):")
    print("   " + "-" * 50)
    
    # Get class names
    class_names = label_encoder.classes_
    report = classification_report(y_test, y_pred_final, target_names=class_names, output_dict=True)
    
    # Show some examples
    sample_classes = ['A', 'B', 'C', 'L', 'V', 'Y', '1', '5']
    for cls in sample_classes:
        if cls in report:
            prec = report[cls]['precision']
            rec = report[cls]['recall']
            f1 = report[cls]['f1-score']
            print(f"   {cls:5s}: Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}")
    
    # Create pipeline with scaler
    print("\n11. Creating final pipeline...")
    
    # For the final model, we need to retrain on ALL data (train + test) for deployment
    X_all_scaled = scaler.fit_transform(X)
    X_all_aug, y_all_aug = augment_data(X_all_scaled, y_encoded, augment_factor=1)
    
    # Retrain on all data
    if model_type == "Ensemble":
        final_model = create_ensemble_model()
    else:
        final_model = type(best_model)(**best_model.get_params())
    
    final_model.fit(X_all_aug, y_all_aug)
    
    # Save model package
    print("\n12. Saving model...")
    model_package = {
        'model': final_model,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'gestures': list(label_encoder.classes_),
        'feature_count': X.shape[1],
        'model_type': model_type,
        'accuracy': final_accuracy
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"   Model saved to: {output_path}")
    print(f"\n" + "=" * 60)
    print(f"Training Complete!")
    print(f"Final Accuracy: {final_accuracy*100:.2f}%")
    print(f"Supported Signs: {len(class_names)} ({', '.join(sorted(class_names))})")
    print("=" * 60)
    
    return model_package


def main():
    """Main training function"""
    
    # First, generate fresh dataset
    print("Generating comprehensive ISL dataset...")
    from generate_isl_dataset import ISLDatasetGenerator
    
    generator = ISLDatasetGenerator()
    df = generator.generate_dataset(samples_per_sign=200)  # 200 samples per sign
    
    # Save dataset
    dataset_path = 'hand_gesture_dataset.csv'
    df.to_csv(dataset_path, index=False)
    print(f"Dataset saved: {len(df)} samples for {df['Gesture_Name'].nunique()} signs\n")
    
    # Train model
    model_path = 'sign_language_model3.pkl'
    model_package = train_model(dataset_path, model_path)
    
    return model_package


if __name__ == '__main__':
    main()
