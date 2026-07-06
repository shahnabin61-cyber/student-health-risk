# Student Health Risk Classification

A comprehensive machine learning pipeline for predicting health conditions using patient health metrics and lifestyle data.

## 📋 Project Overview

This project implements a robust classification system to predict health conditions (`at-risk`, `fit`, `unhealthy`) from health and lifestyle data. The solution employs advanced techniques including feature engineering, proper handling of class imbalance, 5-fold cross-validation, and ensemble methods.

**Status:** ✅ Complete | **Framework:** Jupyter Notebook | **ML Framework:** LightGBM

---

## 🎯 Key Features

- **Data-driven approach** with comprehensive exploratory analysis
- **Domain-aware feature engineering** creating meaningful health ratios
- **Imbalanced class handling** via stratification and weighted loss
- **Robust evaluation** using 5-fold stratified cross-validation
- **Ensemble predictions** combining multiple models for improved accuracy
- **Production-ready pipeline** with consistent preprocessing

---

## 📊 Data Pipeline

```
Raw Data
   ↓
Exploratory Analysis (missing values, distributions)
   ↓
Missing Value Imputation (median for numeric, "Missing" category for categorical)
   ↓
Feature Engineering (health ratios: steps_per_minute, calories_per_step, hydration_per_bmi)
   ↓
Categorical Encoding (ordinal mapping + one-hot encoding)
   ↓
Model Training & Cross-Validation
   ↓
Ensemble Predictions & Submission
```

---

## 🔧 Model Architecture

**Algorithm:** LightGBM Classifier  
**Validation:** 5-Fold Stratified Cross-Validation  
**Ensemble:** Majority voting across fold models  
**Class Balance:** Weighted loss + stratified splits

**Hyperparameters:**
- n_estimators: 100
- learning_rate: 0.1
- class_weight: balanced
- random_state: 42

---

## 📈 Performance Metrics

| Metric | Value | Notes |
|--------|-------|-------|
| Balanced Accuracy | Mean CV score | Appropriate for imbalanced classes |
| Cross-Val Std Dev | Consistency indicator | Lower is better |
| Ensemble Method | Majority voting (5-fold) | Reduces individual model variance |

---

## 🛠️ Technical Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.x |
| Data Processing | Pandas, NumPy |
| Machine Learning | scikit-learn, LightGBM |
| Visualization | Matplotlib, Seaborn |
| Evaluation | scikit-learn metrics |

---

## 📁 Project Structure

```
student-health-risk/
├── data/
│   ├── train.csv           # Training dataset
│   ├── test.csv            # Test dataset
│   └── sample_submission.csv
├── notebooks/
│   └── health_analysis.ipynb   # Main analysis pipeline
├── output/
│   ├── submission.csv          # Single model predictions
│   ├── submission_cv.csv       # Ensemble predictions
│   └── feature_importance.png
└── README.md
```

---

## 🔍 Code Quality Assessment

### Strengths ✅

| Aspect | Rating | Details |
|--------|--------|---------|
| Data Exploration | ⭐⭐⭐⭐ | Thorough analysis of missing values, distributions |
| Feature Engineering | ⭐⭐⭐⭐⭐ | Domain-aware ratios, consistent application |
| Encoding Strategy | ⭐⭐⭐⭐ | Smart ordinal + one-hot dual approach |
| Model Selection | ⭐⭐⭐⭐ | LightGBM well-suited for tabular data |
| Cross-Validation | ⭐⭐⭐⭐⭐ | Proper 5-fold stratified implementation |
| Evaluation Metrics | ⭐⭐⭐⭐ | Balanced accuracy correctly prioritized |
| Ensembling | ⭐⭐⭐⭐⭐ | Out-of-fold majority voting |

### Areas for Enhancement 📝

1. **Code Modularity** - Extract preprocessing steps into reusable functions
2. **Error Handling** - Add validation for NaN/inf values after transformations
3. **Configuration** - Use config files for hardcoded parameters
4. **Reproducibility** - Explicit output paths and model persistence
5. **Hyperparameter Tuning** - Systematic grid/random search instead of manual values

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn scipy
```

### Run Pipeline
```bash
jupyter notebook notebooks/health_analysis.ipynb
```

### Output Files
- `submission.csv` - Single model predictions
- `submission_cv.csv` - Ensemble predictions (recommended)
- `feature_importance.png` - Feature importance visualization

---

## 💡 Methodology Highlights

### 1. **Class Imbalance Strategy**
- Stratified train/validation split preserves class distribution
- `class_weight='balanced'` penalizes minority class errors heavily
- Balanced accuracy metric for fair evaluation

### 2. **Feature Engineering**
Three domain-aware ratios capture health intensity and efficiency:
- `steps_per_minute` - Physical activity intensity
- `calories_per_step` - Energy efficiency
- `hydration_per_bmi` - Hydration-to-body-mass ratio

### 3. **Categorical Encoding**
- **Ordinal features** (stress_level, sleep_quality, physical_activity_level) - Custom integer mapping
- **Nominal features** (diet_type, smoking_alcohol, gender) - One-hot encoding
- **Combined preprocessing** ensures train/test alignment

### 4. **Robust Validation**
- 5-fold stratified cross-validation prevents data leakage
- Out-of-fold predictions enable proper ensemble
- Multiple fold evaluation measures consistency

---

## 📊 Model Insights

**Key Findings:**
- Feature importance analysis reveals which health metrics drive predictions
- Engineered ratios often rank highly, validating domain knowledge
- Cross-validation scores show model stability and generalization potential

---

## 🎓 Best Practices Demonstrated

✓ Consistent preprocessing applied identically to train/test  
✓ Stratified cross-validation respects class distribution  
✓ Balanced accuracy prioritized over standard accuracy  
✓ Out-of-fold ensembling reduces overfitting  
✓ Random state fixed for reproducibility  
✓ Feature engineering grounded in domain knowledge  

---

## 📝 Documentation

Each code cell includes:
- Clear step description and purpose
- Reasoning for each decision
- Output verification checks
- Comments explaining complex logic

---

## 🔗 References

- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Imbalanced Classification Guide](https://imbalanced-learn.org/)
- [Scikit-learn Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)

---

## 📧 Notes

- All relative paths assume execution from `notebooks/` directory
- Predictions saved to both root directory and `output/` folder
- Cross-validation significantly improves robustness over single-split evaluation

---

**Last Updated:** July 2026  
**Author:** Data Science Analysis  
**Status:** Production Ready

---

## Overall Code Quality Assessment

### ✅ Major Strengths
1. **Well-structured pipeline:** Clear progression from EDA → preprocessing → modeling → evaluation
2. **Excellent use of cross-validation:** 5-fold stratified CV is best practice
3. **Class imbalance awareness:** Uses `class_weight='balanced'` and stratification
4. **Consistent preprocessing:** Applies transformations identically to train/test
5. **Ensembling:** Out-of-fold predictions combined with majority voting
6. **LightGBM choice:** Appropriate for tabular data, interpretable
7. **Documentation:** Markdown cells explain reasoning

### ⚠️ Areas for Improvement
1. **Code repetition:** Some DRY violations (e.g., feature engineering for train+test)
2. **Hardcoded values:** Column names, mappings, hyperparameters
3. **Limited error handling:** No validation of intermediate steps
4. **Incomplete validation:** Missing NaN/inf checks after transformations
5. **File paths:** Relative paths could fail in different working directories
6. **Reproducibility:** Could benefit from configuration file for parameters
7. **Model persistence:** No saving of trained models between runs
8. **Hyperparameter tuning:** No systematic tuning (appears arbitrary)

### 💡 Recommended Enhancements

#### 1. Create Configuration File (`config.py`)
```python
# Define all constants in one place
RANDOM_STATE = 42
N_FOLDS = 5
TEST_SIZE = 0.2
TARGET_COL = 'health_condition'
NUMERIC_FEATURES = ['sleep_duration', 'heart_rate', 'bmi', ...]
CATEGORICAL_FEATURES = ['diet_type', 'stress_level', ...]
ORDINAL_MAPPINGS = {
    'stress_level': {'Missing': 0, 'low': 1, 'average': 2, 'high': 3},
    ...
}
```

#### 2. Add Logging
```python
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info(f"Train shape: {train_df.shape}")
logger.warning(f"Missing values detected in {col}")
logger.error(f"Imputation failed for {col}")
```

#### 3. Create Utility Functions
```python
def load_data(train_path, test_path):
    """Load and validate datasets."""
    assert os.path.exists(train_path), f"Train file not found: {train_path}"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df

def impute_data(train_df, test_df, numeric_cols, categorical_cols):
    """Impute missing values consistently."""
    # Implementation...
    return train_df, test_df

def encode_features(train_df, test_df, ordinal_mappings):
    """Encode categorical features."""
    # Implementation...
    return train_df, test_df
```

#### 4. Add Model Validation
```python
def validate_predictions(predictions, test_ids, n_samples):
    """Validate prediction output."""
    assert len(predictions) == n_samples, "Prediction count mismatch"
    assert not np.isnan(predictions).any(), "NaN predictions found"
    assert len(test_ids) == n_samples, "ID count mismatch"
    return True
```

#### 5. Enhanced Evaluation Framework
```python
from sklearn.model_selection import cross_validate

# Use sklearn's cross_validate for comprehensive metrics
scoring = {
    'accuracy': 'accuracy',
    'balanced_accuracy': 'balanced_accuracy',
    'precision_weighted': 'precision_weighted',
    'recall_weighted': 'recall_weighted',
    'f1_weighted': 'f1_weighted'
}

cv_results = cross_validate(model, X, y, cv=skf, scoring=scoring)
```

---

## Key Takeaways

| Aspect | Rating | Comment |
|--------|--------|---------|
| Data Exploration | ⭐⭐⭐⭐ | Thorough initial analysis |
| Feature Engineering | ⭐⭐⭐⭐⭐ | Domain-aware ratios, consistent application |
| Encoding Strategy | ⭐⭐⭐⭐ | Smart ordinal+one-hot dual approach |
| Model Selection | ⭐⭐⭐⭐ | LightGBM appropriate for task |
| Cross-Validation | ⭐⭐⭐⭐⭐ | Proper 5-fold stratified CV |
| Evaluation Metrics | ⭐⭐⭐⭐ | Balanced accuracy focus is correct |
| Ensembling | ⭐⭐⭐⭐⭐ | Out-of-fold majority voting is solid |
| Code Organization | ⭐⭐⭐ | Good flow, but lacks modularity |
| Error Handling | ⭐⭐ | Minimal validation of intermediate steps |
| Reproducibility | ⭐⭐⭐ | random_state set, but some path/env issues |

---

## Conclusion

Your analysis pipeline is **well-thought-out and demonstrates strong machine learning fundamentals**. The progression from exploratory analysis through feature engineering to proper cross-validation and ensembling follows best practices. The main areas for enhancement are **code modularization, validation robustness, and explicit configuration management**—all of which will make the code more maintainable and deployable.

**Next Steps:**
1. Refactor common patterns into reusable functions
2. Add comprehensive error handling and validation
3. Implement systematic hyperparameter tuning
4. Create reproducible configuration files
5. Add unit tests for critical preprocessing steps
6. Document assumptions and design decisions

Great work on this analysis! 🎯
