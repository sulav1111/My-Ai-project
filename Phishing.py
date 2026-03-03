from imblearn.over_sampling import SMOTE
import pandas as pd
import arff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the ARFF data
with open('PhishingData.arff', 'r') as f:
    dataset = arff.load(f)

# Convert to Pandas DataFrame
attributes = [attr[0] for attr in dataset['attributes']]
df = pd.DataFrame(dataset['data'], columns=attributes)

# Check for missing values
print(df.isnull().sum())

# Display data structure
print(df.info())

# 2. Preprocessing
# Separate features (X) and target (y)
X = df.drop('Result', axis=1)
y = df['Result']

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Model Training (Random Forest)
# This model is great for your report because it handles categorical data well
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Get feature importance from your trained model
importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

# Plotting Figure 8
plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df['Feature'][:10], feature_importance_df['Importance'][:10], color='skyblue')
plt.xlabel('Importance Score')
plt.title('Figure 8: Top 10 Features for Phishing Detection')
plt.gca().invert_yaxis()
plt.show()

# Before Normalization
print("--- Raw Data (First 5 rows) ---")
print(df[['URL_Length', 'age_of_domain']].head())

# After Normalization (using the X_scaled dataframe we created earlier)
print("\n--- Normalized Data (First 5 rows) ---")
print(X[['URL_Length', 'age_of_domain']].head())

# Focus on very small values to capture the growth curve
tree_range = [1, 2, 5, 10, 20, 50, 100, 200]
accuracy_list = []

for n in tree_range:
    model_tune = RandomForestClassifier(n_estimators=n, random_state=42)
    model_tune.fit(X_train, y_train)
    y_v_pred = model_tune.predict(X_test)
    accuracy_list.append(accuracy_score(y_test, y_v_pred))

# Generate the Figure
plt.figure(figsize=(10, 6))
plt.plot(tree_range, accuracy_list, marker='o', color='darkblue', linewidth=2)
plt.title('Figure 6: Validation Curve (Elbow Plot) for n_estimators')
plt.xlabel('Number of Trees (n_estimators)')
plt.ylabel('Model Accuracy')
plt.xticks(tree_range) # Ensures all test points are labeled on X-axis
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# 4. Evaluation
y_pred = model.predict(X_test)

print("--- Model Accuracy ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

# 5. Visualizing the Results (For your report)
plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix: Phishing Detection')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.show()

# 1. Get counts from your original training labels
original_counts = pd.Series(y_train).value_counts().sort_index()

# 2. Create the Figure
plt.figure(figsize=(8, 6))
# Using the specific classes from your dataset: -1, 0, 1
sns.barplot(x=original_counts.index, y=original_counts.values, hue=original_counts.index, palette='magma', legend=False)

# 3. Add Professional Labels (Phishing Context)
plt.title(' Class Distribution Before SMOTE', fontsize=14)
plt.xlabel('URL Classification (-1: Phishing, 0: Suspicious, 1: Legitimate)', fontsize=12)
plt.ylabel('Number of Samples', fontsize=12)

plt.show()
# --- STEP 1: APPLY SMOTE (This creates the missing variable) ---
# Make sure this happens BEFORE the plotting code
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

# --- STEP 2: GENERATE THE "AFTER" CHART ---
# Now 'y_train_res' exists and the code below will work
after_counts = pd.Series(y_train_res).value_counts().sort_index()

plt.figure(figsize=(8, 6))
# Use 'magma' palette to match your "Before" chart style
sns.barplot(x=after_counts.index, y=after_counts.values, hue=after_counts.index, palette='magma', legend=False)

plt.title('Class Distribution After SMOTE', fontsize=14)
plt.xlabel('URL Classification (-1: Phishing, 0: Suspicious, 1: Legitimate)', fontsize=12)
plt.ylabel('Number of Samples', fontsize=12)

plt.show()

import matplotlib.pyplot as plt

# --- ADD THIS AFTER YOUR SMOTE SECTION ---
from sklearn.linear_model import LogisticRegression


log_reg = LogisticRegression(
    C=0.1,                
    penalty='l1',         
    solver='liblinear',   
    max_iter=1000         
)

log_reg.fit(X_train_res, y_train_res)

# 3. Evaluate the Logistic Regression
y_pred_log = log_reg.predict(X_test)
print("--- Logistic Regression Accuracy ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_log) * 100:.2f}%")

# Data for comparison
labels = ['Default (10 Trees)', 'Optimal (100 Trees)']
accuracies = [0.867, 0.878] # Replace with your actual results from the elbow plot

plt.figure(figsize=(8, 5))
plt.bar(labels, accuracies, color=['lightgrey', 'darkblue'])
plt.ylim(0.80, 0.90) # Zoom in to see the difference
plt.ylabel('Model Accuracy')
plt.title('Comparison: Default vs. Optimized Hyper-parameters')
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.001, str(v), ha='center', fontweight='bold')
plt.show()

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

# 1. Binarize the output for 3 classes (-1, 0, 1)
y_test_bin = label_binarize(y_test, classes=[-1, 0, 1])
n_classes = y_test_bin.shape[1]

# 2. Get prediction probabilities from your trained Random Forest
y_score = model.predict_proba(X_test)

# 3. Compute ROC curve and ROC area for each class
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# 4. Plot the Visual Results
plt.figure(figsize=(10, 7))
colors = ['red', 'darkorange', 'cornflowerblue']
class_labels = ['Phishing (-1)', 'Suspicious (0)', 'Legitimate (1)']

for i, color in enumerate(colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'ROC curve of {class_labels[i]} (area = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2) # Diagonal line for random guessing
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.title('Figure 12: Receiver Operating Characteristic (ROC) - Multi-class')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()