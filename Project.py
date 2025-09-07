import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import PCA


# Load the dataset
train_data = pd.read_csv('TrainOnMe.csv')
unlabeled_data = pd.read_csv('EvaluateOnMe-2.csv')

# Separate features and target
X = train_data.drop(columns=['y'])
y = train_data['y']

# Convert string labels to numeric labels using LabelEncoder
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Identify categorical and numerical columns
cat_features = ['x7', 'x12']
num_features = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x8', 'x9', 'x10', 'x11', 'x13']

# Preprocessing pipelines for numerical and categorical data
nmr_transformer = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=min(len(num_features), 11)))  # Ensure PCA component count is valid
])

cat_transformer = OneHotEncoder(handle_unknown='ignore')

# Combine preprocessing into a ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', nmr_transformer, num_features),
        ('cat', cat_transformer, cat_features)
    ]
)

# Define the GradientBoostingClassifier
gb_model = GradientBoostingClassifier(learning_rate=0.3, n_estimators=300, random_state=42)

# Build the model pipeline
clf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', gb_model)
])

# Split the data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train the model
clf.fit(X_train, y_train)

# Predict on the unlabeled dataset
X_test_unlabeled = unlabeled_data
predictions = clf.predict(X_test_unlabeled)

string_predictions = label_encoder.inverse_transform(predictions)

# Save predictions to a file
with open('predictions.txt', 'w') as f:
    for label in string_predictions:
        f.write(f"{label}\n")

# Evaluate on validation data
y_val_pred = clf.predict(X_val)
print(f'Validation Accuracy: {accuracy_score(y_val, y_val_pred)}')
print(classification_report(y_val, y_val_pred, target_names=label_encoder.inverse_transform(range(len(label_encoder.classes_)))))