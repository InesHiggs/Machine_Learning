import pandas as pd

# Load the two output files
correct_predictions_file = 'Correction.txt'
my_predictions_file = 'predictions_2.txt'

# Read the correct predictions from the text file
with open(correct_predictions_file, 'r') as f:
    correct_predictions = [line.strip() for line in f.readlines()]

# Read my predictions from the text file
with open(my_predictions_file, 'r') as f:
    my_predictions = [line.strip() for line in f.readlines()]

# Ensure the two lists have the same length
if len(correct_predictions) != len(my_predictions):
    raise ValueError("The two prediction files do not have the same number of entries.")

# Calculate the number of matches
matches = sum(1 for correct, my_pred in zip(correct_predictions, my_predictions) if correct == my_pred)

# Calculate the percentage of correct predictions
total_predictions = len(correct_predictions)
accuracy_percentage = (matches / total_predictions) * 100

# Output the result
print(f"Total Predictions: {total_predictions}")
print(f"Matches: {matches}")
print(f"Accuracy Percentage: {accuracy_percentage:.2f}%")
