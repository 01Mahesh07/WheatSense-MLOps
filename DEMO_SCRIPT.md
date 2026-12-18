# Suggested in-class demonstration (approximately 6 minutes)

1. **Problem (40 seconds):** WheatSense classifies three wheat varieties using seven physical measurements. Explain why automatic classification could support grain sorting and why this is a proof of concept.
2. **Data and preparation (60 seconds):** Show the data source and notebook. Explain class balance, validation and the stratified 70/15/15 split. Show feature scatter and correlation chart. Explain that normalization is fitted only on training data.
3. **Modeling (60 seconds):** Explain the input layer, dense ReLU layers, softmax output and sparse categorical cross-entropy. Show the three configurations and why early stopping helps. Describe the logistic reference and validation-only selection.
4. **Results (60 seconds):** Open MLflow and compare actual runs. Read the selected architecture and measured validation F1 from experiments.csv. Show the confusion matrix and actual held-out test accuracy and macro F1 from metrics.json. Discuss which varieties are confused, if any. Do not invent numbers.
5. **Deployment (60 seconds):** Open the actual cloud URL, enter a held-out row from test_predictions.csv, and click Predict. Compare the true class and predicted class; explain the probability and input range warnings. Show GitHub and README.
6. **Reflection (40 seconds):** Explain small data size, potential distribution shift, the value of reproducible tracking, and next steps such as independent data and calibration. Describe your actual individual contributions.

## Questions to prepare for
- Why use macro F1? It weights each class equally and combines precision and recall.
- Why three sets? Training fits weights, validation selects architecture, test estimates performance on untouched data.
- Why Keras normalization inside the model? Identical preprocessing is used for training and cloud inference.
- Why MLflow? It stores configurations, epoch metrics, artifacts and run IDs for comparison and audit.
- Is highest softmax probability a guarantee? No; confidence may be miscalibrated, especially outside training distribution.
- How would you retrain? Collect labeled data, version the data, repeat validation and compare against the previous model before release.
