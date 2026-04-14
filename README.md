# Alzheimer’s Disease Classification using MRI Images

This project presents a deep learning based system for automatic classification of Alzheimer’s disease stages using MRI brain images. The proposed model combines DenseNet feature extraction with an attention mechanism to capture both local and global structural patterns present in brain MRI scans.

The system is developed in three sprints to demonstrate progressive improvement in dataset preparation, model training, evaluation, and deployment.

---

## Problem Statement

Alzheimer’s disease is a progressive neurological disorder that affects memory and cognitive function. Early detection is important for effective treatment and patient care. MRI imaging provides structural information about the brain, which can be analyzed using deep learning techniques to detect patterns associated with Alzheimer’s disease.

This project aims to develop an AI-based model that classifies MRI brain images into different Alzheimer’s disease stages automatically.

---

## Dataset

MRI brain images are used for multi-class classification into the following categories:

- Non Demented
- Very Mild Dementia
- Mild Dementia
- Moderate Dementia

Images are preprocessed by resizing to 224×224 pixels and normalizing pixel values before being used for training.

---

## Model Architecture

The proposed model integrates:

### DenseNet Feature Extraction
DenseNet architecture improves feature reuse and gradient flow by connecting each layer to every other layer within a dense block.

### Attention Mechanism
A transformer-based attention block is used to capture global relationships between spatial features in MRI images, helping the model focus on important brain regions.

### Regularization Techniques
Dropout, Gaussian Dropout, and Label Smoothing Focal Loss are used to reduce overfitting and improve generalization.

---

## Project Development in Sprints

### Sprint 1 – Dataset Preprocessing
- Loading MRI dataset
- Image resizing and normalization
- Train-validation split
- Data pipeline preparation
- Initial model architecture design

### Sprint 2 – Model Training
- Model training using TensorFlow/Keras
- Hyperparameter tuning
- Learning rate scheduling (Cosine Decay)
- Loss function optimization
- Training accuracy and loss evaluation

### Sprint 3 – Testing and Deployment
- Model evaluation using validation dataset
- Classification report and confusion matrix
- Prediction on unseen MRI images
- Visual prediction grid
- Flask-based UI for image upload and prediction

---

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- Flask
- PIL (Python Imaging Library)

---

## Project Structure
