# Brain Tumor Recognition and Segmentation Project Based on MRI Images

## Project Overview

This project is a brain tumor recognition and segmentation system based on MRI images, utilizing the Br35H brain tumor dataset downloaded from Kaggle. The project implements functions to detect the presence of tumors in brain MRI images and perform precise segmentation of tumor regions.

## Project Structure

### The code/ directory contains four subfolders:

#### 1. data_preprocess/ - Data Preprocessing
- Construct brain tumor segmentation masks from the original dataset
- Data augmentation processing to improve model generalization

#### 2. classification/ - Tumor Recognition and Classification
- Data loader for classification tasks
- CNN convolutional neural network model
- Model training code
- **Function**: Determine whether a single image contains a tumor

#### 3. segmentation/ - Tumor Region Segmentation
- Data loader for segmentation tasks
- U-Net based image segmentation model
- Dice loss function implementation
- Model training code
- **Function**: Precisely segment tumor regions in images

#### 4. predict/ - Model Prediction and Result Visualization
- Data loader for unlabeled data
- Main prediction function
- **Function**: Comprehensive judgment and annotation of input images using trained models

## System Workflow

### Data Processing Flow
1. **Data Preprocessing** → 2. **Model Training** → 3. **Prediction and Recognition**

### Prediction Decision Logic
The system integrates results from both classification and segmentation models, categorizing recognition results into three classes:
- ✅ **Contains Tumor** - Confirmed presence of tumor regions
- ❌ **No Tumor** - Confirmed absence of tumor
- ⚠️ **Requires Further Identification** - Uncertain results requiring manual review

## Technical Features

### Model Architecture
- **Classification Task**: CNN convolutional neural network
- **Segmentation Task**: U-Net based architecture
- **Loss Function**: Dice loss function for optimized segmentation performance

### Data Processing
- Complete data preprocessing pipeline
- Data augmentation techniques to enhance model robustness
- Automatic generation of tumor segmentation masks

### Prediction Output
- Visual annotation of results
- Triple classification judgment mechanism
- Integrated model decision-making

## Usage Instructions

### 1. Data Preparation
Run preprocessing code in `data_preprocess/`

### 2. Model Training
- Classification model: Run training code in `classification/`
- Segmentation model: Run training code in `segmentation/`

### 3. Prediction Usage
Run prediction functions in `predict/`, input MRI images to obtain recognition results

## Dataset Information

- **Dataset**: Br35H Brain Tumor Dataset
- **Source**: Kaggle
- **Content**: Brain MRI images with corresponding tumor annotations

## Application Scenarios

- 🏥 Medical imaging assisted diagnosis
- 🔬 Medical research and analysis
- 📚 Medical education demonstrations
- 💡 Algorithm research reference

## Important Notes

- This project is for research and learning purposes only
- Actual medical diagnosis should combine professional doctor's judgment
- Ensure relevant dependency libraries are properly installed before use

---

*This project provides a complete solution for automatic brain tumor recognition and segmentation, combining deep learning and computer vision technologies to help improve the efficiency and accuracy of brain tumor diagnosis.*
