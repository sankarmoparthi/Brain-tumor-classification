# 🧠 Robust Brain Tumor Classification using Transfer Learning and Convolutional Neural Networks

## 📌 Project Overview

This project presents a deep learning-based approach for automatic brain tumor classification using MRI images. The system leverages **Transfer Learning** and **Convolutional Neural Networks (CNNs)** to classify brain MRI scans into four categories with high accuracy.

Three deep learning models were implemented and compared:

* CNN (Custom Model)
* AlexNet
* DenseNet121

Among these models, **DenseNet121** achieved the best overall performance with superior validation accuracy and lower validation loss.

---

## 🎯 Objectives

* Develop an automated brain tumor classification system.
* Compare the performance of CNN, AlexNet, and DenseNet121.
* Improve classification accuracy using Transfer Learning.
* Reduce overfitting through image preprocessing and data augmentation.
* Assist healthcare professionals in faster and more reliable diagnosis.

---

## 📂 Dataset

The project uses a Brain MRI dataset containing **four classes**:

* 🧠 Glioma
* 🧠 Meningioma
* 🧠 Pituitary Tumor
* ✅ No Tumor

The dataset contains over **7200 MRI images** divided into training and testing folders.

---

## ⚙️ Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* Google Colab / VS Code

---

## 🧹 Data Preprocessing

The following preprocessing techniques were applied:

* Image resizing
* Pixel normalization
* Data augmentation

  * Rotation
  * Zoom
  * Horizontal & Vertical Flip
  * Width & Height Shift
  * Shear Transformation

These techniques improve model generalization and help reduce overfitting.

---

## 🧠 Deep Learning Models

### 1. CNN

A custom Convolutional Neural Network built from scratch using convolutional, pooling, dropout, and dense layers.

### 2. AlexNet

A deep CNN architecture utilizing ReLU activation, dropout, and multiple convolutional layers for enhanced feature extraction.

### 3. DenseNet121

A transfer learning model pre-trained on ImageNet. Dense connections improve feature reuse, reduce vanishing gradients, and provide better classification performance.

---

## 📊 Performance Comparison

| Model       | Training Accuracy | Validation Accuracy | Validation Loss |
| ----------- | ----------------: | ------------------: | --------------: |
| CNN         |            96.88% |              90.32% |          0.3936 |
| AlexNet     |            99.90% |              99.00% |          0.1128 |
| DenseNet121 |            90.62% |          **99.90%** |      **0.0085** |

**Best Performing Model:** DenseNet121

---

## 📈 Results

The project evaluates the models using:

* Training Accuracy
* Validation Accuracy
* Training Loss
* Validation Loss
* Confusion Matrix
* Precision
* Recall
* F1-Score

DenseNet121 demonstrated excellent generalization with minimal overfitting compared to the other models.

---

## 📁 Project Structure

```text
## 📁 Project Structure

```text
Brain-Tumor-Classification/
│
├── README.md                     # Project documentation
├── .gitignore                    # Ignore unnecessary files
├── Requirements.txt
│
├── models/
│   ├── cnn.py                    # CNN model implementation
│   ├── densenet121.py            # DenseNet121 model
│   └── alexnet.py                # AlexNet model
│
├── dataset/
│   └── dataset_link.txt          # Kaggle dataset link
│
├── images/
│   ├── architecture.png
│   ├── dataset_samples.png
│   ├── cnn_accuracy.png
│   ├── cnn_loss.png
│   ├── densenet_accuracy.png
│   ├── densenet_loss.png
│   ├── alexnet_accuracy.png
│   ├── alexnet_loss.png
│   ├── confusion_matrix.png
│   └── prediction_output.png
│
├── docs/
│   ├── Project_Report.pdf
│   └── Presentation.pdf
│
├── saved_model/
│   └── brain_tumor_model.h5

```

## 📌 Future Enhancements

* Integration of Vision Transformers (ViT)
* Real-time MRI classification
* Explainable AI using Grad-CAM
* Multi-modal medical image analysis
* Deployment as a web application

---

## 👨‍💻 Author

**Sankar**

Bachelor of Technology (Computer Science Engineering)

Deep Learning | Artificial Intelligence | Medical Image Analysis

---

## 📜 License

This project is developed for educational and research purposes.

---

⭐ **If you found this project useful, consider giving the repository a star!**
