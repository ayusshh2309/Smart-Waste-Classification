# Smart Waste Classification Using Deep Learning

## Project Overview

Smart Waste Classification is a deep learning project that automatically classifies waste images into five different categories using Convolutional Neural Networks (CNN) and Transfer Learning.

The project uses the MobileNetV2 pretrained model to recognize different types of waste and predict their categories through an interactive Gradio web application.

## Waste Categories

The model classifies waste into five categories:

1. Biological
2. Glass
3. Metal
4. Paper
5. Plastic

## Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- Transfer Learning
- NumPy
- Matplotlib
- Scikit-learn
- Gradio
- Google Colab

## Model Architecture

This project uses MobileNetV2 with Transfer Learning.

The pretrained MobileNetV2 model is used as a feature extractor, with additional classification layers:

- Data Augmentation
- Rescaling
- MobileNetV2 Feature Extraction
- Global Average Pooling
- Dropout
- Dense Layer with Softmax Activation

## Dataset

Dataset: [Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2)

The dataset contains images belonging to five waste categories.

The dataset is downloaded using KaggleHub in the training notebook.

## Project Structure

```text
Smart-Waste-Classification/
│
├── Smart_Waste_Classification.ipynb
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
└── models/
    └── waste_classifier.keras
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ayusshh2309/Smart-Waste-Classification.git
```

Navigate to the project directory:

```bash
cd Smart-Waste-Classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model Training

1. Open the Jupyter Notebook in Google Colab.
2. Run the notebook cells sequentially.
3. Download the dataset.
4. Prepare the training and validation datasets.
5. Train the MobileNetV2 model.
6. Evaluate the model.
7. Save the trained model.

The trained model should be available at:

`models/waste_classifier.keras`

## Run the Application

After installing the dependencies and placing the trained model in the `models` folder, execute:

```bash
python app.py
```

The Gradio application will launch locally.

Upload a waste image to receive the predicted category and confidence scores.

## Future Improvements

- Fine-tune the pretrained MobileNetV2 model.
- Improve classification accuracy.
- Add more waste categories.
- Deploy the application online.
- Develop a responsive web interface.

## Author

**Ayush**

GitHub: [@ayusshh2309](https://github.com/ayusshh2309)
