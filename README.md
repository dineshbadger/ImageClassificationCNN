# Image Classification using CNN

## Introduction

This is an image classification project that I completed during my Machine Learning internship. The aim of this project is to classify natural scene images into six different categories. Instead of building a CNN from scratch, I used the MobileNetV2 pre-trained model because it gives good accuracy and takes less time to train.

## Categories

The model can identify the following image classes:

* Buildings
* Forest
* Glacier
* Mountain
* Sea
* Street

## Tools Used

* Python
* TensorFlow
* Keras
* MobileNetV2
* NumPy
* Matplotlib

## Project Files

* `main.py` - Main program
* `dataset/` - Training, testing and validation images
* `requirements.txt` - Required Python packages
* `image_classifier.h5` - Trained model
* `README.md` - Project documentation

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the program:

```bash
python main.py
```

## Training Details

* Model: MobileNetV2
* Optimizer: Adam
* Loss Function: Categorical Crossentropy
* Epochs: 5
* Image Size: 224 × 224

## Result

The model was trained successfully and saved as `image_classifier.h5`. It can classify images into six different scene categories with good accuracy.

## Conclusion

This project helped me understand how transfer learning works and how pre-trained models can be used for image classification. I also learned how to prepare datasets, train a model, and save the trained model for future use.

## Author

Dineshkumar S
