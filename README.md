# Large Scale Fish Image Classification Using CNN

## Project Overview
This project uses a custom convolutional neural network (CNN) to classify seafood images into nine categories. The Streamlit application displays the predicted class and confidence score.

## Dataset
[A Large Scale Fish Dataset](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset)

- Total images: 9,000
- Training images: 7,200
- Test images: 1,800
- Image size: 128 × 128 pixels
- Training epochs: 20

## Classes
- Black Sea Sprat
- Gilt-Head Bream
- Hourse Mackerel
- Red Mullet
- Red Sea Bream
- Sea Bass
- Shrimp
- Striped Red Mullet
- Trout

## Preprocessing
RGB images are resized to 128 × 128 pixels and normalized to [0, 1].

## Model Performance
| Metric | Result |
|---|---:|
| Accuracy | 95.50% |
| Precision (macro) | 96.17% |
| Recall (macro) | 95.51% |
| F1-score (macro) | 95.64% |
| Correct predictions | 1719 |
| Incorrect predictions | 81 |

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Usage
Upload a JPG, JPEG or PNG image to obtain a predicted class and confidence score.

## Limitations
The test dataset was also used for validation during training. The model recognizes only the nine dataset classes and may incorrectly classify unfamiliar species with high confidence. Confidence is not the same as overall model accuracy.

## Conclusion
The CNN model achieved 95.50% accuracy on the test dataset. VGG19 achieved the highest performance in the comparison of the two models under the current experimental conditions.
