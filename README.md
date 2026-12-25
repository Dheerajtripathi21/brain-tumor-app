# Brain Tumor MRI Classifier

A deep learning web app that classifies brain MRI images into four classes: glioma, meningioma, pituitary tumor and no tumor.

**Educational demo only. This is not a medical tool and not a diagnosis. Please consult a doctor.**

[## Live demo](https://brain-tumor-app-9y89rdhqwgmayuwpyogzkw.streamlit.app/)

Add your Streamlit app link here.

## How it works

- VGG16 transfer learning, trained on 5,600 MRI images and tested on 1,600.
- Images are resized to 128 x 128 pixels and scaled to the 0 to 1 range.
- The app downloads the model from Hugging Face (`Dheeraj-2121/brain-tumor-mri`).
- If the model is not confident, the app says "Not sure. Needs expert review."

## Results on 1,600 test images

These are the model's results before the app's "Not sure" rule. Overall accuracy: about 86%.

| Class | Recall |
|---|---|
| Pituitary | 98% |
| Meningioma | 97% |
| No tumor | about 99% |
| Glioma | 50% |

## Limitations

- Glioma is often confused with meningioma.
- Some glioma images were predicted as "no tumor". The "Not sure" rule reduces this but does not remove it.
- With the "Not sure" rule, 131 of 400 glioma images were named glioma, 194 were "Not sure", 72 got the wrong tumor type and 3 got "no tumor".
- Tested on one dataset only, so it may not work on scans from other sources.

## A bug I found and fixed

Predictions were wrong because the class names in the prediction code were in a different order from training. Fixing the order solved it without retraining.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Tech stack

Python, TensorFlow/Keras, VGG16, Streamlit, Hugging Face Hub

## Future work

- Improve glioma recall by retraining.
- Add a validation set.
