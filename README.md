# Deepfake Detection with a CNN/RNN Hybrid Model

My CNN/RNN deepfake detector is a hybrid video-classification model that identifies whether a facial video is real or manipulated by combining spatial and temporal analysis. It uses a ResNet-18 convolutional neural network to extract visual features from individual video frames, capturing important facial details and potential manipulation artifacts, and then passes those features into an LSTM-based recurrent neural network to analyze how they evolve across time. This allows the model to detect not only suspicious frame-level patterns but also temporal inconsistencies between frames, which are common in deepfake videos. By learning both what each frame looks like and how the sequence behaves as a whole, the model provides a more robust approach to deepfake detection than methods that examine frames independently.

My CNN/RNN deepfake detector was the primary model I developed and evaluated within a broader team experiment that tested multiple approaches to deepfake detection under the same overall framework. The other models created by my team are included only for experimental comparison context so that the performance of my hybrid approach can be measured against alternative methods. I am not presenting those baseline models as my sole work, but rather showing them to provide a clearer testing context and to demonstrate how my model performed relative to the other approaches explored in the project.

## Project Goal

The project detects whether cropped face images are **real** or **fake**. The full pipeline:

1. extract frames from source videos
2. crop faces and resize them to **224×224**
3. split the processed images into **train / validation / test**
4. train multiple models and compare performance

## CNN/RNN Hybrid Summary

The hybrid model uses:

- a **ResNet-18** backbone to extract spatial features
- a **sequence view of the CNN feature map** by flattening the 7×7 spatial grid into tokens
- an **LSTM** to model those spatial tokens
- a final **linear classifier** for real/fake prediction

In other words, the CNN turns each image into a structured feature map, and the RNN processes that structure before classification.

## How to Run the Hybrid Model

Install dependencies:

```bash
pip install -r requirements.txt
```

Train:

```bash
python -m src.train_hybrid --data-dir data/splits --epochs 10 --batch-size 32 --lr 1e-4
```

Evaluate:

```bash
python -m src.evaluate_hybrid --data-dir data/splits --checkpoint checkpoints/cnn_rnn_spatial_best.pth
```

## Notebooks

- `01_data_preparation.ipynb` builds the dataset pipeline
- `02_cnn_baseline.ipynb` contains the CNN comparison notebook
- `03_vit_baseline.ipynb` contains the Vision Transformer comparison notebook
- `04_forensic_baseline.ipynb` contains the forensic-feature comparison notebook
- `05_cnn_rnn_hybrid.ipynb` contains the CNN/RNN hybrid model I want to emphasize
