# Model B: Frozen VGG16 Transfer Learning

## Project

**Course:** AIE231 -- Neural Networks\
**Dataset:** PlantVillage\
**Task:** Multiclass plant disease classification\
**Model owner:** Role 4 -- Model Architect\
**Framework:** TensorFlow / Keras

This document describes Model B, which uses a pretrained VGG16
convolutional base with frozen weights and a newly trained
classification head.

## 1. Model objective

Model B applies **transfer learning** to classify PlantVillage leaf
images into 39 classes.

VGG16 is initialized with ImageNet pretrained weights. Its convolutional
base is kept frozen, while a new classification head is trained for the
PlantVillage task. Freezing the base preserves its pretrained visual
features and reduces the number of parameters updated during training.

## 2. Input and preprocessing

  Setting                                                Value
  ------------------------------------------------ -----------
  Input image size                                   224 × 224
  Color channels                                       3 (RGB)
  Number of classes                                         39
  Batch size                                                32
  Dataset pixel range before VGG16 preprocessing      \[0, 1\]

The data pipeline reads each image, decodes it as RGB, resizes it to 224
× 224, converts it to floating point, scales pixel values to \[0, 1\],
and converts the class label to a one-hot vector of length 39.

### VGG16-specific preprocessing

VGG16's ImageNet preprocessing expects pixel values on the 0--255 scale
before channel conversion and mean subtraction. Since the data pipeline
scales images to \[0, 1\], the model first multiplies the input by 255
and then applies:

``` python
tf.keras.applications.vgg16.preprocess_input(images)
```

This keeps the preprocessing expected by the pretrained VGG16 weights
inside the model.

## 3. Architecture

``` text
Input image: 224 × 224 × 3
        |
        v
VGG16 preprocessing
        |
        v
VGG16 convolutional base
(pretrained on ImageNet, frozen)
        |
        v
Feature maps: 7 × 7 × 512
        |
        v
Global Average Pooling
        |
        v
Feature vector: 512
        |
        v
Dense layer: 256 units, ReLU
        |
        v
Dropout: 0.5
        |
        v
Dense layer: 39 units, Softmax
        |
        v
Class probabilities
```

### Layer descriptions

  -----------------------------------------------------------------------
  Component               Output shape (per       Purpose
                          image)                  
  ----------------------- ----------------------- -----------------------
  Input                   224 × 224 × 3           Receives an RGB leaf
                                                  image

  VGG16 preprocessing     224 × 224 × 3           Applies preprocessing
                                                  expected by ImageNet
                                                  VGG16 weights

  VGG16 convolutional     7 × 7 × 512             Extracts visual
  base                                            features; all base
                                                  layers are frozen

  Global Average Pooling  512                     Reduces each feature
                                                  map to one value

  Dense (256, ReLU)       256                     Learns task-specific
                                                  combinations of
                                                  extracted features

  Dropout (0.5)           256                     Regularizes the
                                                  classifier during
                                                  training

  Dense (39, Softmax)     39                      Produces a probability
                                                  for each class
  -----------------------------------------------------------------------

The batch dimension is omitted from the output shapes.

### Layer-choice justifications

-   **VGG16:** Provides pretrained visual feature extraction from
    ImageNet.
-   **Global Average Pooling:** Converts spatial feature maps into a
    compact vector and avoids the large parameter count that a Flatten
    layer would introduce.
-   **Dense layer with ReLU:** Learns a task-specific representation for
    the 39 classes.
-   **Dropout:** Randomly drops a proportion of activations during
    training to help reduce overfitting.
-   **Softmax output:** Produces class probabilities for a mutually
    exclusive multiclass classification task.

## 4. Parameter calculation

The VGG16 convolutional base contains **14,714,688 parameters**.

### Dense layer: 512 inputs → 256 units

``` text
Parameters = (input_features × units) + units
           = (512 × 256) + 256
           = 131,328
```

### Output layer: 256 inputs → 39 units

``` text
Parameters = (input_features × units) + units
           = (256 × 39) + 39
           = 10,023
```

### Total parameters

  Component                        Parameters Trainability
  -------------------------- ---------------- ---------------
  VGG16 convolutional base         14,714,688 Non-trainable
  Dense (256)                         131,328 Trainable
  Dense (39)                           10,023 Trainable
  **Total**                    **14,856,039** 
  **Trainable**                   **141,351** 
  **Non-trainable**            **14,714,688** 

These counts were checked against the Keras model summary.

## 5. Training configuration

  Hyperparameter             Value
  -------------------------- --------------------------------------
  Architecture               VGG16 with frozen convolutional base
  Pretrained weights         ImageNet
  Optimizer                  Adam
  Learning rate              0.0001
  Loss function              Categorical cross-entropy
  Training metric            Accuracy
  Batch size                 32
  Input resolution           224 × 224
  Number of output classes   39

### Callbacks and regularization

-   **Dropout:** Rate of 0.5 in the classification head.
-   **EarlyStopping:** Monitors validation loss, uses patience of 5
    epochs, and restores the best weights.
-   **ModelCheckpoint:** Saves the best model according to validation
    loss.
-   **ReduceLROnPlateau:** Reduces the learning rate by a factor of 0.2
    when validation loss stops improving, with a minimum learning rate
    of `1e-7`.

The checkpoint was saved to:

``` text
/content/drive/MyDrive/best_vgg16_frozen.keras
```

The checkpoint was confirmed to exist in Google Drive and had an
approximate size of 57.84 MB.

## 6. Dataset split used for the experiment

After excluding one zero-byte image, the working dataset contained
55,447 images.

A stratified split was used:

  Subset             Images
  ------------ ------------
  Training           38,812
  Validation          8,317
  Testing             8,318
  **Total**      **55,447**

The split used `random_state=42`. The validation set was used for
development evaluation. The held-out test set is reserved for final
evaluation.

## 7. Validation results

The saved Model B checkpoint was restored and evaluated on the
validation set.

  Metric                              Result
  ----------------------------- ------------
  Validation accuracy             **96.43%**
  Validation Macro-F1             **94.89%**
  Validation images evaluated          8,317

### Selected per-class F1 observations

  Class                         F1-score
  --------------------------- ----------
  Tomato Early blight               0.79
  Corn Gray leaf spot               0.81
  Potato healthy                    0.82
  Tomato Target spot                0.84
  Corn Northern Leaf Blight         0.89
  Tomato Leaf Mold                  0.89
  Tomato Spider mites               0.90

These results suggest that the model performs well overall, while some
visually similar or more challenging classes remain harder to
distinguish. These selected values should be considered alongside the
complete classification report and confusion matrix.

**Important:** These are validation results, not test-set results. They
must not be reported as final test performance.

## 8. Reproducibility notes

To reproduce the experiment:

-   Use the same 39-class label mapping.
-   Use the same train/validation/test split or preserve the saved
    split.
-   Resize images to 224 × 224.
-   Apply dataset scaling and VGG16 preprocessing in the same order.
-   Keep the VGG16 convolutional base frozen.
-   Use the stated optimizer, learning rate, loss, and batch size.
-   Record the TensorFlow/Keras version and random seeds in the
    experiment log.
-   Evaluate the final selected model on the test set only after model
    selection is complete.

The model checkpoint contains the trained model weights. The label
encoder or class-name mapping should also be saved so that output
indices can be translated back into class names.

## 9. Limitations and next comparison

Model B uses a frozen feature extractor. This reduces the number of
trainable parameters, but it also means that the convolutional features
cannot adapt to the specific visual characteristics of PlantVillage
images.

Model C addresses this limitation by fine-tuning the final VGG16 block
with a smaller learning rate. The comparison between Model B and Model C
should use the same data split and evaluation metrics.

Further project-level requirements, such as optimizer comparisons,
ablation studies, multiple random seeds, and final test-set evaluation,
should be documented in the shared experiment log and final report. They
are not claimed as completed in this Model B document.
