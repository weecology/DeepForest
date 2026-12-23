# The CropModel

## Classifying Objects After Object Detection

One of the most requested features since the early days of DeepForest was the ability to apply a follow-up model to predicted bounding boxes. For example, if you use the 'tree' or 'bird' backbone, you might want to classify each detection with your own model without retraining the upstream detector.

Beginning in version 1.4.0, the `CropModel` class can be used in conjunction with `predict_tile` and `predict_image` methods. The general workflow involves first applying the object detection model, extracting the prediction locations into images (which can optionally be saved to disk), and then applying a second model on each cropped image.

New columns `cropmodel_label` and `cropmodel_score` will appear alongside the object detection model's label and score.

## Benefits

Why would you want to apply a model directly to each crop? Why not train a multi-class object detection model?

While that approach is certainly valid, there are a few key benefits to using CropModels, especially in common use cases:

- **Flexible Labeling**: Object detection models require that all objects of a particular class be annotated within an image, which can be impossible for detailed category labels. For example, you might have bounding boxes for all 'trees' in an image, but only have species or health labels for a small portion of them based on ground surveys. Training a multi-class object detection model would mean training on only a portion of your available data.
- **Simpler and Extendable**: CropModels decouple detection and classification workflows, allowing separate handling of challenges like class imbalance and incomplete labels, without reducing the quality of the detections. Two-stage object detection models can be finicky with similar classes and often require expertise in managing learning rates.
- **New Data and Multi-sensor Learning**: In many applications, the data needed for detection and classification may differ. The CropModel concept provides an extendable piece that allows for advanced pipelines.

## Considerations

- **Efficiency**: Using a CropModel will be slower, as for each detection, the sensor data needs to be cropped and passed to the detector. This is less efficient than using a combined classification/detection system like multi-class detection models. While modern GPUs mitigate this to some extent, it is still something to be mindful of.
- **Lack of Spatial Awareness**: The model knows only about the pixels inside the crop and cannot use features outside the bounding box. This lack of spatial awareness can be a major limitation. It is possible, but untested, that multi-class detection models might perform better in such tasks. A box attention mechanism, like in [this paper](https://arxiv.org/abs/2111.13087), could be a better approach.

## Single Crop Model

Consider a test file with tree boxes and an 'Alive/Dead' label that comes with all DeepForest installations:

```python

import pandas as pd
from deepforest import get_data, main, model

df = pd.read_csv(get_data("testfile_multi.csv"))
path = get_data("SOAP_061.png")

# Set up an untrained crop model, or load a trained one with
# model.CropModel.load_from_checkpoint(<path>)
crop_model = model.CropModel()
crop_model.create_model(num_classes=2)
crop_model.label_dict = {"Alive": 0, "Dead": 1}
crop_model.numeric_to_label_dict = {0: "Alive", 1: "Dead"}

m = main.deepforest()
m.create_trainer()
result = m.predict_tile(path=path, crop_model=crop_model)
```

`create_model` adds a classification head with random weights, so train the model before relying on its labels. `load_from_disk` and `load_from_checkpoint` set the two label dictionaries for you.

```python
result[["label", "score", "cropmodel_label", "cropmodel_score"]].head()
# Output:
#   label     score cropmodel_label  cropmodel_score
# 0  Tree  0.879473            Dead         0.546660
# 1  Tree  0.735771            Dead         0.576570
# 2  Tree  0.732404            Dead         0.511293
# 3  Tree  0.662593            Dead         0.537981
# 4  Tree  0.660793            Dead         0.539800
```

## Multiple Crop Models

You can also pass multiple crop models to `predict_tile`. Each model's predictions and confidence scores will be stored in separate columns.

```python
species_model = model.CropModel()
species_model.create_model(num_classes=3)
species_model.label_dict = {"Fir": 0, "Oak": 1, "Pine": 2}
species_model.numeric_to_label_dict = {0: "Fir", 1: "Oak", 2: "Pine"}

result = m.predict_tile(path=path, crop_model=[crop_model, species_model])
```

```python
result.filter(like="cropmodel").head()
# Output:
#   cropmodel_label_0  cropmodel_score_0 cropmodel_label_1  cropmodel_score_1
# 0              Dead           0.546660               Fir           0.385356
# 1              Dead           0.576570               Fir           0.362169
# 2              Dead           0.511293               Fir           0.405570
# 3              Dead           0.537981               Fir           0.370153
# 4              Dead           0.539800               Fir           0.346021
```

A `CropModel` is a PyTorch Lightning object and can also be used like any other model.

```python

import torch
from deepforest.model import CropModel

# Test forward pass
x = torch.rand(4, 3, 224, 224)
output = crop_model.forward(x)
assert output.shape == (4, 2)
```

## Writing Crops to Disk

We can either classify crops in memory or save them to disk.

```python

import os

crop_model.write_crops(
    root_dir=os.path.dirname(get_data("SOAP_061.png")),
    images=df["image_path"].tolist(),
    boxes=df[["xmin", "ymin", "xmax", "ymax"]].values.tolist(),
    labels=df["label"].tolist(),
    savedir="crops",
)
```

This saves each crop in labeled folders (`Alive/Dead`).

## Training

You can train a new model using PyTorch Lightning:

```python

from deepforest.model import CropModel

crop_model.create_trainer(fast_dev_run=True)
# Get the data stored from the write_crops step above.
crop_model.load_from_disk(train_dir="crops", val_dir="crops")
crop_model.trainer.fit(crop_model)
crop_model.trainer.validate(crop_model)
```

### Sampler

Many classification tasks have imbalanced data, meaning that one class appears many more times than others. This leads to the model often choosing this class, regardless of visual appearance. To reduce this effect, a weighted_sampler randomly chooses images to show in training weighted by their inverse frequency. This means that rarer crops are shown more often to offset the common classes. This leads to better performance for rare classes, but can reduce performance on common classes by a small amount. To activate the sampler, set `balance_classes: True` under `cropmodel` in the config.

# Customizing

The `CropModel` makes very few assumptions about the architecture and simply provides a container to make predictions at each detection. To use your own backbone, override `create_model`. The parent method sets up the metrics, and loading a checkpoint calls `create_model` again, so the backbone is rebuilt before the weights are loaded. Load its checkpoints with the same class: `ResNet101CropModel.load_from_checkpoint(<path>)`.

```python
import torch
from deepforest.model import CropModel
from torchvision.models import resnet101

class ResNet101CropModel(CropModel):
    def create_model(self, num_classes, architecture=None):
        super().create_model(num_classes, architecture)
        self.model = resnet101(weights="DEFAULT")
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, num_classes)

crop_model = ResNet101CropModel()
crop_model.create_model(num_classes=2)
```

## Configuring Image Resize

The CropModel can be configured to resize input images to different dimensions. By default, images are resized to 224x224 pixels, but this can be customized through the config:

```python
from deepforest.model import CropModel

# Using config_args to set custom resize dimensions
crop_model = CropModel(config_args={"resize": [300, 300]})
```

You can also specify this in a config file:

```yaml
cropmodel:
    batch_size: 4
    num_workers: 0
    lr: 0.0001
    resize:
        - 300
        - 300
    resize_interpolation: nearest  # or 'bilinear' (default)
```

The `resize_interpolation` option controls how crops are scaled to the target size. The default is `bilinear`. Use `nearest` when training on small crops where bilinear smoothing would blur important details. This is particularly useful when using custom models that expect different input sizes or when working with high-resolution imagery where preserving more detail is important.

## Custom Transforms

One detail to keep in mind is that the preprocessing transform will differ for backbones. Make sure to check the final lines:

```python
print(crop_model.get_transform(augmentations=["HorizontalFlip"]))

# Output:
# Resize(size=[224, 224], interpolation=bilinear, max_size=None, antialias=None)
# RandomHorizontalFlip(p=0.5)
```

To see the `torchvision` `transform.Compose` statement, you can overwrite this if needed for the `torchvision.ImageFolder` reader when reading existing images.

```python

from torchvision import transforms

def custom_transform(augmentations):
    data_transforms = []
    data_transforms.append(transforms.ToTensor())
    data_transforms.append(crop_model.normalize())
    # Add transforms here
    data_transforms.append(transforms.Resize([300, 300]))
    if augmentations:
        data_transforms.append(transforms.RandomHorizontalFlip(0.5))
    return transforms.Compose(data_transforms)

crop_model.get_transform = custom_transform
```

`predict_tile` does not call `get_transform`. It builds its transform from the `resize`, `resize_interpolation` and `normalize` settings in the `cropmodel` config, so change those to use the same preprocessing for training and prediction:

```python
crop_model = CropModel(
    config_args={
        "resize": [300, 300],
        "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    }
)
```

For further customization, you can subclass the `CropModel` object and change methods such as learning rate optimization, evaluation steps, and all other PyTorch Lightning hooks.

```python
class CustomCropModel(CropModel):
    def training_step(self, batch, batch_idx):
        # Custom training step implementation
        # Add your code here
        return loss

# Create an instance of the custom CropModel
model = CustomCropModel()
```

## Making Predictions Outside of predict_tile

While `predict_tile` provides a convenient way to run predictions on detected objects, you can also use the CropModel directly for classification tasks. This is useful when you have pre-cropped images or want to run classification independently.

### Loading a Trained Model

```python
from deepforest.model import CropModel
from pytorch_lightning import Trainer
from torchvision.datasets import ImageFolder
import numpy as np

# Load a trained model from checkpoint
cropmodel = CropModel.load_from_checkpoint("path/to/checkpoint.ckpt")

# The model will automatically load:
# - The model architecture and weights
# - The label dictionary mapping class names to indices
# - The number of classes
# - Any hyperparameters saved during training
```

### Making Predictions on a Dataset

```python
# Create a validation dataset
from torchvision.datasets import ImageFolder
val_ds = ImageFolder(root=root_dir, transform=cropmodel.get_transform(augmentations=None))

# Get predictions and labels
images, labels, predictions = cropmodel.val_dataset_confusion(return_images=True)

# Create dataloader
crop_dataloader = cropmodel.predict_dataloader(val_ds)

# Run prediction
trainer = Trainer(
    accelerator="gpu",
    devices=1,
    max_epochs=1,
    logger=False,
    enable_checkpointing=False
)
crop_results = trainer.predict(cropmodel, crop_dataloader)

# Process results using the built-in postprocessing method
label, score = cropmodel.postprocess_predictions(crop_results)

# Convert numeric labels to class names
label_names = [cropmodel.numeric_to_label_dict[x] for x in label]
```

### Reloading a Dataset from Disk for Validation

```python
from deepforest.model import CropModel

crop_model = CropModel.load_from_checkpoint("/blue/ewhite/b.weinstein/BOEM/UBFAI Images with Detection Data/classification/checkpoints/d7e956055e23433a8892a8928a357385.ckpt")
crop_model.load_from_disk(
    train_dir="/blue/ewhite/b.weinstein/BOEM/UBFAI Images with Detection Data/classification/crops/train/d7e956055e23433a8892a8928a357385",
    val_dir="/blue/ewhite/b.weinstein/BOEM/UBFAI Images with Detection Data/classification/crops/val/d7e956055e23433a8892a8928a357385"
)
crop_model.create_trainer()
true_label, predicted_label = crop_model.val_dataset_confusion()
```

### Making Predictions on Single Images

You can also make predictions on individual images or batches:

```python
import torch
from PIL import Image

# Load and preprocess a single image
image = Image.open("path/to/image.jpg")
transform = cropmodel.get_transform(augmentations=None)
tensor = transform(image).unsqueeze(0)  # Add batch dimension

# Make prediction
with torch.no_grad():
    output = cropmodel(tensor)
    # Convert to numpy for postprocessing
    output = output.cpu().numpy()
    # Use the same postprocessing method
    label, score = cropmodel.postprocess_predictions([output])
    class_name = cropmodel.numeric_to_label_dict[label[0]]
    confidence = score[0]
```

## Model Architecture and Training

The CropModel uses a ResNet-50 backbone by default, but can be customized with any PyTorch model. The model includes:

- A classification head with the specified number of classes
- Standard image preprocessing (resize to 224x224, normalization)
- Data augmentation during training (random horizontal flips)
- Accuracy and precision metrics for evaluation

### Training

```python
# Initialize model. load_from_disk creates the classification head,
# with one class for each folder name in train_dir and val_dir.
crop_model = CropModel()

# Create trainer
crop_model.create_trainer(
    max_epochs=10,
    accelerator="gpu",
    devices=1
)

# Load data
crop_model.load_from_disk(
    train_dir="path/to/train",
    val_dir="path/to/val"
)

# Train
crop_model.trainer.fit(crop_model)

# Validate
crop_model.trainer.validate(crop_model)

# Save checkpoint
crop_model.trainer.save_checkpoint("model.ckpt")
```

### Evaluation

The model provides several evaluation metrics:

```python
# Get validation metrics
metrics = crop_model.trainer.validate(crop_model)

# Get confusion matrix
images, labels, predictions = crop_model.val_dataset_confusion(return_images=True)
```

### Confusion Matrix Visualization

You can visualize the confusion matrix in several ways:

```python
import matplotlib.pyplot as plt
from torchmetrics.classification import MulticlassConfusionMatrix
import seaborn as sns

# Method 1: Using torchmetrics
metric = MulticlassConfusionMatrix(num_classes=crop_model.num_classes)
metric.update(preds=predictions, target=labels)
fig, ax = metric.plot()
plt.title("Confusion Matrix")
plt.show()

# Method 2: Using seaborn with val_dataset_confusion
images, labels, predictions = crop_model.val_dataset_confusion(return_images=True)
confusion_matrix = np.zeros((crop_model.num_classes, crop_model.num_classes))
for true, pred in zip(labels, predictions):
    confusion_matrix[true][pred] += 1

# Plot with seaborn
plt.figure(figsize=(10, 8))
sns.heatmap(confusion_matrix,
            annot=True,
            fmt='g',
            xticklabels=list(crop_model.label_dict.keys()),
            yticklabels=list(crop_model.label_dict.keys()))
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# Get per-class metrics
from torchmetrics.classification import MulticlassPrecision, MulticlassRecall, MulticlassF1Score

precision = MulticlassPrecision(num_classes=crop_model.num_classes)
recall = MulticlassRecall(num_classes=crop_model.num_classes)
f1 = MulticlassF1Score(num_classes=crop_model.num_classes)

precision_score = precision(torch.tensor(predictions), torch.tensor(labels))
recall_score = recall(torch.tensor(predictions), torch.tensor(labels))
f1_score = f1(torch.tensor(predictions), torch.tensor(labels))

print(f"Precision: {precision_score:.3f}")
print(f"Recall: {recall_score:.3f}")
print(f"F1 Score: {f1_score:.3f}")
```

This will give you a comprehensive view of your model's performance, including:
- A visual confusion matrix showing true vs predicted classes
- Per-class precision, recall, and F1 scores
- The ability to identify which classes are most commonly confused with each other

The confusion matrix is particularly useful for:
- Identifying class imbalance issues
- Finding classes that are frequently confused
- Understanding the model's strengths and weaknesses
- Guiding decisions about data collection and model improvement

## Advanced Usage

### Custom Model Architecture

You can use any PyTorch classification model as the backbone by overriding `create_model`. See [Customizing](#customizing) for an example.

### Custom Training Loop

You can subclass CropModel to customize the training process:

```python
class CustomCropModel(CropModel):
    def training_step(self, batch, batch_idx):
        x, y = batch
        outputs = self.forward(x)
        loss = F.cross_entropy(outputs, y)

        # Add custom metrics
        self.log("custom_metric", value)

        return loss
```

## Pre-2.0 compatability

Before DeepForest 2.0, the CropModel object did not save num_classes or label_dict hyperparameters, making it awkward to reload the checkpoint without these data. The model weights loaded, but the label_dict needed to be supplied independently. This is fixed in 2.0, if you recieve the warning.

```
>>> from deepforest import model
>>> cropmodel = model.CropModel.load_from_checkpoint("/Users/benweinstein/3caaa23614c041eaa7edcc1231cf216b.ckpt")
No model created if model or num_classes is not provided, use load_from_disk to create a model from data directory.
```

pass the num_classes or label_dict to the load_from_checkpoint function.

```
>>> cropmodel = model.CropModel.load_from_checkpoint("/Users/benweinstein/3caaa23614c041eaa7edcc1231cf216b.ckpt",num_classes=61)
```
