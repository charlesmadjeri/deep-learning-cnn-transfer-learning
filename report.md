# Transfer Learning with CNNs: Cats vs Dogs Classification

## Introduction

The goal of this work is to investigate which strategy is the best between training a CNN from scratch or using a pretrained CNN fine-tuning it, and especially which fine-tuning strategy is the best. Furthermore, the pretrained model brings good weights that will make our model learn important features without retraining it on a very large dataset.

By replacing first convolutional layers we expect a negative impact on the accuracy as we will lose important parameters to get the meaning of generic low-level features on the pictures. By replacing them we will lose these already well-trained generic detectors and retrain from scratch, which is wasteful.
By replacing last convolutional layers we expect to produce better results than experiment 3 as we will add specific parameters to make the difference between full objects (as full animals) on the pictures.

## Experimental Setup

All experiments use the same CNN architecture and training parameters (learning rate = 0.0001, 50 epochs). Accuracy on the cats and dogs dataset is recorded for each epoch.

- **Experiment 1**: Train a CNN from scratch on the cats and dogs dataset to classify cats and dogs.
- **Pretraining step**: Train the same architecture from scratch on the Stanford Dogs dataset to classify dog breeds, then save the model.
- **Experiment 2**: Load the saved Stanford Dogs model and implement transfer learning, only fine-tuning the output layer to classify cats and dogs. All other layers are frozen. Evaluated on the cats and dogs dataset.
- **Experiment 3**: Load the saved model, replace the first 2 convolutional layers and the output layer with new ones (all other layers frozen), train and evaluate on the cats and dogs dataset.
- **Experiment 4**: Load the saved model, replace the last 2 convolutional layers and the output layer with new ones (all other layers frozen), train and evaluate on the cats and dogs dataset.

## Methodology

For experiments 2-4, the pretrained Stanford Dogs model was loaded and a fresh model of identical architecture was initialized.  
Pretrained weights were copied to all layers not designated for replacement.  
Layers receiving pretrained weights were frozen during training, ensuring only the replaced layers adapted to the new task.  
The experiments differ in which layers are replaced:
- For experiment 2 we only replaced the output layer.
- For experiment 3 we replaced the two first convolutional layers and the output layer.
- For experiment 4 we replaced the two last convolutinal layers and the output layer.

## Results

*[To be filled after running experiments — accuracy per epoch for all 4 experiments]*

| Experiment | Final Accuracy |
|------------|---------------|
| Experiment 1 (scratch, cats/dogs) | |
| Experiment 2 (frozen conv layers) | |
| Experiment 3 (replace first 2 conv) | |
| Experiment 4 (replace last 2 conv) | |

## Discussion

*[To be filled after results — explain why each experiment performed the way it did, connecting to the theory of what early vs late layers detect and the transferability of features]*
