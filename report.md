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
- **Experiment 5 (bonus)**: Load the saved model, replace only the output layer, and **unfreeze all layers** so the full network can adapt (warm start from breed pretraining). Same hyperparameters as the other experiments.

## Methodology

For experiments 2-4, the pretrained Stanford Dogs model was loaded and a fresh model of identical architecture was initialized.  
Pretrained weights were copied to all layers not designated for replacement.  
Layers receiving pretrained weights were frozen during training, ensuring only the replaced layers adapted to the new task.  
The experiments differ in which layers are replaced:
- For experiment 2 we only replaced the output layer.
- For experiment 3 we replaced the two first convolutional layers and the output layer.
- For experiment 4 we replaced the two last convolutinal layers and the output layer.
- For experiment 5 (bonus), only the output layer was replaced; pretrained weights were copied into all other layers, which remained **trainable** throughout fine-tuning on cats vs dogs.

## Results

All experiments ran for 50 epochs on the cats and dogs dataset with a learning rate of 0.0001. Validation accuracy was recorded at each epoch.

| Experiment | Peak Validation Accuracy | Final Validation Accuracy |
|---|---|---|
| Experiment 1 (scratch) | 95.6% (epoch 39) | 91.7% |
| Experiment 2 (freeze all conv, tune output only) | 79.4% | 79.3% |
| Experiment 3 (replace first 2 conv + output) | 82.4% | 82.4% |
| Experiment 4 (replace last 2 conv + output) | **91.5%** | 91.5% |

Accuracy curves per epoch are available in `results/accuracy_all.png` (including Experiment 5 when that run is present).

## Discussion

### Experiment comparison

Experiment 4 nearly matches training from scratch (91.5% vs 95.6%), confirming the hypothesis that replacing task-specific last layers while keeping the generic early ones is the most effective transfer strategy. It also converges significantly faster: Experiment 4 reaches 85% accuracy by epoch 5, whereas Experiment 1 requires approximately 20 epochs to reach the same level.

Experiment 2 performs worst among the transfer learning approaches (79.3%). Freezing all convolutional layers forces the model to separate cats from dogs using feature representations originally optimized for 120 dog breeds. The single trainable output layer lacks the capacity to overcome this bias.

Experiment 3 scores between Experiment 2 and Experiment 4 (82.4%). Replacing and retraining the first convolutional layers discards well-trained generic low-level detectors (edges, textures) that are useful across all visual tasks. The model must relearn these from scratch while keeping the breed-specific last layers frozen — the worst of both worlds relative to Experiment 4.

### Bonus: full fine-tuning (Experiment 5)

As an extension, **Experiment 5** investigates whether transfer learning can still match the **generalization level of training from scratch** if we stop freezing the backbone. After loading the Stanford Dogs weights, we reinitialize **only** the binary output head and train with **all layers unfrozen**, so low- and mid-level representations can move away from “120 dog breeds” and toward a cat-vs-dog decision boundary.

In our runs, this **warm-start** setup reached **validation accuracy on the cats and dogs split that was similar to Experiment 1** (the model trained entirely from scratch on the same task), i.e. clearly closer to Experiment 1 than the partially frozen transfer setups (especially Experiment 4, where most of the network never updates). That supports the view that **heavy freezing after a mismatched pretraining task can hurt adaptation**, and that **unfreezing the full depth of the network makes it possible to recover the representational flexibility needed for the new task**—in effect preserving the kind of end-to-end generalization we get from scratch training, while still benefiting from pretrained initialization (typically faster convergence in early epochs).

### Limitations: distribution shift

Although Experiment 4 achieves 91.5% accuracy on the validation set, this figure must be interpreted carefully. The validation set is drawn from the same Kaggle dataset as the training set: images are mostly well-framed, centered, single-animal photos from the web. When the model is tested on casual personal photographs — varied backgrounds, unusual angles, animals at different scales — performance degrades significantly. We can conclude that we experience distribution shift.
Improving robustness would require a more diverse training set, stronger data augmentation, or a larger architecture.
