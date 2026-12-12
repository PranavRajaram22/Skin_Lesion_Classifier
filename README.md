# Skin Lesion Classifier

7-class skin lesion classifier on the HAM10000 dataset, with transfer learning from EfficientNetV2B1.

Note: This model was created solely as a research project for my portfolio. Please do not use this as a clinical or diagnostic tool under any circumstances.


Sources:

https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000/data [1]

https://my.clevelandclinic.org/health/diseases/24296-skin-lesions [2]

https://www.codetrade.io/blog/grad-cam-a-complete-guide-with-example/ [3]

https://arxiv.org/abs/1610.02391 [4]

https://challenge.isic-archive.com/landing/2018/47/ [5]

https://en.wikipedia.org/wiki/Precision_and_recall [6]

https://www.mayoclinic.org/diseases-conditions/melanoma/symptoms-causes/syc-20374884 [7]

https://doi.org/10.1038/sdata.2018.161 [8]

https://arxiv.org/abs/2104.00298 [9]


**About the data and dataset**

The dataset used was the HAM10000 dataset [1][8]. It consists of 10015 dermoscopic (magnified, close-up) images of skin lesions, and each image belongs to 1 of 7 classes. Some lesions were photographed more than once, so there are fewer unique lesions than images. A skin lesion is defined as an area on the skin that is different from the skin around it [2]. Most are not cancerous and harmless (benign), but some are cancerous, or are a symptom of infections and autoimmune diseases. The 7 classes along with their acronyms are listed below. Note that acronyms will be the naming scheme for this README.


1. Melanoma (mel) | Count in dataset: 1113
2. Melanocytic Nevus (nv) | Count in dataset: 6705
3. Basal Cell Carcinoma (bcc) | Count in dataset: 514
4. Actinic Keratosis / Intraepithelial Carcinoma (akiec) | Count in dataset: 327
5. Benign Keratosis-like Lesion (bkl) | Count in dataset: 1099
6. Dermatofibroma (df) | Count in dataset: 115
7. Vascular Lesion (vasc) | Count in dataset: 142


<img width="1874" height="960" alt="image" src="https://github.com/user-attachments/assets/f8cdd06d-8efb-4c77-883f-67b18c5c6f32" />
[5]

**The Method**

First, the images were downloaded from Kaggle directly [1] into the project folder using code in download_files.py. Then, data was processed and grouped into viable training, validation, and testing splits. This was done using scikit-learn's StratifiedGroupKFold class. This class creates subsets of data, known as "folds", and ensures that 1. all of the photos of 1 lesion are in the same fold and 2. that the distribution of classes in each fold roughly matches the original distribution of the classes in the dataset. This prevents photos of the same lesion from appearing in both training and testing data, which would make the test scores unrealistically high. This class was used twice. First, 1 of 5 folds was held out as testing data. Then, the remaining data was split again into 6 folds, and 1 was held out as validation data. This created 3 splits of data: training data (6676 images, about 67%), validation data (1335 images, about 13%), and testing data (2004 images, about 20%).

Next, the model was created. The model is based on EfficientNetV2B1 [9] from TensorFlow, pretrained on images from ImageNet. Inputs were taken in as 240 pixels by 240 pixels (resized from the original 600 by 450), with 3 color channels. After EfficientNetV2B1, GlobalAveragePooling and Dropout of 20% were added. The EfficientNet layers were frozen for the first round of training. Next, a dense head with 7 neurons and a softmax activation was added. It is this head that gets trained. The EfficientNet layers were frozen so that the large early gradients from the randomly initialized head could not damage the pretrained ImageNet features.

Finally, the model was trained on the images for up to 15 epochs, with an Adam optimizer at a learning rate of 10^-3, and sparse categorical crossentropy as the loss because the classes are encoded as integers. Since the dataset is very imbalanced (nv is 67% of all images), class weights were used so that mistakes on rare classes cost more. The weight of class c is w_c = N / (7 × n_c), where N is the number of training images and n_c is the number of training images in class c. For example, df gets a weight of about 12, while nv gets about 0.2. Furthermore, early stopping with a patience of 3 and model checkpoints were enabled, both monitoring the validation loss.

After training, evaluate.py was used on the model (best.keras) using the validation data (1335 images). As implied, this model has neither fine-tuning nor data augmentation involved. Below are the classification report and the confusion matrices (regular and normalized).

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| akiec        |        0.25 |     0.57 |       0.35 |        44 |
| bcc          |        0.43 |     0.52 |       0.47 |        69 |
| bkl          |        0.57 |     0.55 |       0.56 |       146 |
| df           |        0.2  |     0.73 |       0.31 |        15 |
| mel          |        0.39 |     0.6  |       0.47 |       148 |
| nv           |        0.96 |     0.74 |       0.84 |       894 |
| vasc         |        0.49 |     0.89 |       0.63 |        19 |
| accuracy     |        0.69 |     0.69 |       0.69 |      1335 |
| macro avg    |        0.47 |     0.66 |       0.52 |      1335 |
| weighted avg |        0.79 |     0.69 |       0.72 |      1335 |


<img width="802" height="680" alt="image" src="https://github.com/user-attachments/assets/ae442904-71be-41c9-a842-aafcf4101815" />
<img width="796" height="680" alt="image" src="https://github.com/user-attachments/assets/6c9e2832-c9b6-4014-b31e-891e7be634c1" />

The accuracy row in the above table is not informative on its own. This is because guessing nv for every single image already gives an accuracy of 0.67 (894/1335).
The most relevant numbers are:

- Macro-F1, the macro avg of the F1 score (0.52): Macro-F1 averages the F1 scores of all 7 classes equally, so rare classes count as much as nv. This number indicates that the model is okay on overall reliability. It is much better than random guessing in proportion to class frequencies (0.14), but low scores on df (0.31) and akiec (0.35) bring the model's reliability down.
- Macro-recall (0.66): This number indicates that, averaged over the 7 classes, the model correctly identifies 66% of the images in a class.
- Macro-precision (0.47): This indicates that, averaged over the 7 classes, the model's predictions for a class are correct less than half the time. This shows that the model over-flags: it raises many false alarms. This is an expected side effect of the class weights, which push the model to predict rare classes more often, trading precision for recall.
- mel recall (0.6): This indicates that the model misses about 4 out of every 10 images of mel [6]. This is not safe for diagnosis, as melanoma can be deadly [7].
- mel precision (0.39): This indicates that about 6 of every 10 images the model flags as mel are not mel [6]. Most of these come from identifying nv as mel, as the 2 look similar. The confusion matrices support this. Of the 138 false mel predictions, 111 (80%) were nv and 21 (15%) were bkl. This similarity will be explored using Grad-CAM later.
- vasc recall (0.89): This indicates that the model correctly identifies almost 9 out of 10 vasc images, even though there are so few vasc images for training. This may be because vasc looks very distinct compared to the other lesions. However, with only 19 vasc validation images, 1 image changes vasc recall by about 5 points (1/19 is approximately equal to 0.053), so this number is noisy.

Overall, the model, with basic training, has uneven performance. It is most reliable on nv, the most common class (F1 0.84), and weakest where lesions look alike or there are few training images, e.g. mel/nv confusion and df (F1 0.31, from only 15 validation images, so this score is also noisy).


**Data augmentation, fine-tuning, and final model selection**

Based on the classification report and confusion matrices, the model could use some improvement. The baseline had a Macro-F1 of 0.52 and had difficulty distinguishing between mel and nv.

First, fine-tuning was implemented. The last 30 layers of EfficientNetV2B1 were unfrozen, except for BatchNormalization layers, which were kept frozen so their pretrained ImageNet statistics would not change. The learning rate dropped to 10^-5. Training ran for up to 15 epochs, patience for early stopping increased to 5 epochs, and class weights were kept the same. Macro-F1 went unchanged from the baseline model to the finetuned model. Below is the classification report for the fine-tuned model, again evaluated on the validation data. 

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| akiec        |        0.27 |     0.45 |       0.34 |        44 |
| bcc          |        0.43 |     0.58 |       0.49 |        69 |
| bkl          |        0.52 |     0.67 |       0.59 |       146 |
| df           |        0.23 |     0.67 |       0.34 |        15 |
| mel          |        0.41 |     0.58 |       0.48 |       148 |
| nv           |        0.96 |     0.74 |       0.83 |       894 |
| vasc         |        0.47 |     0.79 |       0.59 |        19 |
| accuracy     |        0.7  |     0.7  |       0.7  |      1335 |
| macro avg    |        0.47 |     0.64 |       0.52 |      1335 |
| weighted avg |        0.78 |     0.7  |       0.72 |      1335 |

As stated before, the Macro-F1 went unchanged from the baseline model to the finetuned model. Furthermore, while df precision increased from 0.2 to 0.23, akiec recall dropped from 0.57 to 0.45. 

No noticeable improvement occurred due to finetuning, so data augmentation was added to the baseline in hopes of increasing the Macro-F1. This would be helpful as some classes had only a few images in the training data, and randomly varying every training image gives those classes more variety, which would presumably increase their F1 scores, and therefore the Macro-F1. Random horizontal and vertical flips were applied to each training image, then random rotations of up to ±36° (0.1 × 2π rad = 0.2π rad), and then random zooms in or out of up to 10%. These layers are only active during training, so validation and test images were not changed. Other than augmentation, all settings were the same as the baseline. Below is the classification report of the augmented model, again evaluated on validation data. 

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| akiec        |        0.3  |     0.32 |       0.31 |        44 |
| bcc          |        0.53 |     0.29 |       0.37 |        69 |
| bkl          |        0.43 |     0.62 |       0.51 |       146 |
| df           |        0.1  |     0.8  |       0.17 |        15 |
| mel          |        0.31 |     0.59 |       0.4  |       148 |
| nv           |        0.95 |     0.63 |       0.76 |       894 |
| vasc         |        0.36 |     0.84 |       0.5  |        19 |
| accuracy     |        0.6  |     0.6  |       0.6  |      1335 |
| macro avg    |        0.43 |     0.58 |       0.43 |      1335 |
| weighted avg |        0.76 |     0.6  |       0.65 |      1335 |

With augmentation, Macro-F1 dropped from 0.52 to 0.43. Accuracy fell from 0.69 to 0.60, mostly because nv recall dropped from 0.74 to 0.63: the model labeled more nv images as rare classes, e.g. df was predicted about 120 times for 15 real df images (precision 0.10). Possible causes are that 15 epochs at a learning rate of 10^-3, with only the head trainable, were not enough for the model to adapt to augmented images, or that augmented images (e.g. mirrored corners from rotation) differ from real ones. 

Next, another round of finetuning was done on the existing baseline model. This time, instead of a learning rate of 10^-5 in the previously finetuned model, it was 10^-4 for more aggressive training. Below is the classification report for the second finetuned model, again evaluated on the validation data. 

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| akiec        |        0.46 |     0.43 |       0.45 |        44 |
| bcc          |        0.53 |     0.58 |       0.56 |        69 |
| bkl          |        0.47 |     0.74 |       0.57 |       146 |
| df           |        0.53 |     0.53 |       0.53 |        15 |
| mel          |        0.46 |     0.57 |       0.51 |       148 |
| nv           |        0.93 |     0.8  |       0.86 |       894 |
| vasc         |        0.67 |     0.74 |       0.7  |        19 |
| accuracy     |        0.74 |     0.74 |       0.74 |      1335 |
| macro avg    |        0.58 |     0.63 |       0.6  |      1335 |
| weighted avg |        0.78 |     0.74 |       0.76 |      1335 |

The second fine-tuned model performed noticeably better than both the baseline and the first fine-tuned model. Macro-F1 increased from 0.52 to 0.60, and every class’s F1 score improved compared to the baseline (e.g. df from 0.31 to 0.53, bcc from 0.47 to 0.56). Since the first and second fine-tunings were identical except for the learning rate, this suggests that a learning rate of 10^-5 was too small to meaningfully change the unfrozen layers within 15 epochs, while 10^-4 was large enough. This is a hypothesis, as the training history was not saved.

Most of the improvement came from fewer false alarms. Macro-precision rose from 0.47 to 0.58, while macro-recall dropped slightly from 0.66 to 0.63, so the model now predicts rare classes less often. For example, false df predictions dropped from 45 to about 7, and false mel predictions dropped from 138 to about 99. nv recall also rose from 0.74 to 0.80, meaning fewer nv images were mislabeled as other classes.

However, this came with a tradeoff. mel recall dropped from 0.60 to 0.57, meaning about 5 more melanomas were missed (89 to about 84 of 148). akiec recall dropped from 0.57 to 0.43 (25 to about 19 of 44), and vasc recall dropped from 0.89 to 0.74 (17 to about 14 of 19). For a medical setting, a missed melanoma is more costly than a false alarm, so the higher Macro-F1 does not mean the model is safer.


Finally, both finetuning and data augmentation were done on the baseline model. The learning rate was set to 10^-4, and the same data augmentation layers were applied to the start of the model. Below is the classification report for the data-augmented + finetuned model, again evaluated on the validation data. 

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| akiec        |        0.44 |     0.25 |       0.32 |        44 |
| bcc          |        0.62 |     0.26 |       0.37 |        69 |
| bkl          |        0.42 |     0.73 |       0.53 |       146 |
| df           |        0.27 |     0.67 |       0.38 |        15 |
| mel          |        0.29 |     0.75 |       0.42 |       148 |
| nv           |        0.98 |     0.64 |       0.77 |       894 |
| vasc         |        0.5  |     0.74 |       0.6  |        19 |
| accuracy     |        0.63 |     0.63 |       0.63 |      1335 |
| macro avg    |        0.5  |     0.58 |       0.48 |      1335 |
| weighted avg |        0.79 |     0.63 |       0.66 |      1335 |

Combining fine-tuning and augmentation did not help. Macro-F1 dropped from 0.60 (second fine-tuned model) to 0.48, which is below the baseline's 0.52. The pattern matches the augmented-only model. nv recall fell to 0.64, so many nv images were labeled as other classes, and recall for bcc (0.26) and akiec (0.25) dropped sharply. mel recall went the other way and rose to 0.75 (about 111 of 148), the highest of the 5 models, but mel precision fell to 0.29, so about 7 of every 10 mel predictions were wrong. Augmentation lowered Macro-F1 both times it was used, so it was dropped. The reason was not tested.


**Model selection**

All 5 models were compared on the validation data only. The test data was not used to choose a model.

| Model | File | Starting point | Learning rate | Trainable layers | Augmentation | Macro-precision | Macro-recall | Macro-F1 | Accuracy | mel recall |
|:--|:--|:--|--:|:--|:--|--:|--:|--:|--:|--:|
| Baseline | best.keras | ImageNet weights | 10^-3 | head only | no | 0.47 | 0.66 | 0.52 | 0.69 | 0.60 |
| Fine-tuned 1 | best_ft.keras | best.keras | 10^-5 | head + last 30 (BN frozen) | no | 0.47 | 0.64 | 0.52 | 0.70 | 0.58 |
| Augmented | best_aug.keras | ImageNet weights | 10^-3 | head only | yes | 0.43 | 0.58 | 0.43 | 0.60 | 0.59 |
| **Fine-tuned 2** | **best_ft2.keras** | best.keras | 10^-4 | head + last 30 (BN frozen) | no | **0.58** | 0.63 | **0.60** | **0.74** | 0.57 |
| Fine-tuned 2 + aug | best_ft_aug.keras | best.keras | 10^-4 | head + last 30 (BN frozen) | yes | 0.50 | 0.58 | 0.48 | 0.63 | **0.75** |

The second fine-tuned model (best_ft2.keras) was picked because it has the highest validation Macro-F1. Macro-F1 was used because it weighs all 7 classes equally. If the goal were to catch as many melanomas as possible, Fine-tuned 2 + aug (mel recall 0.75) would win instead, with many more false alarms.

The validation scores in this table are biased upward, because the validation data was used both for early stopping and for picking the winner. That is why the test results below are reported separately. The rare classes are also small (15 df and 19 vasc validation images), so a gap of a few points between two models may be noise. Confidence intervals were not computed for the validation scores.


**Test results**

best_ft2.keras was evaluated once on the test data (2004 images). No model saw these images during training or selection.

|              |   precision |   recall |   f1-score |   support |
|:-------------|------------:|---------:|-----------:|----------:|
| akiec        |        0.47 |     0.58 |       0.52 |        66 |
| bcc          |        0.56 |     0.68 |       0.61 |       103 |
| bkl          |        0.53 |     0.73 |       0.61 |       220 |
| df           |        0.33 |     0.22 |       0.26 |        23 |
| mel          |        0.42 |     0.49 |       0.45 |       222 |
| nv           |        0.94 |     0.83 |       0.88 |      1341 |
| vasc         |        0.59 |     0.55 |       0.57 |        29 |
| accuracy     |        0.76 |     0.76 |       0.76 |      2004 |
| macro avg    |        0.55 |     0.58 |       0.56 |      2004 |
| weighted avg |        0.79 |     0.76 |       0.77 |      2004 |

<img src="results/test_confusion_matrix.png" width="400"> <img src="results/test_confusion_matrix_normalized.png" width="400">

Test Macro-F1 is 0.56, lower than the 0.60 on validation. Some drop is expected, since the model was chosen for scoring highest on validation and part of that score is luck. 0.56 is the number to trust. It is above the baseline's validation Macro-F1 of 0.52, but those two numbers come from different data, so the comparison is rough.

Accuracy is 0.76. Always guessing nv would give 0.67 (1341/2004). nv is still the most reliable class, with an F1 of 0.88.

The melanoma results are the weakest part. The model catches 109 of 222 melanomas (recall 0.49), so it misses about half, compared with about 4 in 10 on validation (recall 0.57). Of the 113 missed melanomas, 49 (43%) were labeled nv and 39 (35%) bkl. Precision is also low: of 260 mel predictions, 151 were wrong (precision 0.42), and 113 of those (75%) were nv and 23 (15%) bkl. So the mel/nv confusion seen on validation shows up on test too, in both directions.

df recall fell to 0.22 (5 of 23) from 0.53 on validation. With 23 test images, 1 image moves df recall by about 4 points, so this number is noisy, but a drop this large is unlikely to be noise alone. akiec and bcc did better on test than on validation, with F1 scores of 0.52 and 0.61 compared to 0.45 and 0.56.

**Confidence intervals.** A single test split gives a single number, and a different set of test images would give a slightly different one. To estimate how much, the test predictions were bootstrapped: 2004 (true label, prediction) pairs were drawn from the test results with replacement, the metric was computed, this was repeated $B = 10000$ times, and the 2.5th and 97.5th percentiles were taken as a 95% interval. The pairs come from the test confusion matrix above (random seed 0).

| Metric | Test value | 95% CI |
|:--|--:|:--|
| Macro-F1 | 0.56 | 0.51 to 0.60 |
| mel recall | 0.49 | 0.43 to 0.56 |

The Macro-F1 interval is wide, about 0.51 to 0.60. Even at the top of the mel recall interval, the model misses more than 4 in 10 melanomas.

The normal approximation to a binomial proportion gives the same mel recall interval:

$$\hat p \pm 1.96\sqrt{\frac{\hat p(1-\hat p)}{n}} = 0.491 \pm 1.96\sqrt{\frac{0.491 \times 0.509}{222}} = 0.49 \pm 0.07$$

The bootstrap resamples images, not lesions. Some lesions have several photos in the test data, so these intervals are slightly too narrow. Resampling whole lesions would fix that.


**Grad-CAM: where the model looks**

Grad-CAM [3][4] shows which parts of an image most increased the score of the predicted class. It was run with gradcam.py on best_ft2.keras for 12 hand-picked images: 3 correctly identified mel, 3 false mel (predicted mel, actually another class), 3 missed mel (actually mel, predicted nv), and 3 random nv. The heatmap comes from the last convolutional layer, which is only 8 by 8, so it is coarse.

| Correct mel | False mel |
|:--:|:--:|
| <img src="gradcam_images/correct_mel_ISIC_0033023.jpg.png" width="400"> | <img src="gradcam_images/false_mel_ISIC_0033132.jpg.png" width="400"> |
| Missed mel | Random nv |
| <img src="gradcam_images/missed_mel_ISIC_0034087.jpg.png" width="400"> | <img src="gradcam_images/random_nv_ISIC_0032296.jpg.png" width="400"> |

All 12 images are in the gradcam_images folder.

For the correct mel images, the heat sits on the darkest and most irregular parts of the lesion. For the false mel images, the heat is also on the lesion. These lesions are large, unevenly pigmented, and have fuzzy borders, so they look like melanoma, which fits the nv/mel confusion in the confusion matrices.

All 3 missed melanomas are small lesions surrounded by hair. In one, the heat is on the lesion. In another, it is on a small spot at the lesion's edge, and in the third it is mostly on hair and background. Small lesions and hair may be part of why melanomas are missed.

For the random nv images, the heat is often on the corners and edges of the image instead of the lesion. One possibility is that the model predicts nv when it finds nothing that looks like mel. Another is that it uses background cues, which would not carry over to images from other clinics.

With only 12 images, these are hypotheses. Testing them would take many more images.


**Limitations**

- This is not a diagnostic tool. On the test data, the selected model misses about half of all melanomas (mel recall 0.49).
- All results come from HAM10000 with one train/validation/test split (random_state 42). How the model does on images from other clinics, cameras, or skin tones is unknown. HAM10000 is mostly lighter skin.
- df and vasc have only 15 and 19 validation images, so their scores are noisy.
- Only a few learning rates and one augmentation setting were tried. Training histories were not saved, so the explanations of why some runs did better are hypotheses.
- Class weights only affect the training loss. Early stopping and checkpoints use the unweighted validation loss, which nv dominates.
- The model uses images only. HAM10000 also includes age, sex, and body location, which were not used.


**Reproducing the results**

1. Create a virtual environment and run `pip install -r requirements.txt`. These are the exact versions used, on Windows with CPU-only TensorFlow. They include a TensorFlow release candidate (2.22.0rc0) and a keras nightly build, which may be hard to install later.
2. Run `python download_files.py`, then move the downloaded folder so the images are at `skin-cancer-mnist-ham10000/versions/2/` inside the project folder, which is where data.py looks.
3. data.py builds the splits. The other scripts import it, so it is not run on its own. The split is deterministic (random_state 42).
4. Train with train.py, then fine-tune with finetune.py. Both scripts hold the settings from the last run, so each model needs a small edit:
   - Baseline (best.keras): train.py without the augmentation layer.
   - Augmented (best_aug.keras): train.py as committed.
   - Fine-tuned 1 (best_ft.keras): finetune.py without the augmentation layer, learning rate 10^-5.
   - Fine-tuned 2 (best_ft2.keras): finetune.py without the augmentation layer, learning rate 10^-4.
   - Fine-tuned 2 + aug (best_ft_aug.keras): finetune.py as committed.
5. Evaluate with evaluate.py after changing the model file name at the top. gradcam.py makes the Grad-CAM images.

The model weights (.keras files) are not in the repository. TensorFlow's random seed was not set, so retraining will give slightly different numbers.


**Files**

- download_files.py: downloads HAM10000 from Kaggle
- data.py: lesion-grouped train/validation/test split, class weights, tf.data pipelines
- train.py: builds EfficientNetV2B1 + head, trains the head
- finetune.py: unfreezes the last 30 layers and fine-tunes
- evaluate.py: classification report and confusion matrices
- results/: test confusion matrices
- requirements.txt: exact package versions
- gradcam.py: Grad-CAM heatmaps
- gradcam_images/: Grad-CAM outputs
