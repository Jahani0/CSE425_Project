# CSE425 Project

## Supervised Neural Network Project:
## GNN-Based BERT for Understanding Context from Music

This repository contains the implementation and experimental results
for three connected tasks:

1. **Task 1 — BERT-based semantic music-context understanding**
2. **Task 2 — Graph-based structural music understanding**
3. **Task 3 — GNN–BERT multimodal fusion**

The overall project progressively combines text semantics and
audio-graph structure for music-context prediction.

---

# Task 1 — BERT-Based Semantic Context Understanding

## Overview

Task 1 studies semantic music-context understanding using textual
information from the **MusicCaps** dataset.

The main objective is multi-label prediction from music captions and
semantic descriptors using DistilBERT.

## Dataset

**Dataset:** MusicCaps

Total samples used:

**5,521**

The final Task 1 setup uses the **30 most frequent context tags** as
multi-label targets.

The dataset is divided into training, validation, and test subsets
before model training.

## Text Representation

The semantic input is tokenized using the
`distilbert-base-uncased` tokenizer.

The pretrained DistilBERT architecture contains:

- 6 transformer layers
- hidden dimension: 768
- 12 attention heads
- feed-forward dimension: 3072

The sequence-level representation is obtained from the first token
representation of the final transformer layer.

## Task 1 Models

Two principal Task 1 experiments were evaluated.

### Frozen DistilBERT Baseline

DistilBERT is used as a frozen feature extractor.

A trainable classification head predicts the 30 context tags.

Final test performance:

| Metric | Score |
|---|---:|
| Macro-F1 | 0.579303 |
| Micro-F1 | 0.612881 |

### Fine-Tuned DistilBERT

The final DistilBERT transformer layer and the linear classification head are fine-tuned for 3 epochs.

The final validation-selected probability threshold is:

**0.84**

Final test performance:

| Metric | Score |
|---|---:|
| Macro-F1 | 0.649340 |
| Micro-F1 | 0.685588 |

The fine-tuned model therefore improves substantially over the frozen
BERT baseline.

## Task 1 Best Checkpoint

Best model:

`task1_finetuned_3ep_best_model.pt`

Because this checkpoint is larger than GitHub's normal single-file
limit, it is stored separately and is excluded from the repository.

The checkpoint is reused as the pretrained semantic encoder for
Task 3.

## Main Task 1 Source Files

`src/task1/`

- `01_load_musiccaps.py`
- `02_analyze_tags.py`
- `03_prepare_dataset.py`
- `04_cache_bert_embeddings.py`
- `05_train_classifier.py`
- `06_tune_threshold.py`
- `07_example_predictions.py`
- `09_finetune_distilbert_3epochs.py`

---

# Task 2 — Graph-Based Structural Music Understanding

## Overview

Task 2 represents each audio track as a graph and applies GraphSAGE
for genre classification.

A CNN on mel-spectrograms is also implemented as a non-graph audio
baseline.

## Dataset

**Dataset:** GTZAN Genre Collection

The dataset contains 10 music genres.

One corrupted audio file is excluded, leaving:

**999 usable tracks**

Final split:

| Split | Tracks |
|---|---:|
| Train | 699 |
| Validation | 150 |
| Test | 150 |
| Total | 999 |

The split uses a fixed random seed and genre stratification.

## Audio Graph Construction

Each track is processed using:

- sample rate: 22,050 Hz
- approximate duration: 30 seconds
- segment duration: 5 seconds
- graph nodes per track: 6

Each graph node contains:

- 20 MFCC features
- 12 chroma features

Therefore:

**Node feature dimension = 32**

Two edge types are used:

1. bidirectional temporal edges between adjacent audio segments;
2. bidirectional non-adjacent similarity edges based on chroma cosine
   similarity.

The similarity threshold is calculated using the training split only.

Final Task 2 training-only similarity threshold:

**tau = 0.9942**

Feature normalization statistics are also calculated from training
data only.

## GraphSAGE Model

The Task 2 GNN architecture is:

- `SAGEConv(32, 64)`
- ReLU
- Dropout(0.30)
- `SAGEConv(64, 64)`
- ReLU
- Global Mean Pooling
- `Linear(64, 10)`

Training uses:

- CrossEntropyLoss
- Adam optimizer
- learning rate: 0.001
- weight decay: 0.0001
- batch size: 32
- early stopping based on validation Macro-F1

### GraphSAGE Test Result

| Metric | Score |
|---|---:|
| Accuracy | 0.580000 |
| Macro-F1 | 0.571291 |
| Micro-F1 | 0.580000 |

Best checkpoint:

`results/task2/graphsage/models/graphsage_best.pt`

The two GraphSAGE convolutional layers are reused as the pretrained GNN
encoder in Task 3.

## CNN Baseline

A CNN baseline is trained on log-mel spectrograms.

Main preprocessing:

- 128 mel bands
- FFT size: 2048
- hop length: 512
- approximate input size: 128 × 256

CNN architecture:

- Conv2D 1 → 16
- BatchNorm + ReLU + MaxPool
- Conv2D 16 → 32
- BatchNorm + ReLU + MaxPool
- Conv2D 32 → 64
- Adaptive Average Pooling
- Dropout(0.40)
- Linear 64 → 10

### CNN Test Result

| Metric | Score |
|---|---:|
| Accuracy | 0.633333 |
| Macro-F1 | 0.620386 |
| Micro-F1 | 0.633333 |

The CNN baseline outperforms GraphSAGE on GTZAN classification, while
GraphSAGE remains important because its structural encoder is reused
for Task 3 multimodal fusion.

## Main Task 2 Source Files

`src/task2/`

- `audio_features.py`
- `graph_builder.py`
- `gnn_model.py`
- `train_graphsage.py`
- `cnn_baseline.py`
- `train_cnn.py`
- `evaluate.py`
- `convert_splits_to_json.py`

## Task 2 Notebooks

`notebooks/`

- `Task2_GTZAN_GNN_V3_GraphSAGE.ipynb`
- `Task2_GTZAN_GNN_V4_CNN.ipynb`

---

<!-- TASK3_START -->

# Task 3 — GNN–BERT Fusion for Multi-Context Understanding

## Overview

Task 3 performs multimodal music-context classification using:

- a pretrained DistilBERT semantic encoder from Task 1,
- a pretrained GraphSAGE structural encoder from Task 2,
- and a cross-attention GNN–BERT fusion network.

The model predicts multiple genre and mood/context labels from paired
audio-graph and semantic-text representations.

## Dataset

Dataset: MagnaTagATune (MTAT)

Official source:
https://mirg.city.ac.uk/codeapps/the-magnatagatune-dataset

Final paired dataset:

| Split | Clips |
|---|---:|
| Train | 14,137 |
| Validation | 1,383 |
| Test | 3,956 |
| Total | 19,476 |

### Target labels

17 multi-label targets are used.

Genre labels:

- classical
- techno
- electronic
- rock
- ambient
- opera
- pop
- new age
- dance
- country
- metal

Mood/context labels:

- slow
- fast
- quiet
- loud
- soft
- weird

Target labels are excluded from the BERT semantic-text input vocabulary
to reduce direct target leakage.

## Audio Graph Construction

Each clip is processed using:

- sample rate: 22,050 Hz
- fixed duration: 30 seconds
- segment duration: 5 seconds
- nodes per graph: 6

Each node contains:

- 20 MFCC features
- 12 chroma features

Node feature dimension: 32

Graph edges contain:

1. bidirectional temporal edges between adjacent segments;
2. bidirectional non-adjacent similarity edges based on chroma cosine similarity.

The similarity threshold is estimated using training data only:

tau = 0.991489

Feature mean and standard deviation are also calculated from the training
split only.

## Pretrained BERT Encoder

Task 1 checkpoint:

task1_finetuned_3ep_best_model.pt

Architecture:

- DistilBERT
- 6 transformer layers
- hidden dimension: 768
- original Task 1 30-label classifier removed

Outputs:

- token representation H_text
- sequence representation t with dimension 768

## Pretrained GNN Encoder

Task 2 checkpoint:

results/task2/graphsage/models/graphsage_best.pt

Architecture:

- GraphSAGE 32 -> 64
- ReLU
- Dropout
- GraphSAGE 64 -> 64
- ReLU
- global mean pooling

The original Task 2 10-class GTZAN classifier is removed.

Graph embedding:

g has dimension 64.

## Final Cross-Attention Architecture

The final fusion follows:

Q = g W_Q

K = H_text W_K

A = softmax(Q K^T / sqrt(d))

attended_text = A H_text

z = CONCAT(g, attended_text)

The final representation has dimension:

64 + 768 = 832

Final classification head:

LayerNorm
-> Linear(832, 256)
-> GELU
-> Dropout(0.20)
-> Linear(256, 17)

Cross-attention dimension: 256

## Training Strategy

Training uses two stages.

### Stage 1

The pretrained encoders are frozen:

- DistilBERT frozen
- GraphSAGE frozen
- fusion network trained

### Stage 2

Partial end-to-end fine-tuning:

- full GraphSAGE unfrozen
- final DistilBERT transformer layer unfrozen
- fusion network unfrozen

Thus the final training stage backpropagates through the fusion module,
GNN, and partial BERT encoder.

## Final Results

Per-label classification thresholds are selected using the validation
split only and then frozen before test evaluation.

| Model | Macro-F1 | Micro-F1 | Mean AUC-PR |
|---|---:|---:|---:|
| BERT-only | 0.416348 | 0.466356 | 0.393726 |
| GNN-only | 0.339421 | 0.373280 | 0.306284 |
| Early Concatenation | 0.489706 | 0.537674 | 0.478937 |
| Cross-Attention GNN-BERT | 0.509900 | 0.553150 | 0.504304 |

The cross-attention model produces the strongest overall Task 3 result.

## Visualizations

Final model comparison:

results/task3/final_model_comparison.png

Genre t-SNE:

results/task3/cross_attention/tsne_genre.png

Mood t-SNE:

results/task3/cross_attention/tsne_mood.png

t-SNE coordinates:

results/task3/cross_attention/tsne_coordinates.csv

## Qualitative Case Studies

Location:

results/task3/cross_attention/case_studies/

Files:

- case_1_strong.png
- case_2_partial.png
- case_3_error.png
- case_studies_summary.csv

The three examples illustrate:

- a fully correct prediction,
- a partially correct prediction,
- and a difficult/error case.

Each figure includes:

- the six-node audio graph,
- temporal and similarity edges,
- semantic-text tokens,
- graph-to-text attention,
- true labels,
- predicted labels,
- prediction probabilities,
- validation-derived thresholds.

## Main Task 3 Source Files

src/task3/

- audio_features.py
- bert_encoder.py
- build_task3_dataset.py
- cache_encoder_embeddings.py
- create_case_studies.py
- download_mtat.py
- extract_task3_audio.py
- fusion_model.py
- gnn_encoder.py
- graph_builder.py
- prepare_mtat.py
- preprocess_graph_features.py
- train_cached_ablations.py
- train_cross_attention.py
- tune_per_label_thresholds.py
- visualize_task3.py

## Reproduction Order

1. python src/task3/download_mtat.py
2. python src/task3/prepare_mtat.py
3. python src/task3/build_task3_dataset.py
4. python src/task3/extract_task3_audio.py
5. python src/task3/preprocess_graph_features.py
6. python src/task3/cache_encoder_embeddings.py
7. python src/task3/train_cached_ablations.py
8. python src/task3/train_cross_attention.py
9. python src/task3/tune_per_label_thresholds.py
10. python src/task3/visualize_task3.py
11. python src/task3/create_case_studies.py

Large raw audio data and regeneratable intermediate files are excluded
from GitHub where appropriate.

<!-- TASK3_END -->


---

# Repository Structure

The main project structure is:

    CSE425_Project/
    |
    |-- README.md
    |
    |-- data/
    |   |-- task1/
    |   |-- task2/
    |   `-- task3/
    |
    |-- notebooks/
    |
    |-- results/
    |   |-- task1/
    |   |-- task2/
    |   `-- task3/
    |
    `-- src/
        |-- task1/
        |-- task2/
        `-- task3/

Large downloaded datasets, regeneratable intermediate caches, virtual
environments, and oversized checkpoints are excluded through
`.gitignore` where appropriate.

# Main Experimental Progression

The three tasks form one progressive multimodal pipeline:

    Task 1
    Text / semantic context
          |
          v
    pretrained DistilBERT
          |
          |
          +----------------------+
                                 |
                                 v
    Task 2                    Task 3
    Audio graph         GNN-BERT multimodal fusion
          |                      ^
          v                      |
    pretrained GraphSAGE --------+

Task 3 therefore transfers knowledge learned independently from
semantic text and structural audio representations.

# Final Headline Results

## Task 1

Fine-tuned DistilBERT:

- Macro-F1: **0.649340**
- Micro-F1: **0.685588**

## Task 2

GraphSAGE:

- Macro-F1: **0.571291**

CNN baseline:

- Macro-F1: **0.620386**

## Task 3

Final Cross-Attention GNN-BERT:

- Macro-F1: **0.509900**
- Micro-F1: **0.553150**
- Mean AUC-PR: **0.504304**

# Notes

Task 1 and Task 2 pretrained encoders are reused in Task 3.

The Task 3 final evaluation uses per-label probability thresholds
selected using validation data only. The test set is not used for
threshold selection or model selection.

## Metric Reporting Convention

All reported experiment results are taken directly from the saved
result artifacts in the `results/` directory.

For readability, README tables display metrics to six decimal places.
The underlying JSON/CSV files retain the full numerical precision.

Final Task 1 results are taken from:

`results/task1/task1_finetuned_3ep_metrics.json`

Frozen Task 1 baseline results are taken from:

`results/task1/task1_tuned_metrics.json`

Task 2 GraphSAGE results are taken from:

`results/task2/graphsage/graphsage_metrics.json`

Task 2 CNN results are taken from:

`results/task2/cnn/cnn_metrics.json`

## Consolidated Results

For convenient submission review, the repository contains a consolidated
results layer in addition to the original task-specific experiment folders.

### Metrics

The file `results/metrics.json` summarizes the baseline and final metrics
for Tasks 1, 2, and 3.

The original experiment-specific metric files remain under:

- `results/task1/`
- `results/task2/`
- `results/task3/`

### Final plots

Presentation-ready copies of the main plots are organized under:

- `results/plots/task1/`
- `results/plots/task2/`
- `results/plots/task3/`

Task 1 contains four selected plots:

- `task1_f1_curve.png`
- `task1_finetuned_3ep_f1_curve.png`
- `task1_loss_curve.png`
- `task1_threshold_curve.png`

Task 2 contains:

- `task2_model_comparison.png`
- `graphsage_confusion_matrix.png`
- `cnn_confusion_matrix.png`

Task 3 contains:

- `final_model_comparison.png`
- `tsne_genre.png`
- `tsne_mood.png`

These files are convenient copies for report writing, demonstration,
and grading. The original plots remain in their task-specific folders.

Task 3 qualitative classification and attention case studies remain under
`results/task3/cross_attention/case_studies/`.

The optional contrastive retrieval task was not implemented, so no
`retrieval_examples/` folder is presented as a completed result.
