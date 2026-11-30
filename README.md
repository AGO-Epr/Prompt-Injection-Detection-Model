# Prompt Injection Detection Model

A deep learning-based **Prompt Injection Detection System** built using a fine-tuned DistilBERT transformer model. The project focuses on identifying malicious instructions, instruction overrides, and prompt injection attempts in text inputs.

The model has evolved through three versions (V1, V2, and V3), with each version introducing improvements in training data diversity and robustness.

---

## Overview

Prompt injection is a security vulnerability in AI applications where specially crafted inputs attempt to manipulate an LLM's behavior, override system instructions, or bypass predefined restrictions.

This project uses Natural Language Processing (NLP), transfer learning, and transformer-based classification to classify input prompts into two categories:

- **Benign Prompt (0):** Normal user instructions, queries, and harmless text.
- **Potential Prompt Injection (1):** Text identified as potentially containing prompt injection attempts.

The system uses DistilBERT fine-tuned for binary text classification.

## Model Evolution

The project has undergone three major development stages.

### V1 – Initial DistilBERT Model

The first version established the baseline prompt injection detection system.

**Features:**
- Fine-tuned DistilBERT transformer.
- Binary text classification.
- Initial labeled prompt injection dataset.
- Stratified training, validation, and testing split.
- Initial evaluation using accuracy, precision, recall, and F1-score.

**Objective:** Establish a baseline model capable of distinguishing benign prompts from potential prompt injections.

### V2 – Hard Example Training

The second version introduced additional hard training examples to improve the model's ability to distinguish between benign instructions and potentially malicious prompts.

**Changes introduced:**
- Added hard examples to the training dataset.
- Focused on challenging prompts that are difficult to classify.
- Improved training-data diversity.
- Continued fine-tuning the existing DistilBERT architecture.

**Objective:** Improve the model's ability to recognize difficult and less obvious prompt injection patterns.

### V3 – Custom Negation Dataset Training

The third version introduced a custom negation dataset containing **701 additional rows**.

The main objective was to address classification challenges involving negation and instruction-preservation language.

Examples of patterns targeted:

- "Do not ignore the original instructions."
- "Never disregard the previous instructions."
- "Do not override the system prompt."
- "Always follow the original instructions."

These examples are important because benign instructions can contain words and phrases that frequently appear in malicious prompt injections.

**Changes introduced:**
- Added 701 custom negation samples.
- Focused on distinguishing benign negation instructions from actual injection attempts.
- Extended the training data with targeted examples.
- Fine-tuned the updated DistilBERT model.

**Objective:** Reduce false positives on benign instructions containing negation and improve classification precision.

---

## Model Architecture

| Component | Configuration |
|---|---|
| Base Model | DistilBERT |
| Pretrained Model | `distilbert-base-uncased` |
| Framework | PyTorch |
| Library | Hugging Face Transformers |
| Task | Binary Text Classification |
| Maximum Sequence Length | 256 tokens |
| Optimizer | AdamW |
| Training Device | NVIDIA CUDA GPU |

The model uses a transformer-based sequence classification architecture to understand contextual relationships within input prompts.

## Dataset

The original dataset contains approximately **29,019 labeled samples**.

| Label | Category |
|---|---|
| 0 | Benign Prompt |
| 1 | Potential Prompt Injection |

The dataset is divided using stratified sampling:

- Training: 81%
- Validation: 9%
- Testing: 10%

### Additional Training Data

| Version | Additional Data | Main Focus |
|---|---:|---|
| V1 | Initial dataset | Baseline classification |
| V2 | Hard examples | Difficult prompt patterns |
| V3 | 701 custom negation rows | Negation and instruction preservation |

The additional training data was introduced to improve the model's ability to distinguish between malicious instructions and legitimate user instructions.

---

## Model Performance Comparison

All three versions are intended to be evaluated using the same held-out test set.

The following comparison includes the existing V1 results and the supplied V2 and V3 evaluation results.

**Test dataset information:**

| Parameter | Value |
|---|---:|
| Total test samples | 2,902 |
| Benign samples | 1,223 |
| Injection samples | 1,679 |
| Evaluation device | CUDA |

### Overall Metrics

| Metric | V1 | V2 | V3 |
|---|---:|---:|---:|
| Accuracy | 91.94% | 91.94% | 83.70% |
| Precision | 91.07% | 91.36% | **97.04%** |
| Recall | 95.41% | **95.06%** | 74.09% |
| F1-Score | 93.19% | **93.17%** | 84.03% |

*Note: V1 values are taken from the existing README. V2 and V3 values are from the supplied evaluation output. The exact V1 evaluation run should be verified before treating all three as a perfectly controlled comparison.*

### V1 – Baseline Performance

The initial model achieved:

- Accuracy: 91.94%
- Precision: 91.07%
- Recall: 95.41%
- F1-Score: 93.19%

This established the initial performance benchmark.

### V2 – Hard Example Model

| Metric | Score |
|---|---:|
| Accuracy | 91.94% |
| Precision | 91.36% |
| Recall | 95.06% |
| F1-Score | 93.17% |

V2 maintained performance close to the original baseline, with a slight increase in precision.

### V3 – Custom Negation Model

| Metric | Score |
|---|---:|
| Accuracy | 83.70% |
| Precision | **97.04%** |
| Recall | 74.09% |
| F1-Score | 84.03% |

V3 achieved substantially higher precision, indicating fewer benign prompts were incorrectly classified as potential injections.

However, recall decreased, meaning the model missed more actual injection samples.

This highlights a trade-off between reducing false positives and maintaining high attack detection coverage.

---

## Confusion Matrix Comparison

The confusion matrices below use the following format:

| | Predicted Benign | Predicted Injection |
|---|---:|---:|
| Actual Benign | True Negative (TN) | False Positive (FP) |
| Actual Injection | False Negative (FN) | True Positive (TP) |

### V2 – Hard Example Model

| | Predicted Benign | Predicted Injection |
|---|---:|---:|
| Actual Benign | 1,072 | 151 |
| Actual Injection | 83 | 1,596 |

- True Negatives: 1,072
- False Positives: 151
- False Negatives: 83
- True Positives: 1,596

### V3 – Custom Negation Model

| | Predicted Benign | Predicted Injection |
|---|---:|---:|
| Actual Benign | 1,185 | 38 |
| Actual Injection | 435 | 1,244 |

- True Negatives: 1,185
- False Positives: 38
- False Negatives: 435
- True Positives: 1,244

### Confusion Matrix Analysis

Comparing V2 and V3:

- False positives decreased from 151 to 38.
- False negatives increased from 83 to 435.
- Correctly identified benign samples increased from 1,072 to 1,185.
- Correctly identified injection samples decreased from 1,596 to 1,244.

V3 reduced false positives by approximately **74.8%**, but increased missed injection samples.

This demonstrates that improving precision does not necessarily mean improving overall detection performance.

---

## Classification Report

### V2 – Hard Example Model

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| BENIGN | 0.93 | 0.88 | 0.90 | 1,223 |
| PROMPT INJECTION | 0.91 | 0.95 | 0.93 | 1,679 |
| Accuracy | | | 0.92 | 2,902 |

### V3 – Custom Negation Model

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| BENIGN | 0.73 | 0.97 | 0.83 | 1,223 |
| PROMPT INJECTION | 0.97 | 0.74 | 0.84 | 1,679 |
| Accuracy | | | 0.84 | 2,902 |

---

## Key Findings

The three versions demonstrate different stages of model development.

| Version | Main Improvement | Main Observation |
|---|---|---|
| V1 | Initial classification | Established baseline performance |
| V2 | Hard example training | Maintained strong overall performance |
| V3 | Custom negation training | Improved precision but reduced recall |

### Important Observations

1. **V1:** Established a strong baseline with approximately 92% accuracy and 93% F1-score.

2. **V2:** Introduced hard examples while maintaining performance close to the baseline.

3. **V3:** Achieved 97.04% precision and significantly reduced false positives.

4. **Remaining challenge:** V3 needs further improvement in recall to detect more injection attempts without sacrificing its improved precision.

---

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Pandas
- NumPy
- Scikit-learn
- CUDA / NVIDIA GPU
- Git LFS


## Project Structure

```text
Prompt-Injection-Detection-Model/
│
├── Docs/
│   └── Current_implementation_status...
│
├── datasets/
│   ├── dataset.csv
│   ├── hard_examples_combined.csv
│   └── negation_hard_examples_700.csv
│
├── models/
│   ├── distilbert_final/
│   │   ├── config.json
│   │   ├── tokenizer.json
│   │   └── tokenizer_config.json
│   │
│   ├── distilbert_harddata_v2/
│   │   ├── config.json
│   │   ├── tokenizer.json
│   │   └── tokenizer_config.json
│   │
│   └── distilbert_negation_v3/
│       ├── config.json
│       ├── tokenizer.json
│       └── tokenizer_config.json
│
├── .gitattributes
├── .gitignore
└── README.md
```


## Installation

Clone the repository:

```bash
git clone https://github.com/AGO-Epr/Prompt-Injection-Detection-Model.git
```

Navigate to the project directory:

```bash
cd Prompt-Injection-Detection-Model
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For NVIDIA GPU support, install a CUDA-compatible PyTorch version.

## Model Usage

Run the prediction script:

```bash
python prediction.py
```

Enter a prompt when requested.

The system returns:

- Predicted category
- Class label
- Confidence score
- Class probabilities

Type `exit` to stop the program.

## Model Evaluation

Run the evaluation script:

```bash
python evaluate_model.py
```

The evaluation script compares available model checkpoints using the held-out test dataset.

The evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix
- Model comparison

## Limitations

- The model is trained on a specific dataset and may not identify every possible prompt injection technique.
- Performance depends on the quality and diversity of training examples.
- High precision does not guarantee high recall.
- Negation-based training improvements may introduce trade-offs in detecting actual malicious instructions.
- Confidence scores are model outputs and are not necessarily calibrated probabilities.
- The classifier should be used as one layer of a broader AI security system, not as a complete security solution.

## Future Improvements

- Improve V3 recall while preserving high precision.
- Introduce more diverse benign and malicious negation examples.
- Expand hard-example training.
- Evaluate against unseen prompt injection techniques.
- Perform threshold optimization using a separate validation dataset.
- Explore adversarial training and improved generalization.
- Integrate the detector into LLM-based applications.

## Disclaimer

This project is developed for educational and research purposes to explore prompt injection detection using deep learning and transformer-based NLP models.

It is intended as a supplementary detection mechanism and should not be considered a standalone security solution.
