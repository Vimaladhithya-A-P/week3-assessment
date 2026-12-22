# Week 3 Assessment – Deep Learning & NLP

## Project Overview

This project covers the practical implementation of Deep Learning and Natural Language Processing (NLP) concepts. The objective is to understand neural network fundamentals, build and train models using PyTorch, implement classical NLP techniques, fine-tune Transformer models, and deploy a text classification model using FastAPI.

The assessment focuses on classifying customer feedback based on sentiment or category using different machine learning and deep learning approaches.

## Tasks & Implementation

### Task 1 – Neural Network Fundamentals
- Implemented a 2-4-1 neural network using NumPy for XOR classification.
- Developed activation functions: ReLU, Sigmoid, and Softmax.
- Implemented MSE and Binary Cross-Entropy loss functions.
- Performed forward propagation and backpropagation.
- Calculated gradients manually and verified them using PyTorch Autograd.
- Compared different learning rates and visualized training loss.
- Explored Dropout, Batch Normalization, and Early Stopping.

### Task 2 – PyTorch Training Pipeline
- Used the Breast Cancer dataset for binary classification.
- Performed feature scaling and dataset preparation.
- Created a custom Dataset class and DataLoaders.
- Built a Multi-Layer Perceptron (MLP) using `nn.Module`.
- Implemented training and validation loops using the Adam optimizer.
- Applied Dropout, Batch Normalization, and Early Stopping.
- Saved and reloaded model weights using `state_dict`.
- Compared the PyTorch model with Scikit-learn Logistic Regression.

### Task 3 – Classical NLP Baseline and Embeddings
- Created and preprocessed a labelled text classification dataset.
- Performed text cleaning, lowercasing, punctuation removal, and tokenization.
- Implemented TF-IDF feature extraction with Logistic Regression.
- Evaluated model performance using Accuracy, Macro F1-score, and Confusion Matrix.
- Identified the most important words for each class.
- Explored GloVe and Word2Vec word embeddings.
- Performed word similarity and vector arithmetic operations.
- Generated sentence embeddings by averaging word vectors.
- Compared TF-IDF and embedding-based classification performance.

### Task 4 – Transformers: Fine-tuning and Serving
- Explored DistilBERT tokenization, input IDs, and attention masks.
- Implemented Hugging Face sentiment analysis and Named Entity Recognition (NER) pipelines.
- Fine-tuned `distilbert-base-uncased` using the Hugging Face Trainer API.
- Evaluated the Transformer model using Accuracy and Macro F1-score.
- Compared TF-IDF and Transformer models based on performance, training time, and inference time.
- Built a FastAPI application with a `POST /predict` endpoint.
- Implemented prediction responses with class labels and confidence scores.

## Technologies & Libraries

| Category | Technologies |
|---|---|
| Programming | Python |
| Numerical Computing | NumPy, Pandas |
| Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| NLP | NLTK, Gensim |
| Word Embeddings | GloVe, Word2Vec |
| Transformers | Hugging Face, DistilBERT |
| API Development | FastAPI |

## Key Learning Outcomes

- Understanding neural networks, activation functions, loss functions, and backpropagation.
- Implementing gradient descent and understanding optimization techniques.
- Building and training deep learning models using PyTorch.
- Working with custom datasets, DataLoaders, and model persistence.
- Understanding text preprocessing, TF-IDF, and word embeddings.
- Exploring Transformer architectures, tokenization, and fine-tuning.
- Comparing classical NLP models with Transformer-based models.
- Deploying trained machine learning and deep learning models using FastAPI.

## Conclusion

This assessment provided hands-on experience in Deep Learning and NLP, covering the complete workflow from mathematical fundamentals and model development to evaluation, Transformer fine-tuning, and API deployment. It helped build an understanding of how different approaches can be applied to real-world customer feedback classification problems.