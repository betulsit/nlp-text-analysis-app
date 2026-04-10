# Transformer-Based Text Analysis and Personality Interpretation

## Overview

This project presents an intelligent Natural Language Processing (NLP) application that analyzes user-written text and produces sentiment predictions, personality-style trait interpretations, and generated feedback.

The system integrates transformer-based machine learning models with a lightweight response generation layer to create an interactive and user-friendly application.

---

## Features

- Sentiment analysis using a pretrained transformer model
- Zero-shot classification for personality-style trait detection
- Natural language interpretation of results
- Generated humorous and supportive feedback
- Interactive web interface built with Gradio

---

## Technologies Used

- Python
- Hugging Face Transformers
- PyTorch
- Gradio

---

## Model Architecture

The application uses two pretrained transformer models:

1. Sentiment Analysis Model  
   - distilbert-base-uncased-finetuned-sst-2-english  
   - Classifies text as positive or negative  

2. Zero-Shot Classification Model  
   - facebook/bart-large-mnli  
   - Predicts relevant personality-style traits from predefined labels  

The outputs of these models are combined to generate structured interpretations and responses.

---

## How It Works

1. The user enters a short paragraph.
2. The text is preprocessed (cleaned and normalized).
3. Sentiment is predicted using a transformer model.
4. Personality-style traits are inferred using zero-shot classification.
5. The system generates:
   - sentiment result
   - predicted traits
   - interpretation
   - roast
   - compliment

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running the Application

```bash
python app.py
```

The application will launch locally in a web browser.

---

## Limitations

- The application does not perform scientific personality analysis.
- Trait predictions are based on textual patterns rather than validated psychological frameworks.
- Generated responses are template-based rather than fully generative.

---

## Conclusion

This project demonstrates how transformer-based NLP models can be used to build an interactive intelligent application. By combining sentiment analysis and zero-shot classification, the system produces meaningful interpretations of user-generated text.
