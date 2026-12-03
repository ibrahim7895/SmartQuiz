# SmartQuiz 🎓
### AI-Powered Educational Assessment Platform

## 📌 About the Project

SmartQuiz is an AI-powered educational platform designed to help students evaluate their understanding of academic materials and improve their learning experience.

Students can upload their lecture materials and educational documents. The platform uses Artificial Intelligence to summarize content, generate questions, and evaluate student answers.

## 🚀 Key Features

- **Document Upload:** Students can upload their lecture materials and educational content.
- **AI Summarization:** Generate summaries of uploaded educational materials.
- **Question Generation:** Automatically generate questions based on uploaded content.
- **Multiple Question Types:**
  - Multiple Choice Questions (MCQ)
  - True / False
  - Question & Answer (Q&A)
- **Automated Answer Evaluation:** Evaluate student answers using AI.

## 🧠 AI Technologies

- **FLAN-T5:** Fine-tuned for generating educational MCQs.
- **Hugging Face Transformers:** Used for model development and fine-tuning.
- **Gemini 3.1 Flash-Lite:** Used for automated student answer evaluation.
- **PyTorch:** Used in the model training workflow.

## 👨‍💻 My Contributions

My main responsibility was developing the AI-based MCQ generation component and implementing automated answer evaluation.

### 1. MCQ Generation – FLAN-T5 Fine-Tuning

- Collected and prepared datasets from multiple sources.
- Combined different question patterns and subject domains, including logical reasoning and scientific questions.
- Fine-tuned FLAN-T5 for educational MCQ generation.
- Trained the model using Google Colab with an NVIDIA T4 GPU.
- Evaluated model performance using:
  - Training Loss
  - BLEU Score
  - LLM-as-a-Judge

### 2. Automated Answer Evaluation – Gemini

- Integrated Gemini 3.1 Flash-Lite for evaluating student answers.
- Designed an evaluation workflow using the original question and the student's submitted answer as input.
- Enabled automated assessment of student answer correctness.

## 🛠️ Technologies & Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Model | FLAN-T5 |
| AI Framework | Hugging Face Transformers |
| Deep Learning | PyTorch |
| AI Integration | Gemini |
| Training Environment | Google Colab |
| GPU | NVIDIA T4 |
| Evaluation | Loss, BLEU, LLM-as-a-Judge |

## 👥 Project Information

**Project Name:** SmartQuiz  
**Project Type:** Team Project  
**Training Program:** AI Engineer – Tamkeen Syrian Programmer Company  
**Training Duration:** 100 Hours

## 📌 Project Status

Developed as a practical team project during the AI Engineer training program.

---

*SmartQuiz aims to make learning more interactive through AI-powered educational assessment.*
