# ICICI Banking Knowledge Assistant

A RAG-based chatbot that answers banking questions from ICICI Bank policy documents, showing the source pages for each answer.

> Student project. Not an official ICICI Bank service.

## Problem
Information on deposits, KYC, cheques and customer protection is spread across many PDFs, so customers struggle to find it.

## Features
- Answers in simple English from 10 policy PDFs
- Shows source file and page number
- Adjustable number of passages per answer

## Tech stack
Python, Streamlit, LangChain, ChromaDB, Sentence Transformers (all-MiniLM-L6-v2), Groq (openai/gpt-oss-120b)

## How it works
PDFs → text chunks → embeddings → ChromaDB → relevant passages → LLM answer

## Evaluation (RAGAS, run in the notebook)
| Metric | Score |
|---|---|
| Faithfulness | 1.00 |
| Answer relevancy | 0.88 |
| Context precision | 1.00 |
| Context recall | 0.75 |

