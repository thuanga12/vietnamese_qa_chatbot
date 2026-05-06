# Vietnamese QA Chatbot

## 1. Mô tả project

Project xây dựng chatbot hỏi đáp tiếng Việt sử dụng mô hình Transformer ViT5/T5. Hệ thống gồm pipeline huấn luyện, đánh giá mô hình và giao diện demo chatbot có lưu lịch sử hội thoại bằng SQLite.

## 2. Pipeline

Dataset → Cleaning → Tokenization → Fine-tuning → Evaluation → Save Best Model → Chat Interface → SQLite History → Dashboard

## 3. Cài đặt

```bash
pip install -r requirements.txt