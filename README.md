# 🧠 AI-Based Autism Detection using Federated Learning

## 📌 Overview
This project is an AI-based Autism Severity Detection system that uses Federated Learning to preserve user privacy. It predicts the severity level of autism (Mild, Moderate, Severe, Very Severe) based on behavioral inputs.

The system combines Machine Learning, Federated Learning, and a user-friendly Streamlit interface to assist in early screening.

---

## Live demo

https://autism-detection--federated-learning-dym9opnrw7tjmfmhh2egyz.streamlit.app

## 🚀 Features
- 🔒 Privacy-preserving Federated Learning (FL)
- 🧠 AI-based severity prediction
- 📊 Multi-client training (Adult, Children, Adolescent, Young datasets)
- 🌐 Interactive Streamlit web application
- 📄 Automatic PDF report generation
- 🧩 Behavioral pattern detection
- 🩺 Recommendations and parent guidance

---

## 🛠 Tech Stack
- Python
- PyTorch
- Flower (FLwr)
- Streamlit
- NumPy, Pandas
- Scikit-learn
- ReportLab

---

## 📂 Project Structure
autism-detection-fl/
│
├── app.py
├── client.py
├── server.py
├── model.py
├── datautils.py
├── predict.py
├── requirements.txt
│
├── adolescent.csv
├── Adult.csv
├── Children.csv
├── Young.csv
│
├── global_model.pth
├── bg_image.jpg


---

## ▶️ How to Run

### 1️⃣ Install dependencies
pip install -r requirements.txt

### 2️⃣ Start server
python server.py

### 3️⃣ Start clients (open multiple terminals)
python client.py adolescent
python client.py adult
python client.py children
python client.py young
### 4️⃣ Run Streamlit app
streamlit run app.py

---

## 📊 Output
- Predicts autism severity level
- Displays behavioral insights
- Provides recommendations
- Generates downloadable PDF report

---

## 🔍 How It Works
- Each client trains model locally
- Only weights are shared (not data)
- Server aggregates models (Federated Averaging)
- Final model predicts severity

---

## 📈 Future Improvements
- Cloud deployment (AWS / Azure)
- Improve accuracy with more data
- Mobile app integration

---

## ⚠️ Disclaimer
This project is for educational purposes only and does not replace professional medical diagnosis.









