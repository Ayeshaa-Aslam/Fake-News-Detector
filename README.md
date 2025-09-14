Fake News Detection App

A machine learning and NLP-based project to detect "Fake" vs "True" news articles using a Streamlit web app.  
Users can input news text and instantly check authenticity with confidence scores.

---

## 🚀 Features
- Detects whether a news article is **Fake** or **True**.  
- Preprocessing pipeline: lowercasing, tokenization, lemmatization, stopword removal.  
- TF-IDF vectorization for feature extraction.  
- Built with **Streamlit UI** for easy interaction.  
- Provides **confidence score (%)** for predictions.  

---

## 📊 Models & Accuracy
- **Logistic Regression** → ~98% (overfit, poor generalization)  
- **Naive Bayes** → ~93% (balanced & reliable, used in final app)  

---

## 🖥️ User Interface
- Built using **Streamlit**.  
- Simple text input box for pasting news.  
- Clear output with confidence:  
  - ✅ Green box → Real/True News  
  - ❌ Red box → Fake News  

---

## 📂 Dataset
- **Fake.csv** → 23,481 fake news articles  
- **True.csv** → 21,417 real news articles  

---

## ⚙️ Tech Stack
- **Python**  
- **NLTK** & **spaCy** (text preprocessing)  
- **Scikit-learn** (TF-IDF, Naive Bayes)  
- **Joblib** (model saving/loading)  
- **Streamlit** (UI development)  

---

## ▶️ Run Locally
```bash
# Clone repo
git clone https://github.com/USERNAME/Fake-News-Detection.git
cd Fake-News-Detection

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run App.py
