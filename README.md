# MEDICO AI — Medical Image Analysis & Chatbot Assistant

MEDICO AI is a Streamlit-based application that uses YOLO object detection models to identify diseases from medical images (Tuberculosis/Lung, Eye Disease, Bone Fracture), generates AI-powered medical reports using Google Gemini, and includes a context-aware chatbot assistant for medical queries.

## Features

- 🔍 **AI-powered disease detection** using YOLO models
- 📄 **Automated medical report generation** using Gemini AI
- 💬 **Context-aware chatbot** that remembers conversation history and knows the patient's diagnosis
- 🖼️ Simple, clean Streamlit-based UI

## 📁 Project Structure

```
mediscan-ai/
├── main.py                          # Main Streamlit application
├── .env                              # Environment variables (API keys) — not committed to git
├── requirements.txt                  # Python dependencies
├── temp.jpg                          # Background image for the UI
├── tuberculosis(lung_cancer).pt      # YOLO model for TB/lung detection
├── eye_disease.pt                    # YOLO model for eye disease detection
├── bone_fracture.pt                  # YOLO model for bone fracture detection
└── README.md                         # This file
```

##  Requirements

- Python 3.9 – 3.11 (recommended)
- pip

##  Setup Instructions

### 1. Clone or download the project
```bash
git clone <your-repo-url>
cd mediscan-ai
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv venv
```
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key
Create a `.env` file in the project root with:
```
GEMINI_API_KEY=your_actual_api_key_here
```
You can generate a free key at [Google AI Studio](https://aistudio.google.com/app/apikey).

### 5. Add required files
Make sure the following files are placed in the project root (same folder as `main.py`):
- `temp.jpg` — any background image, renamed to `temp.jpg`
- `tuberculosis(lung_cancer).pt`
- `eye_disease.pt`
- `bone_fracture.pt`

### 6. Run the app
```bash
streamlit run main.py
```

The app will open automatically in your browser at `http://localhost:8501`.

## 🧭 How to Use

1. **Welcome Page** — enter patient name and ID, then proceed to analysis.
2. **Analysis and Report** — upload a medical image, select the relevant disease model, and submit. The app detects the condition and generates a medical report using Gemini.
3. **Medico AI (Chatbot)** — ask follow-up questions about the diagnosis or any general medical query. The chatbot remembers the conversation and is aware of the current patient's detected condition.

## 🛠️ Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `Model file not found` | Check that `.pt` filenames exactly match those in `main.py` |
| Chatbot not responding | Verify `GEMINI_API_KEY` is correctly set in `.env` |
| PyCharm shows garbled text/size warning when opening a `.pt` file | This is expected — `.pt` files are binary model files, not meant to be opened in a text editor. Just leave them in the project folder. |

## Notes

- This tool is intended for educational/demo purposes and does **not** replace professional medical diagnosis. Always consult a qualified doctor.
- `.env` and virtual environment folders should be added to `.gitignore` and never committed to version control.