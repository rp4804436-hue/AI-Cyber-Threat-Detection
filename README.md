# AI-Powered Cybersecurity Threat Detection System 🛡️

An Intelligent Intrusion Detection System (IDS) that uses Machine Learning to identify and block malicious network traffic in real-time.

## 🚀 Overview
This project utilizes a **Random Forest Classifier** trained on the **UNSW-NB15 dataset** to distinguish between normal network activities and various types of cyber-attacks.

### Key Features:
- **Automated Preprocessing**: Cleans and encodes network metadata.
- **High Accuracy**: Achieved **99.85%** accuracy during testing.
- **Real-Time Simulation**: A live dashboard simulation showing threat mitigation.

## 📁 Project Structure
- `src/train.py`: Trains the AI model.
- `src/preprocess.py`: Handles data cleaning.
- `main.py`: The live simulation dashboard.
- `models/`: Stores the trained AI 'brain'.

## 📊 Performance
- **Training Samples**: 82,332 packets
- **Accuracy Score**: 99.85%
- **Status**: Operational

## 🛠️ How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Train the model: `python -m src.train`
3. Start the simulation: `python main.py`