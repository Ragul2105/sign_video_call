# How to Run the ISL Video Call Application

This guide provides step-by-step instructions to set up and run the Indian Sign Language (ISL) Video Call Application on your local machine.

## Features

- **Real-time ISL Detection**: Detects Indian Sign Language gestures during video calls
- **Live Captions**: Displays detected signs as captions on the video
- **Caption History**: Keeps a log of all detected signs during the call
- **Peer-to-Peer Video Calling**: Secure WebRTC-based video communication

## Prerequisites

- **Python 3.11** (Required for MediaPipe compatibility)
- **pip** (Python package manager)
- **Webcam and Microphone** access
- **Modern Web Browser** (Chrome, Firefox, or Edge recommended)

### Installing Python 3.11 (macOS)

If you don't have Python 3.11 installed, you can install it using Homebrew:

```bash
brew install python@3.11
```

## Quick Start

### Step 1: Clone or Navigate to the Project Directory

```bash
cd /path/to/Sign-Language-Video-Call-Application
```

### Step 2: Create a Virtual Environment

Create a virtual environment using Python 3.11:

```bash
# On macOS with Homebrew Python
/opt/homebrew/bin/python3.11 -m venv venv

# Or if python3.11 is in your PATH
python3.11 -m venv venv
```

### Step 3: Activate the Virtual Environment

**macOS/Linux:**
```bash
source venv/bin/activate
```

**Windows:**
```bash
venv\Scripts\activate
```

### Step 4: Upgrade pip and Install Dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python app.py
```

You should see output like:
```
INFO:__main__:Sign language model loaded successfully
...
(port) wsgi starting up on http://0.0.0.0:5001
```

### Step 6: Open the Application

Open your web browser and navigate to:

**http://127.0.0.1:5001**

## Using the Application

### Creating a Room
1. Click the **"Create Room"** button
2. A unique Room ID will be generated
3. Share this Room ID with the person you want to call

### Joining a Room
1. Enter the Room ID in the input field
2. Click **"Join Room"**
3. Allow camera and microphone access when prompted

### During the Call
- **Camera Toggle**: Turn your camera on/off
- **Microphone Toggle**: Mute/unmute your microphone
- **Sign Language Detection**: Show hand gestures to the camera for real-time ISL recognition
- **Live Captions**: Detected signs appear as captions over your video
- **Caption History**: View a log of all detected signs
- **Leave Room**: End the video call

### Supported Signs
- **Alphabets**: A-Z (Indian Sign Language alphabet)
- **Numbers**: 1-9
- **Common Words**: Hello, Namaste, Yes, No (based on trained model)

## Troubleshooting

### Model Loading Error
If you encounter errors loading the model (e.g., incompatible pickle file), you can retrain it:

```bash
source venv/bin/activate
python -c "
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('backend/hand_gesture_dataset.csv')
gestures = df['Gesture_Name'].unique().tolist()
X = df.drop(['Gesture_Name'], axis=1)
y = df['Gesture_Name']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

sign_requirements = {}
for sign in df['Gesture_Name'].unique():
    sign_data = df[df['Gesture_Name'] == sign]
    sign_requirements[sign] = {
        'is_double_hand': bool(sign_data['Is_Double_Hand'].iloc[0]),
        'requires_right': any(sign_data['Right_Hand_Present'] > 0),
        'requires_left': any(sign_data['Left_Hand_Present'] > 0)
    }

with open('backend/sign_language_model3.pkl', 'wb') as f:
    pickle.dump({'model': model, 'gestures': gestures, 'sign_requirements': sign_requirements}, f)
print('Model retrained successfully!')
"
```

### Camera/Microphone Not Working
- Ensure your browser has permission to access the camera and microphone
- Check that no other application is using the camera
- Try using Chrome or Firefox for best WebRTC support

### Port Already in Use
If port 5001 is already in use, you can modify the port in `app.py` at the bottom of the file:

```python
socketio.run(app, host='0.0.0.0', port=5001, debug=True)  # Change 5001 to another port
```

## Project Structure

```
Sign-Language-Video-Call-Application/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html         # Web interface HTML
├── static/
│   ├── style.css          # Styling
│   └── script.js          # Client-side JavaScript
└── backend/
    ├── sign_language_model3.pkl   # Trained ML model
    ├── hand_gesture_dataset.csv   # Training dataset
    ├── train3.py                  # Training script
    └── image/                     # Sign language images
```

## Technologies Used

- **Flask** & **Flask-SocketIO**: Web server and real-time communication
- **MediaPipe**: Hand landmark detection (21 keypoints per hand)
- **scikit-learn**: Machine learning model for ISL sign recognition
- **WebRTC**: Peer-to-peer video calling
- **Socket.IO**: Real-time bidirectional communication

## Notes

- The application requires Python 3.11 for full MediaPipe compatibility
- Make sure to allow camera and microphone permissions in your browser
- The video call feature works best on the same local network
- Hand signs should be clearly visible to the camera for best detection accuracy
- The model is trained on the dataset in `backend/hand_gesture_dataset.csv`
