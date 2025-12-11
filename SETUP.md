# Sign Language Video Call Application - Setup Guide

A real-time video conferencing application with sign language detection and speech-to-sign conversion.

## Prerequisites

- **Python 3.11** (required for MediaPipe compatibility)
- **Homebrew** (for macOS users)
- **Webcam and microphone**
- **Modern web browser** (Chrome, Firefox, or Edge recommended for WebRTC support)

## Installation

### 1. Install Python 3.11

For macOS users:
```bash
brew install python@3.11
```

For other systems, download Python 3.11 from [python.org](https://www.python.org/downloads/)

### 2. Clone or Download the Repository

```bash
cd /path/to/Sign-Language-Video-Call-Application
```

### 3. Create Virtual Environment

```bash
# Create virtual environment with Python 3.11
/opt/homebrew/bin/python3.11 -m venv venv

# Or if python3.11 is in your PATH:
python3.11 -m venv venv
```

### 4. Activate Virtual Environment

**macOS/Linux:**
```bash
source venv/bin/activate
```

**Windows:**
```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install flask flask-socketio opencv-python numpy pandas scikit-learn mediapipe Pillow SpeechRecognition python-socketio python-engineio
```

## Running the Application

### 1. Start the Flask Server

```bash
source venv/bin/activate  # Make sure virtual environment is activated
python app.py
```

You should see output like:
```
INFO:__main__:Sign language model loaded successfully
 * Running on http://127.0.0.1:5001
 * Running on http://172.16.50.216:5001
```

### 2. Open in Browser

Navigate to: **http://127.0.0.1:5001**

### 3. Grant Permissions

When prompted, allow the browser to access your:
- Camera
- Microphone

## Using the Application

### Creating a Room

1. Click the **"Create Room"** button on the homepage
2. A Room ID will be generated and displayed
3. Share this Room ID with the person you want to call
4. Wait for them to join

### Joining a Room

1. Enter the Room ID in the input field
2. Click **"Join Room"**
3. You'll be connected to the video call

### During the Call

- **Toggle Camera**: Click the camera icon to turn your video on/off
- **Toggle Microphone**: Click the microphone icon to mute/unmute
- **Sign Language Detection**: Show hand signs to your camera - detected signs will appear on screen
- **Speech-to-Sign**:
  - Click "Start Speech Recognition" and speak, OR
  - Type text in the input field
  - Click "Convert to Sign" to see sign language images
- **Leave Room**: Click "Leave Room" to end the call

## Troubleshooting

### Port 5000 Already in Use

**Problem**: macOS AirPlay Receiver uses port 5000 by default.

**Solution**: The application has been configured to run on port 5001. If you need to change it, edit `app.py` line 440:
```python
socketio.run(app, debug=True, host='0.0.0.0', port=5001, allow_unsafe_werkzeug=True)
```

### MediaPipe Installation Issues

**Problem**: MediaPipe doesn't support Python 3.12+

**Solution**: Use Python 3.11 as specified in the installation steps.

### Camera/Microphone Not Working

**Problem**: Browser doesn't have permission to access devices.

**Solution**:
1. Check browser permissions (usually in address bar or settings)
2. Make sure no other application is using the camera
3. Try using Chrome or Firefox for better WebRTC support

### Model Version Warning

You may see warnings about scikit-learn version mismatch:
```
InconsistentVersionWarning: Trying to unpickle estimator from version 1.6.1 when using version 1.8.0
```

This is expected and the model should still work. If you encounter issues, you may need to retrain the model with `backend/train3.py`.

### Connection Issues Between Users

**Problem**: Video doesn't connect between users.

**Possible causes**:
1. **Network/Firewall**: Both users need to be on networks that allow WebRTC connections
2. **Browser compatibility**: Use Chrome, Firefox, or Edge
3. **STUN servers**: The app uses Google's public STUN servers which should work for most cases

## Technical Details

### Architecture

- **Frontend**: HTML, CSS, JavaScript with Socket.IO client and WebRTC
- **Backend**: Flask server with Socket.IO for WebSocket signaling
- **ML Model**: RandomForest classifier (34 features per hand)
- **Hand Detection**: MediaPipe Hands (21 landmarks per hand)
- **Video Protocol**: WebRTC peer-to-peer with STUN servers

### Key Features

1. **Room-based system**: Maximum 2 users per room
2. **Real-time sign language detection**: Uses MediaPipe hand landmarks + ML model
3. **Speech-to-sign conversion**: Displays sign language images for words/letters
4. **WebRTC peer-to-peer**: Direct video connection between users

### File Structure

```
Sign-Language-Video-Call-Application/
├── app.py                          # Flask server and main application logic
├── templates/
│   └── index.html                  # Web interface
├── static/
│   ├── script.js                   # Client-side JavaScript
│   └── style.css                   # Styling
├── backend/
│   ├── sign_language_model3.pkl    # Trained ML model
│   ├── hand_gesture_dataset.csv    # Training dataset
│   ├── train3.py                   # Model training script
│   └── image/                      # Sign language images (A-Z, 0-9, words)
└── venv/                           # Virtual environment (created by you)
```

## Development

To modify the model or retrain it, see `backend/train3.py`.

To stop the server, press `Ctrl+C` in the terminal.

## Important Notes

- This is a **development server** using Werkzeug. For production, use a proper WSGI server like Gunicorn or uWSGI.
- The application currently supports **2 users per room** maximum.
- Sign language detection works best in **good lighting** with **clear hand visibility**.
- The ML model was trained on specific signs - accuracy depends on the training data.

## Support

For issues or questions about the application, refer to the codebase documentation or check the console logs for error messages.
