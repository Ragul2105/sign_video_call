# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Running the Application
```bash
python app.py
```
The Flask server runs on `http://localhost:5000` with debug mode enabled.

### Installing Dependencies
```bash
# Activate virtual environment first
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Python Version
Requires Python 3.8 or higher (currently using Python 3.13 in venv).

## Architecture Overview

### Application Type
Flask-based real-time video call application with sign language detection and speech-to-sign conversion capabilities. Uses WebRTC for peer-to-peer video communication and WebSockets (Socket.IO) for signaling and room management.

### Core Components

**Flask Server (`app.py`)**
- Main application entry point combining WebSocket event handling, sign language processing, and video frame processing
- Manages room-based system for peer-to-peer connections (2 users max per room)
- Handles WebRTC signaling (offers, answers, ICE candidates) through Socket.IO
- Processes video frames for real-time sign language detection using MediaPipe
- Serves sign language images for speech-to-sign conversion

**Client-Side (`static/script.js`)**
- WebRTC peer connection management
- Socket.IO client for real-time communication
- Video stream handling (local/remote)
- Speech recognition integration (Web Speech API)
- UI controls for camera/microphone toggling

**Machine Learning Backend (`backend/`)**
- `sign_language_model3.pkl`: Trained RandomForest model for sign language detection
- `train3.py`: Training script with HandLandmarkDetector class and feature extraction
- `images/`: Sign language image library (letters A-Z, numbers 0-10, common words/phrases)
- `hand_gesture_dataset.csv`: Training dataset

### Feature Extraction System
The application uses a 34-feature system per hand (71 total features for both hands):
1. **Relative Distances (6)**: Key distances normalized by hand size
2. **Landmark Angles (5)**: Angles between key hand points
3. **Bounding Box (4)**: Normalized coordinates
4. **Finger Spreads (4)**: Distance between adjacent fingertips
5. **Hand Orientation (2)**: Wrist-to-finger angles
6. **Finger Flexion (5)**: Bend angle for each finger
7. **Finger Tip to Palm Distances (5)**: Normalized distances
8. **3D Depth Features (3)**: Z-axis range, mean, and standard deviation

Feature extraction is implemented identically in both `app.py` (for real-time detection) and `train3.py` (for training).

### WebSocket Event Flow
1. **Room Management**: `create_room`, `join_room` (max 2 users)
2. **WebRTC Signaling**: `offer`, `answer`, `ice_candidate`
3. **Video Processing**: `video_frame` (base64-encoded frames sent to server)
4. **Sign Detection**: `sign_detected` (results sent back to client)
5. **Speech-to-Sign**: `speech_to_sign` (text converted to image paths)

### Directory Structure Quirk
Note: The templates directory is misspelled as `templaets/` in the codebase. The `app.py` file expects `templates/` but the actual directory is `templaets/`. This may cause issues when Flask tries to render templates.

## Key Dependencies
- **Flask + Flask-SocketIO**: Web server and WebSocket support
- **MediaPipe**: Hand landmark detection (21 landmarks per hand)
- **OpenCV**: Image/video processing
- **scikit-learn**: RandomForest classifier for sign detection
- **WebRTC**: Browser-based peer-to-peer video communication (client-side)
- **eventlet/gevent**: Async server support for Socket.IO

## Image Serving
Sign language images are served through `/image/<filename>` route from `backend/image/` directory. The system prioritizes whole-word images over character-by-character spelling.

## Model Loading
The application loads `sign_language_model3.pkl` at startup. The pickle file may contain either a raw model or a dictionary with a 'model' key. The loading logic handles both cases.
