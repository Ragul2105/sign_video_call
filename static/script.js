// DOM Elements
const joinContainer = document.getElementById('join-container');
const callContainer = document.getElementById('call-container');
const connectionStatus = document.getElementById('connection-status');
const roomIdDisplay = document.getElementById('room-id-display');
const roomIdInput = document.getElementById('room-id-input');
const createRoomBtn = document.getElementById('create-room-btn');
const joinRoomBtn = document.getElementById('join-room-btn');
const toggleVideoBtn = document.getElementById('toggle-video-btn');
const toggleMicBtn = document.getElementById('toggle-mic-btn');
const leaveBtn = document.getElementById('leave-btn');
const localVideo = document.getElementById('local-video');
const remoteVideo = document.getElementById('remote-video');
const localCaption = document.getElementById('local-caption');
const remoteCaption = document.getElementById('remote-caption');
const localSignDisplay = document.getElementById('local-sign-display');
const remoteSignDisplay = document.getElementById('remote-sign-display');
const captionLog = document.getElementById('caption-log');
const clearCaptionsBtn = document.getElementById('clear-captions-btn');

// WebRTC configuration
const servers = {
    iceServers: [
        { urls: 'stun:stun.l.google.com:19302' },
        { urls: 'stun:stun1.l.google.com:19302' }
    ]
};

// Global variables
let socket;
let localStream;
let peerConnection;
let roomId;
let isCameraOn = true;
let isMicOn = true;
let isConnected = false;
let frameInterval;
let isRemoteVideoConnected = false;
let lastLocalSign = '';
let lastRemoteSign = '';
let signStabilityCount = 0;
const STABILITY_THRESHOLD = 3; // Number of consistent detections before showing

// Initialize the app
function init() {
    // Connect to the server using Socket.IO
    socket = io();
    
    // Setup socket event listeners
    setupSocketEvents();
    
    // Setup UI event listeners
    setupUIEvents();
}

// Setup Socket.IO event listeners
function setupSocketEvents() {
    socket.on('connect', () => {
        console.log('Connected to server');
    });
    
    socket.on('disconnect', () => {
        console.log('Disconnected from server');
        handleDisconnect();
    });
    
    socket.on('room_created', (data) => {
        handleRoomCreated(data.room_id);
    });
    
    socket.on('room_joined', (data) => {
        if (data.success) {
            handleRoomJoined(data.room_id);
        } else {
            alert(`Failed to join room: ${data.message}`);
            hideConnectionStatus();
        }
    });
    
    socket.on('user_joined', (data) => {
        console.log(`User joined: ${data.sid}`);
        // Start call when a new user joins
        startCall();
    });
    
    socket.on('user_left', (data) => {
        console.log(`User left: ${data.sid}`);
        handlePeerDisconnect();
    });
    
    socket.on('video_frame', (data) => {
        // Display the processed video frame from the remote user
        if (!isRemoteVideoConnected) {
            let img = new Image();
            img.onload = () => {
                // Only update if remote video is still active and WebRTC stream isn't connected
                if (!isRemoteVideoConnected) {
                    remoteVideo.style.backgroundImage = `url(${data.frame})`;
                    remoteVideo.style.backgroundSize = 'cover';
                    remoteVideo.style.backgroundPosition = 'center';
                }
            };
            img.src = data.frame;
        }
        
        // Update remote sign caption
        if (data.detected_sign && data.detected_sign !== 'None') {
            updateRemoteSign(data.detected_sign);
        }
    });
    
    // Handle sign detection for local video
    socket.on('sign_detected', (data) => {
        console.log('Sign detected event received:', data);
        if (data.sign && data.sign !== 'None') {
            console.log('Updating local sign display with:', data.sign);
            updateLocalSign(data.sign);
        }
    });
}

// Setup UI event listeners
function setupUIEvents() {
    createRoomBtn.addEventListener('click', createRoom);
    joinRoomBtn.addEventListener('click', joinRoom);
    toggleVideoBtn.addEventListener('click', toggleVideo);
    toggleMicBtn.addEventListener('click', toggleMic);
    leaveBtn.addEventListener('click', leaveRoom);
    clearCaptionsBtn.addEventListener('click', clearCaptionHistory);
}

// Update local sign display
function updateLocalSign(sign) {
    if (sign && sign !== lastLocalSign) {
        lastLocalSign = sign;
        localSignDisplay.textContent = sign;
        localSignDisplay.classList.add('detected');
        
        // Update caption overlay
        const captionText = localCaption.querySelector('.caption-text');
        captionText.textContent = sign;
        localCaption.classList.add('active');
        
        // Add to caption history
        addToCaptionHistory('You', sign);
        
        // Clear highlight after a moment
        setTimeout(() => {
            localSignDisplay.classList.remove('detected');
        }, 1000);
    }
}

// Update remote sign display
function updateRemoteSign(sign) {
    if (sign && sign !== lastRemoteSign) {
        lastRemoteSign = sign;
        remoteSignDisplay.textContent = sign;
        remoteSignDisplay.classList.add('detected');
        
        // Update caption overlay
        const captionText = remoteCaption.querySelector('.caption-text');
        captionText.textContent = sign;
        remoteCaption.classList.add('active');
        
        // Add to caption history
        addToCaptionHistory('Remote', sign);
        
        // Clear highlight after a moment
        setTimeout(() => {
            remoteSignDisplay.classList.remove('detected');
        }, 1000);
    }
}

// Add sign to caption history
function addToCaptionHistory(sender, sign) {
    // Remove placeholder if exists
    const placeholder = captionLog.querySelector('.placeholder-text');
    if (placeholder) {
        placeholder.remove();
    }
    
    const entry = document.createElement('div');
    entry.className = 'caption-entry';
    
    const time = new Date().toLocaleTimeString();
    entry.innerHTML = `<span class="caption-time">[${time}]</span> <span class="caption-sender">${sender}:</span> <span class="caption-sign">${sign}</span>`;
    
    captionLog.appendChild(entry);
    captionLog.scrollTop = captionLog.scrollHeight;
}

// Clear caption history
function clearCaptionHistory() {
    captionLog.innerHTML = '<p class="placeholder-text">Signs will appear here as they are detected...</p>';
    lastLocalSign = '';
    lastRemoteSign = '';
}

// Handle room creation
function createRoom() {
    showConnectionStatus();
    socket.emit('create_room');
}

// Handle joining a room
function joinRoom() {
    const roomIdToJoin = roomIdInput.value.trim();
    if (roomIdToJoin) {
        showConnectionStatus();
        socket.emit('join_room', { room_id: roomIdToJoin });
    } else {
        alert('Please enter a room ID');
    }
}

// Handle successful room creation
function handleRoomCreated(newRoomId) {
    roomId = newRoomId;
    roomIdDisplay.textContent = roomId;
    startLocalStream();
}

// Handle successful room joining
function handleRoomJoined(joinedRoomId) {
    roomId = joinedRoomId;
    roomIdDisplay.textContent = roomId;
    startLocalStream();
}

// Start local video stream
async function startLocalStream() {
    try {
        localStream = await navigator.mediaDevices.getUserMedia({ 
            video: true, 
            audio: true 
        });
        
        localVideo.srcObject = localStream;
        
        hideConnectionStatus();
        hideJoinUI();
        showCallUI();
        
        // Start sending video frames for processing
        startSendingVideoFrames();
        
    } catch (error) {
        console.error('Error accessing media devices:', error);
        alert('Could not access camera or microphone. Please check permissions.');
        hideConnectionStatus();
    }
}

// Start a WebRTC call
function startCall() {
    createPeerConnection();
    
    // Add all local tracks to the peer connection
    localStream.getTracks().forEach(track => {
        peerConnection.addTrack(track, localStream);
    });
    
    // Create and send an offer
    createAndSendOffer();
}

// Create a WebRTC peer connection
function createPeerConnection() {
    peerConnection = new RTCPeerConnection(servers);
    
    // Handle ICE candidates
    peerConnection.onicecandidate = (event) => {
        if (event.candidate) {
            socket.emit('ice_candidate', {
                candidate: event.candidate.toJSON(),
                room_id: roomId
            });
        }
    };
    
    // Handle connection state changes
    peerConnection.onconnectionstatechange = () => {
        if (peerConnection.connectionState === 'connected') {
            console.log('Peers connected');
            isConnected = true;
        }
    };
    
    // Handle incoming tracks
    peerConnection.ontrack = (event) => {
        if (remoteVideo.srcObject !== event.streams[0]) {
            console.log('Received remote stream via WebRTC');
            remoteVideo.srcObject = event.streams[0];
            isRemoteVideoConnected = true;
        }
    };
    
    // Handle ICE connection state changes
    peerConnection.oniceconnectionstatechange = () => {
        console.log('ICE state:', peerConnection.iceConnectionState);
        if (peerConnection.iceConnectionState === 'disconnected' || 
            peerConnection.iceConnectionState === 'failed' || 
            peerConnection.iceConnectionState === 'closed') {
            handlePeerDisconnect();
        }
    };
    
    // Listen for ICE candidates from the server
    socket.on('ice_candidate', (data) => {
        const candidate = new RTCIceCandidate(data.candidate);
        peerConnection.addIceCandidate(candidate)
            .catch(e => console.error('Error adding ICE candidate:', e));
    });
    
    // Handle offer and answer
    socket.on('offer', async (data) => {
        if (!peerConnection) createPeerConnection();
        
        await peerConnection.setRemoteDescription(new RTCSessionDescription(data.offer));
        
        const answer = await peerConnection.createAnswer();
        await peerConnection.setLocalDescription(answer);
        
        socket.emit('answer', {
            answer: answer,
            room_id: roomId
        });
    });
    
    socket.on('answer', async (data) => {
        await peerConnection.setRemoteDescription(new RTCSessionDescription(data.answer))
            .catch(e => console.error('Error setting remote description:', e));
    });
}

// Create and send an offer to the peer
async function createAndSendOffer() {
    const offer = await peerConnection.createOffer();
    await peerConnection.setLocalDescription(offer);
    
    socket.emit('offer', {
        offer: offer,
        room_id: roomId
    });
}

// Start sending video frames to the server for sign language detection
function startSendingVideoFrames() {
    // Create a canvas to capture video frames
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    
    // Set canvas size to match video
    canvas.width = 640;
    canvas.height = 480;
    
    // Send frames every 200ms for more responsive detection
    frameInterval = setInterval(() => {
        if (localStream && isCameraOn) {
            try {
                // Make sure video is properly initialized before using it
                if (localVideo.videoWidth > 0 && localVideo.videoHeight > 0) {
                    ctx.drawImage(localVideo, 0, 0, canvas.width, canvas.height);
                    const frameData = canvas.toDataURL('image/jpeg', 0.7);
                    
                    // Send the frame to the server
                    socket.emit('video_frame', { frame: frameData });
                }
            } catch (error) {
                console.error('Error capturing video frame:', error);
            }
        }
    }, 200);
}

// Toggle video on/off
function toggleVideo() {
    isCameraOn = !isCameraOn;
    
    localStream.getVideoTracks().forEach(track => {
        track.enabled = isCameraOn;
    });
    
    // Update UI
    toggleVideoBtn.innerHTML = isCameraOn ? 
        '<i class="fas fa-video"></i>' : 
        '<i class="fas fa-video-slash"></i>';
    
    // Hide caption when video is off
    if (!isCameraOn) {
        localCaption.classList.remove('active');
        localSignDisplay.textContent = 'Camera off';
    } else {
        localSignDisplay.textContent = 'Waiting for sign...';
    }
}

// Toggle microphone on/off
function toggleMic() {
    isMicOn = !isMicOn;
    
    localStream.getAudioTracks().forEach(track => {
        track.enabled = isMicOn;
    });
    
    // Update UI
    toggleMicBtn.innerHTML = isMicOn ? 
        '<i class="fas fa-microphone"></i>' : 
        '<i class="fas fa-microphone-slash"></i>';
}

// Leave the current room
function leaveRoom() {
    // Stop sending frames
    clearInterval(frameInterval);
    
    // Close peer connection
    if (peerConnection) {
        peerConnection.close();
        peerConnection = null;
    }
    
    // Stop local media tracks
    if (localStream) {
        localStream.getTracks().forEach(track => track.stop());
        localStream = null;
    }
    
    // Reset video elements
    localVideo.srcObject = null;
    remoteVideo.srcObject = null;
    remoteVideo.style.backgroundImage = '';
    
    // Reset UI
    showJoinUI();
    hideCallUI();
    
    // Reset variables
    roomId = null;
    isConnected = false;
    isRemoteVideoConnected = false;
    
    // Reload the page for a fresh start
    window.location.reload();
}

// Handle peer disconnect
function handlePeerDisconnect() {
    remoteVideo.srcObject = null;
    remoteCaption.classList.remove('active');
    remoteSignDisplay.textContent = 'Disconnected';
    
    if (peerConnection) {
        peerConnection.close();
        peerConnection = null;
    }
    
    isConnected = false;
    isRemoteVideoConnected = false;
}

// Handle server disconnect
function handleDisconnect() {
    alert('Disconnected from server. Please refresh the page.');
    leaveRoom();
}

// Show/hide UI elements
function showJoinUI() {
    joinContainer.classList.remove('hidden');
}

function hideJoinUI() {
    joinContainer.classList.add('hidden');
}

function showCallUI() {
    callContainer.classList.remove('hidden');
}

function hideCallUI() {
    callContainer.classList.add('hidden');
}

function showConnectionStatus() {
    connectionStatus.classList.remove('hidden');
}

function hideConnectionStatus() {
    connectionStatus.classList.add('hidden');
}

// Initialize the app when the page loads
window.addEventListener('load', init); 