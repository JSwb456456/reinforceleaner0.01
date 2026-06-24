"""
Runner script to launch the live Polymarket-style BTC Prediction Flask + SocketIO server.
"""
import os
from server.app import app, socketio
import config

if __name__ == "__main__":
    # Ensure saved_models directory exists
    os.makedirs("saved_models", exist_ok=True)
    
    print("=" * 60)
    print(f"Starting BTC RL Prediction Server on http://{config.HOST}:{config.PORT}")
    print("=" * 60)
    
    # Run the eventlet-compatible SocketIO app
    socketio.run(app, host=config.HOST, port=config.PORT, debug=False)
