#!/usr/bin/env python3
"""
Bean Disease Detector - Local Runner
"""

import os
import sys
import subprocess
import webbrowser
import threading
import time

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = ['tensorflow', 'flask', 'pillow', 'matplotlib', 'numpy']
    missing = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    return missing

def install_dependencies():
    """Install required packages"""
    print("📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def check_model():
    """Check if model file exists"""
    model_path = 'models/SUPERIOR_bean_model.h5'
    if os.path.exists(model_path):
        size = os.path.getsize(model_path) / (1024 * 1024)
        print(f"✅ Model found: {model_path} ({size:.1f} MB)")
        return True
    else:
        print(f"❌ Model not found: {model_path}")
        print("💡 Please place SUPERIOR_bean_model.h5 in the models/ folder")
        return False

def start_application():
    """Start the Flask application"""
    print("🚀 Starting Bean Disease Detector...")
    print("📍 Application will be available at: http://localhost:5000")
    print("⏹️  Press Ctrl+C to stop the server")
    
    # Open browser after delay
    def open_browser():
        time.sleep(3)
        webbrowser.open('http://localhost:5000')
    
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Start Flask app
    from app import app
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)

def main():
    print("🌱 Bean Disease Detector - Local Deployment")
    print("=" * 50)
    
    # Check model
    if not check_model():
        response = input("Continue without model? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Check dependencies
    missing = check_dependencies()
    if missing:
        print(f"❌ Missing: {', '.join(missing)}")
        response = input("Install dependencies? (y/n): ")
        if response.lower() == 'y':
            if not install_dependencies():
                return
        else:
            print("Please run: pip install -r requirements.txt")
            return
    
    # Start application
    try:
        start_application()
    except KeyboardInterrupt:
        print("\n👋 Shutting down...")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()