#!/usr/bin/env python3
"""
Simple HTTP server to serve the web dashboard.
Serves HTML, images, and evaluation results.
"""

import http.server
import socketserver
import os
import webbrowser
from pathlib import Path

PORT = 8000

class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Custom handler to serve files from project directory."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=os.getcwd(), **kwargs)
    
    def end_headers(self):
        # Add CORS headers for local development
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

def main():
    """Start the web server and open browser."""
    # Change to project directory
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    
    # Check if dashboard exists
    dashboard_path = project_dir / 'web_dashboard.html'
    if not dashboard_path.exists():
        print(f"Error: {dashboard_path} not found!")
        return
    
    # Start server
    with socketserver.TCPServer(("", PORT), CustomHTTPRequestHandler) as httpd:
        url = f"http://localhost:{PORT}/web_dashboard.html"
        print("=" * 60)
        print("Hardware Trojan Detection System - Web Dashboard")
        print("=" * 60)
        print(f"\nServer starting on port {PORT}...")
        print(f"Dashboard URL: {url}")
        print("\nPress Ctrl+C to stop the server")
        print("=" * 60)
        
        # Open browser
        try:
            webbrowser.open(url)
        except:
            print(f"\nCould not open browser automatically.")
            print(f"Please open: {url}")
        
        # Serve forever
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\nServer stopped.")

if __name__ == '__main__':
    main()

