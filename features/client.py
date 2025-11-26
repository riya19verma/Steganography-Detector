"""
Python Client for Steganalysis API
Provides easy-to-use interface for interacting with the server
"""

import requests
import base64
import os
from pathlib import Path
from typing import Union, List, Dict
import json

class SteganalysisClient:
    def __init__(self, server_url: str = "http://localhost:5000"):
        """
        Initialize client with server URL.
        
        Args:
            server_url: Base URL of the steganalysis server
        """
        self.server_url = server_url.rstrip('/')
        self.session = requests.Session()
    
    def check_health(self) -> Dict:
        """Check if server is running and model is loaded."""
        try:
            response = self.session.get(f"{self.server_url}/api/health")
            return response.json()
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def analyze_file(self, image_path: str) -> Dict:
        """
        Analyze a single image file.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with prediction results
        """
        if not os.path.exists(image_path):
            return {
                'success': False,
                'error': f"File not found: {image_path}"
            }
        
        try:
            with open(image_path, 'rb') as f:
                files = {'image': (os.path.basename(image_path), f)}
                response = self.session.post(
                    f"{self.server_url}/api/analyze",
                    files=files
                )
            
            return response.json()
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def analyze_base64(self, base64_string: str) -> Dict:
        """
        Analyze a base64-encoded image.
        
        Args:
            base64_string: Base64-encoded image data
            
        Returns:
            Dictionary with prediction results
        """
        try:
            response = self.session.post(
                f"{self.server_url}/api/analyze_base64",
                json={'image': base64_string}
            )
            
            return response.json()
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def analyze_batch(self, image_paths: List[str]) -> Dict:
        """
        Analyze multiple images at once.
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            Dictionary with batch results
        """
        try:
            files = []
            for path in image_paths:
                if os.path.exists(path):
                    files.append(
                        ('images[]', (os.path.basename(path), open(path, 'rb')))
                    )
            
            if not files:
                return {
                    'success': False,
                    'error': 'No valid files found'
                }
            
            response = self.session.post(
                f"{self.server_url}/api/batch_analyze",
                files=files
            )
            
            # Close file handles
            for _, (_, f) in files:
                f.close()
            
            return response.json()
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def analyze_directory(self, directory: str, recursive: bool = False) -> Dict:
        """
        Analyze all images in a directory.
        
        Args:
            directory: Path to directory
            recursive: Search subdirectories if True
            
        Returns:
            Dictionary with results for all images
        """
        extensions = {'.png', '.jpg', '.jpeg', '.bmp'}
        image_files = []
        
        dir_path = Path(directory)
        if not dir_path.exists():
            return {
                'success': False,
                'error': f"Directory not found: {directory}"
            }
        
        # Find all images
        if recursive:
            for ext in extensions:
                image_files.extend(dir_path.rglob(f"*{ext}"))
        else:
            for ext in extensions:
                image_files.extend(dir_path.glob(f"*{ext}"))
        
        if not image_files:
            return {
                'success': False,
                'error': 'No images found in directory'
            }
        
        # Convert to strings
        image_paths = [str(p) for p in image_files]
        
        print(f"Found {len(image_paths)} images")
        return self.analyze_batch(image_paths)
    
    def print_result(self, result: Dict):
        """Pretty print a single result."""
        if not result.get('success'):
            print(f"❌ Error: {result.get('error')}")
            return
        
        prediction = result['prediction']
        confidence = result['confidence'] * 100
        
        icon = "✅" if prediction == "Cover" else "⚠️"
        
        print(f"\n{icon} Prediction: {prediction}")
        print(f"   Confidence: {confidence:.2f}%")
        
        if 'filename' in result:
            print(f"   File: {result['filename']}")
    
    def print_batch_results(self, results: Dict):
        """Pretty print batch results."""
        if not results.get('success'):
            print(f"❌ Error: {results.get('error')}")
            return
        
        print(f"\n{'='*60}")
        print(f"BATCH ANALYSIS RESULTS")
        print(f"{'='*60}")
        print(f"Total images: {results['total']}\n")
        
        cover_count = 0
        stego_count = 0
        
        for i, res in enumerate(results['results'], 1):
            prediction = res['prediction']
            confidence = res['confidence'] * 100
            filename = res['filename']
            
            if prediction == "Cover":
                cover_count += 1
                icon = "✅"
            else:
                stego_count += 1
                icon = "⚠️"
            
            print(f"{i}. {icon} {filename}")
            print(f"   → {prediction} ({confidence:.2f}%)")
        
        print(f"\n{'='*60}")
        print(f"Summary:")
        print(f"  Clean images: {cover_count}")
        print(f"  Stego images: {stego_count}")
        print(f"{'='*60}\n")


# ============ EXAMPLE USAGE ============

def main():
    # Initialize client
    client = SteganalysisClient(server_url="http://localhost:5000")
    
    # Check if server is running
    print("Checking server health...")
    health = client.check_health()
    print(f"Status: {health.get('status')}")
    print(f"Model loaded: {health.get('model_loaded')}\n")
    
    if health.get('status') != 'healthy':
        print("❌ Server is not running or not healthy!")
        print("Please start the server first: python stego_server.py")
        return
    
    # Example 1: Analyze single image
    print("\n" + "="*60)
    print("EXAMPLE 1: Analyze Single Image")
    print("="*60)
    
    image_path = "test_image.png"  # Change to your image path
    if os.path.exists(image_path):
        result = client.analyze_file(image_path)
        client.print_result(result)
    else:
        print(f"⚠️  Image not found: {image_path}")
    
    # Example 2: Analyze batch
    print("\n" + "="*60)
    print("EXAMPLE 2: Batch Analysis")
    print("="*60)
    
    image_paths = [
        "data/stego/image1_stego.png",
        "data/clean/image1.png",
        "data/stego/image2_stego.png"
    ]
    
    # Filter existing files
    existing_files = [p for p in image_paths if os.path.exists(p)]
    
    if existing_files:
        results = client.analyze_batch(existing_files)
        client.print_batch_results(results)
    else:
        print("⚠️  No test images found")
    
    # Example 3: Analyze directory
    print("\n" + "="*60)
    print("EXAMPLE 3: Directory Analysis")
    print("="*60)
    
    test_dir = "data/stego"  # Change to your directory
    if os.path.exists(test_dir):
        results = client.analyze_directory(test_dir, recursive=False)
        client.print_batch_results(results)
    else:
        print(f"⚠️  Directory not found: {test_dir}")
    
    # Example 4: Base64 encoding
    print("\n" + "="*60)
    print("EXAMPLE 4: Base64 Analysis")
    print("="*60)
    
    if os.path.exists(image_path):
        with open(image_path, 'rb') as f:
            img_data = base64.b64encode(f.read()).decode('utf-8')
        
        result = client.analyze_base64(img_data)
        client.print_result(result)
    else:
        print(f"⚠️  Image not found: {image_path}")


# ============ COMMAND LINE INTERFACE ============

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Steganalysis Client")
    parser.add_argument('--server', default='http://localhost:5000',
                       help='Server URL (default: http://localhost:5000)')
    parser.add_argument('--file', help='Analyze single file')
    parser.add_argument('--batch', nargs='+', help='Analyze multiple files')
    parser.add_argument('--dir', help='Analyze directory')
    parser.add_argument('--recursive', action='store_true',
                       help='Recursively search directory')
    parser.add_argument('--demo', action='store_true',
                       help='Run demo examples')
    
    args = parser.parse_args()
    
    client = SteganalysisClient(server_url=args.server)
    
    # Check health
    health = client.check_health()
    if health.get('status') != 'healthy':
        print("❌ Server is not available!")
        exit(1)
    
    if args.demo:
        main()
    
    elif args.file:
        result = client.analyze_file(args.file)
        client.print_result(result)
    
    elif args.batch:
        results = client.analyze_batch(args.batch)
        client.print_batch_results(results)
    
    elif args.dir:
        results = client.analyze_directory(args.dir, args.recursive)
        client.print_batch_results(results)
    
    else:
        print("No action specified. Use --help for options or --demo for examples")