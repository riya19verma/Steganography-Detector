import cv2
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os
from tqdm import tqdm
import pickle

class SteganalysisDetector:
    def __init__(self):
        # Use XGBoost classifier instead of Random Forest for better performance/tuning
        # `use_label_encoder=False` and `eval_metric='logloss'` silence legacy warnings
        self.model = XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, use_label_encoder=False, eval_metric='logloss')
        
    def extract_features(self, img: np.ndarray) -> np.ndarray:
        """
        Extract statistical features sensitive to LSB embedding.
        """
        features = []
        
        # 1. LSB plane statistics
        lsb_plane = img & 1  # extract LSB
        features.extend([
            np.mean(lsb_plane),
            np.std(lsb_plane),
            np.var(lsb_plane)
        ])
        
        # 2. Histogram features of LSB
        hist_lsb = np.histogram(lsb_plane.flatten(), bins=2, range=(0, 1))[0]
        hist_lsb = hist_lsb / hist_lsb.sum()  # normalize
        features.extend(hist_lsb.tolist())
        
        # 3. Adjacent pixel differences (detects embedding artifacts)
        diff_h = np.diff(img, axis=1).flatten()
        diff_v = np.diff(img, axis=0).flatten()
        
        features.extend([
            np.mean(diff_h),
            np.std(diff_h),
            np.mean(diff_v),
            np.std(diff_v)
        ])
        
        # 4. LSB flip rate (chi-square inspired)
        flat = img.flatten()
        pairs = flat[:-1:2]
        lsb_pairs = pairs & 1
        features.append(np.mean(lsb_pairs))
        
        # 5. Color channel correlations (if color image)
        if len(img.shape) == 3:
            for i in range(img.shape[2]):
                ch = img[:, :, i].flatten()
                features.extend([
                    np.mean(ch),
                    np.std(ch),
                    np.var(ch)
                ])
                
                # LSB stats per channel
                ch_lsb = ch & 1
                features.extend([
                    np.mean(ch_lsb),
                    np.std(ch_lsb)
                ])
        
        # 6. High-frequency content (edge detection sensitivity)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
            
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features.extend([
            np.mean(np.abs(laplacian)),
            np.std(laplacian)
        ])
        
        return np.array(features)
    
    def load_dataset(self, cover_dir: str, stego_dir: str, max_samples: int = None):
        """
        Load and extract features from cover and stego images.
        """
        X, y = [], []
        
        # Load cover images (label = 0)
        cover_files = [f for f in os.listdir(cover_dir) 
                      if f.lower().endswith(('.png', '.bmp', '.jpg', '.jpeg'))]
        if max_samples:
            cover_files = cover_files[:max_samples]
            
        print(f"Loading {len(cover_files)} cover images...")
        for file in tqdm(cover_files, desc="Cover"):
            path = os.path.join(cover_dir, file)
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            features = self.extract_features(img)
            X.append(features)
            y.append(0)  # cover
        
        # Load stego images (label = 1)
        stego_files = [f for f in os.listdir(stego_dir) 
                      if f.lower().endswith(('.png', '.bmp', '.jpg', '.jpeg'))]
        if max_samples:
            stego_files = stego_files[:max_samples]
            
        print(f"Loading {len(stego_files)} stego images...")
        for file in tqdm(stego_files, desc="Stego"):
            path = os.path.join(stego_dir, file)
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            features = self.extract_features(img)
            X.append(features)
            y.append(1)  # stego
        
        return np.array(X), np.array(y)
    
    def train(self, X_train, y_train):
        """Train the classifier."""
        print("Training classifier...")
        self.model.fit(X_train, y_train)
        print("✅ Training complete!")
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model."""
        y_pred = self.model.predict(X_test)
        
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Cover', 'Stego']))
    
    def predict(self, img_path: str) -> tuple:
        """
        Predict if a single image contains hidden data.
        Returns: (prediction, probability)
        """
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {img_path}")
        
        features = self.extract_features(img).reshape(1, -1)
        pred = self.model.predict(features)[0]
        prob = self.model.predict_proba(features)[0]
        
        return ('Stego' if pred == 1 else 'Cover', prob[1])
    
    def save_model(self, path: str):
        """Save trained model to disk."""
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"✅ Model saved to {path}")
    
    def load_model(self, path: str):
        """Load trained model from disk."""
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"✅ Model loaded from {path}")


# ============ MAIN USAGE ============
if __name__ == "__main__":
    # Initialize detector
    detector = SteganalysisDetector()
    
    # Load dataset
    X, y = detector.load_dataset(
        cover_dir="data/clean",
        stego_dir="data/stego",
        max_samples=None  # use all images, or limit for testing
    )
    
    print(f"\nDataset loaded: {len(X)} samples")
    print(f"Feature dimension: {X.shape[1]}")
    print(f"Cover images: {np.sum(y == 0)}, Stego images: {np.sum(y == 1)}")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    detector.train(X_train, y_train)
    
    # Evaluate
    detector.evaluate(X_test, y_test)
    
    # Save model
    detector.save_model("stego_detector_model.pkl")
    
    # Example: Predict on a single image
    print("\n" + "="*50)
    print("SINGLE IMAGE PREDICTION")
    print("="*50)
    test_img = "data/stego/example_stego.png"  # change to your image
    if os.path.exists(test_img):
        prediction, confidence = detector.predict(test_img)
        print(f"Image: {test_img}")
        print(f"Prediction: {prediction}")
        print(f"Confidence: {confidence:.4f}")