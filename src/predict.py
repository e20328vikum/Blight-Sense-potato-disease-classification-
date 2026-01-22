"""
Prediction module for potato disease classification.
This script loads a trained model and makes predictions on new images.
"""

import os
import argparse
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import json


class PotatoDiseasePredictor:
    """
    A class for loading trained models and making predictions on potato leaf images.
    """
    
    def __init__(self, model_path, class_labels=None):
        """
        Initialize the predictor with a trained model.
        
        Args:
            model_path (str): Path to the trained model (.h5 file)
            class_labels (list): List of class names in order
        """
        self.model = load_model(model_path)
        
        if class_labels is None:
            self.class_labels = ['Severe', 'Not severe', 'Healthy', 'Cannot contro']
        else:
            self.class_labels = class_labels
    
    def preprocess_image(self, img_path, target_size=(224, 224)):
        """
        Preprocess an image for prediction.
        
        Args:
            img_path (str): Path to the image file
            target_size (tuple): Target size for resizing (height, width)
            
        Returns:
            numpy.ndarray: Preprocessed image ready for prediction
        """
        # Load image
        img = image.load_img(img_path, target_size=target_size)
        
        # Convert to array
        img_array = image.img_to_array(img)
        
        # Normalize pixel values to [0, 1]
        img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def segment_plant(self, img_path):
        """
        Optional: Apply plant segmentation before prediction.
        
        Args:
            img_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Segmented image
        """
        # Read image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Convert to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        # Define green color range
        lower_green = np.array([20, 30, 30])
        upper_green = np.array([100, 255, 255])
        
        # Create mask
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Edge detection
        edges = cv2.Canny(img, 80, 150)
        mask = cv2.bitwise_or(mask, edges)
        
        # Morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Apply mask
        result = cv2.bitwise_and(img, img, mask=mask)
        
        return result
    
    def predict(self, img_path, use_segmentation=False):
        """
        Make a prediction on a single image.
        
        Args:
            img_path (str): Path to the image file
            use_segmentation (bool): Whether to apply segmentation preprocessing
            
        Returns:
            dict: Prediction results containing class, confidence, and probabilities
        """
        # Optional segmentation
        if use_segmentation:
            segmented = self.segment_plant(img_path)
            # Save temporarily and load
            temp_path = 'temp_segmented.jpg'
            cv2.imwrite(temp_path, cv2.cvtColor(segmented, cv2.COLOR_RGB2BGR))
            img_array = self.preprocess_image(temp_path)
            os.remove(temp_path)
        else:
            img_array = self.preprocess_image(img_path)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        
        # Get predicted class
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = self.class_labels[predicted_class_idx]
        confidence = predictions[0][predicted_class_idx]
        
        # Create probability dictionary
        probabilities = {
            self.class_labels[i]: float(predictions[0][i])
            for i in range(len(self.class_labels))
        }
        
        return {
            'class': predicted_class,
            'confidence': float(confidence),
            'probabilities': probabilities,
            'predictions_array': predictions[0].tolist()
        }
    
    def predict_batch(self, image_folder, use_segmentation=False):
        """
        Make predictions on multiple images in a folder.
        
        Args:
            image_folder (str): Path to folder containing images
            use_segmentation (bool): Whether to apply segmentation preprocessing
            
        Returns:
            list: List of prediction results for each image
        """
        results = []
        
        # Get all image files
        valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [
            f for f in os.listdir(image_folder)
            if os.path.splitext(f)[1].lower() in valid_extensions
        ]
        
        for img_file in image_files:
            img_path = os.path.join(image_folder, img_file)
            
            try:
                prediction = self.predict(img_path, use_segmentation)
                prediction['filename'] = img_file
                results.append(prediction)
                
                print(f"{img_file}: {prediction['class']} ({prediction['confidence']:.2%})")
                
            except Exception as e:
                print(f"Error processing {img_file}: {str(e)}")
                continue
        
        return results


def main():
    """
    Command-line interface for making predictions.
    """
    parser = argparse.ArgumentParser(
        description='Make predictions on potato leaf images'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Path to trained model (.h5 file)'
    )
    parser.add_argument(
        '--image_path',
        type=str,
        help='Path to single image file'
    )
    parser.add_argument(
        '--image_folder',
        type=str,
        help='Path to folder containing multiple images'
    )
    parser.add_argument(
        '--use_segmentation',
        action='store_true',
        help='Apply plant segmentation preprocessing'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Path to save results as JSON file'
    )
    parser.add_argument(
        '--class_labels',
        type=str,
        nargs='+',
        help='List of class labels in order'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.image_path and not args.image_folder:
        parser.error("Either --image_path or --image_folder must be provided")
    
    # Initialize predictor
    predictor = PotatoDiseasePredictor(
        model_path=args.model_path,
        class_labels=args.class_labels
    )
    
    # Make predictions
    if args.image_path:
        # Single image prediction
        print(f"Processing single image: {args.image_path}")
        result = predictor.predict(args.image_path, args.use_segmentation)
        
        print(f"\nPrediction Results:")
        print(f"  Class: {result['class']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"\nAll Probabilities:")
        for class_name, prob in result['probabilities'].items():
            print(f"  {class_name}: {prob:.2%}")
        
        results = [result]
        
    else:
        # Batch prediction
        print(f"Processing images in folder: {args.image_folder}")
        results = predictor.predict_batch(args.image_folder, args.use_segmentation)
        
        print(f"\nProcessed {len(results)} images")
    
    # Save results if output path provided
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()


# Example usage:
"""
# Single image prediction
python src/predict.py --model_path models/potato_disease_model.h5 --image_path test.jpg

# Batch prediction
python src/predict.py --model_path models/potato_disease_model.h5 --image_folder data/test/

# With segmentation
python src/predict.py --model_path models/potato_disease_model.h5 --image_path test.jpg --use_segmentation

# Save results to JSON
python src/predict.py --model_path models/potato_disease_model.h5 --image_folder data/test/ --output results.json

# Custom class labels
python src/predict.py --model_path models/potato_disease_model.h5 --image_path test.jpg --class_labels Early_Blight Late_Blight Healthy Bacterial_Spot
"""