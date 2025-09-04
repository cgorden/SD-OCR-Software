"""
Metal Sheet OCR Processing Script
This script processes images of metal sheets, extracts text using OCR,
cleans the data, and saves results to CSV.
"""

import cv2
import pytesseract
import os
import re
import pandas as pd
from datetime import datetime
from collections import Counter
import shutil
from PIL import Image
import numpy as np

# CONFIGURATION SECTION - Adjust these paths for your system
# For Windows, uncomment and adjust the line below:
pytesseract.pytesseract.tesseract_cmd = r'C:\Users\cggor\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'

# For Mac/Linux, Tesseract should be found automatically if installed correctly

class MetalSheetOCR:
    """Main class for processing metal sheet images"""
    
    def __init__(self, input_folder, output_folder, csv_folder):
        """
        Initialize the OCR processor with folder paths
        
        Args:
            input_folder: Where to read images from
            output_folder: Where to save processed images
            csv_folder: Where to save CSV files
        """
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.csv_folder = csv_folder
        
        # Create output folders if they don't exist
        os.makedirs(output_folder, exist_ok=True)
        os.makedirs(csv_folder, exist_ok=True)
        
        # Store all extracted text for analysis
        self.all_extracted_text = []
        
        # Common alloy specifications (you can expand this list)
        self.known_alloys = [
            "304", "316", "316L", "304L", "430", "410",  # Stainless steel
            "A36", "A572", "A588",  # Carbon steel
            "6061", "7075", "5052", "3003",  # Aluminum
            "C360", "C110", "C260",  # Copper/Brass
            "INCONEL625", "INCONEL718", "HASTELLOY"  # Superalloys
        ]
    
    def preprocess_image(self, image_path):
        """
        Prepare image for better OCR results
        This is like cleaning your glasses before reading - it makes everything clearer
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Processed image ready for OCR
        """
        print(f"  → Preprocessing {os.path.basename(image_path)}...")
        
        # Read the image
        img = cv2.imread(image_path)
        
        if img is None:
            print(f"  ⚠ Warning: Could not read image {image_path}")
            return None
        
        # Convert to grayscale (OCR works better on black and white)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply slight blur to reduce noise (like smoothing out wrinkles)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Increase contrast using CLAHE (makes text stand out more)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(blurred)
        
        # Apply threshold to make image pure black and white
        # This helps separate text from background
        _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Remove small noise spots
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    def clean_text(self, text):
        """
        Clean and standardize extracted text
        This fixes common OCR mistakes and standardizes format
        
        Args:
            text: Raw text from OCR
            
        Returns:
            Cleaned, uppercase text
        """
        if not text:
            return ""
        
        # Convert to uppercase
        text = text.upper()
        
        # Common OCR mistakes - replace zeros with O in likely text positions
        # But keep numbers that look like alloy grades (304, 316, etc.)
        
        # First, protect known patterns that should keep their numbers
        protected_patterns = []
        
        # Find and temporarily replace alloy-like patterns
        alloy_pattern = r'\b[A-Z]*\d{3,4}[A-Z]*\b'
        for match in re.finditer(alloy_pattern, text):
            protected_patterns.append(match.group())
            text = text.replace(match.group(), f"PROTECTED_{len(protected_patterns)-1}")
        
        # Now fix common OCR errors in the remaining text
        # Replace 0 with O in words that aren't pure numbers
        words = text.split()
        fixed_words = []
        for word in words:
            if not word.startswith("PROTECTED_"):
                # If it's not a protected pattern and contains both letters and 0
                if re.search(r'[A-Z]', word) and '0' in word:
                    word = word.replace('0', 'O')
                # Fix common confusion: 1/I, 5/S in mixed contexts
                if re.search(r'[A-Z]', word):
                    if '1' in word and not re.match(r'^\d+$', word):
                        word = word.replace('1', 'I')
            fixed_words.append(word)
        
        text = ' '.join(fixed_words)
        
        # Restore protected patterns
        for i, pattern in enumerate(protected_patterns):
            text = text.replace(f"PROTECTED_{i}", pattern)
        
        # Remove special characters but keep spaces, letters, numbers, and hyphens
        text = re.sub(r'[^A-Z0-9\s\-]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def extract_text(self, image_path):
        """
        Extract text from an image using OCR
        
        Args:
            image_path: Path to the image
            
        Returns:
            Dictionary with extracted text and metadata
        """
        print(f"\n📷 Processing image: {os.path.basename(image_path)}")
        
        # Preprocess the image
        processed_img = self.preprocess_image(image_path)
        
        if processed_img is None:
            return None
        
        # Run OCR on the processed image
        # PSM 6 assumes a uniform block of text
        custom_config = r'--oem 3 --psm 6'
        
        try:
            raw_text = pytesseract.image_to_string(processed_img, config=custom_config)
            print(f"  → Raw OCR output: {raw_text[:100]}...")  # Show first 100 chars
        except Exception as e:
            print(f"  ⚠ OCR failed: {str(e)}")
            return None
        
        # Clean the extracted text
        cleaned_text = self.clean_text(raw_text)
        print(f"  → Cleaned text: {cleaned_text[:100]}...")
        
        # Try to identify alloy specification
        found_alloys = []
        for alloy in self.known_alloys:
            if alloy in cleaned_text:
                found_alloys.append(alloy)
        
        # Extract potential heat/lot numbers (typically 5-10 character alphanumeric codes)
        heat_lot_pattern = r'\b[A-Z0-9]{5,10}\b'
        potential_heat_lots = re.findall(heat_lot_pattern, cleaned_text)
        
        result = {
            'filename': os.path.basename(image_path),
            'raw_text': raw_text,
            'cleaned_text': cleaned_text,
            'found_alloys': found_alloys,
            'potential_heat_lots': potential_heat_lots,
            'text_length': len(cleaned_text),
            'processing_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Store for later analysis
        self.all_extracted_text.append(cleaned_text)
        
        return result
    
    def find_most_common_text(self):
        """
        Analyze all extracted text to find the most common patterns
        This helps identify the most likely correct reading
        """
        if not self.all_extracted_text:
            return ""
        
        # Split all text into words and count frequency
        all_words = []
        for text in self.all_extracted_text:
            all_words.extend(text.split())
        
        # Count occurrences
        word_counts = Counter(all_words)
        
        # Filter out very short words (likely noise)
        significant_words = {word: count for word, count in word_counts.items() 
                           if len(word) >= 3}
        
        if significant_words:
            # Get the most common significant words
            most_common = sorted(significant_words.items(), key=lambda x: x[1], reverse=True)
            return ' '.join([word for word, _ in most_common[:5]])  # Top 5 most common
        
        return ""
    
    def process_all_images(self):
        """
        Main processing function - handles all images in the input folder
        """
        print("="*60)
        print("🚀 STARTING METAL SHEET OCR PROCESSING")
        print("="*60)
        
        # Get list of image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        image_files = []
        
        for file in os.listdir(self.input_folder):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(file)
        
        if not image_files:
            print("⚠ No image files found in input folder!")
            return
        
        print(f"Found {len(image_files)} images to process\n")
        
        # Process each image
        results = []
        for i, image_file in enumerate(image_files, 1):
            image_path = os.path.join(self.input_folder, image_file)
            
            # Extract text
            result = self.extract_text(image_path)
            
            if result:
                # Copy and rename the image
                new_name = f"Sheet_{i}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                output_path = os.path.join(self.output_folder, new_name)
                
                # Copy the original image (not the processed one) to output
                shutil.copy2(image_path, output_path)
                print(f"  ✓ Saved as: {new_name}")
                
                result['new_filename'] = new_name
                result['sheet_number'] = i
                results.append(result)
        
        # Find most common text patterns
        most_common = self.find_most_common_text()
        print(f"\n📊 Most common text patterns found: {most_common}")
        
        # Save results to CSV
        if results:
            self.save_to_csv(results, most_common)
        
        print("\n" + "="*60)
        print("✅ PROCESSING COMPLETE!")
        print(f"  • Processed: {len(results)} images")
        print(f"  • Output folder: {self.output_folder}")
        print(f"  • CSV saved in: {self.csv_folder}")
        print("="*60)
    
    def save_to_csv(self, results, most_common_text):
        """
        Save processing results to a CSV file
        
        Args:
            results: List of processing results
            most_common_text: Most frequently found text patterns
        """
        csv_filename = f"ocr_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        csv_path = os.path.join(self.csv_folder, csv_filename)
        
        # Prepare data for CSV
        csv_data = []
        for result in results:
            csv_data.append({
                'Sheet_Number': result['sheet_number'],
                'Original_Filename': result['filename'],
                'New_Filename': result['new_filename'],
                'Detected_Alloys': ', '.join(result['found_alloys']) if result['found_alloys'] else 'None',
                'Potential_Heat_Lots': ', '.join(result['potential_heat_lots'][:3]) if result['potential_heat_lots'] else 'None',
                'Text_Preview': result['cleaned_text'][:100],  # First 100 chars
                'Full_Text_Length': result['text_length'],
                'Most_Common_Pattern': most_common_text,
                'Processing_Time': result['processing_time']
            })
        
        # Create DataFrame and save to CSV
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_path, index=False)
        print(f"\n📁 CSV file saved: {csv_filename}")
        
        # Also display a summary
        print("\n📋 Summary of Results:")
        print(df[['Sheet_Number', 'New_Filename', 'Detected_Alloys', 'Potential_Heat_Lots']].to_string())


# MAIN EXECUTION
if __name__ == "__main__":
    """
    This is where the script starts running
    Adjust these paths to match your folder structure
    """
    
    # Define folder paths - ADJUST THESE TO MATCH YOUR SETUP
    INPUT_FOLDER = "input_images"    # Where your test images are
    OUTPUT_FOLDER = "output_images"  # Where to save renamed images
    CSV_FOLDER = "data"              # Where to save CSV files
    
    # Create the OCR processor
    processor = MetalSheetOCR(INPUT_FOLDER, OUTPUT_FOLDER, CSV_FOLDER)
    
    # Run the processing
    try:
        processor.process_all_images()
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        print("Please check your setup and try again.")
        import traceback
        traceback.print_exc()