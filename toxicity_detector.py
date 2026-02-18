"""
Toxicity Detection Module using 'unitary/toxic-bert' for multi-label classification.
"""
import os
import re
import torch
import numpy as np
from typing import Dict, List, Tuple
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Force CPU-only to avoid CUDA version mismatch on user machine
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

MODEL_NAME = "unitary/toxic-bert"

class ToxicityDetector:
    _instance = None
    _model = None
    _tokenizer = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ToxicityDetector, cls).__new__(cls)
        return cls._instance

    def load_model(self):
        """Load the model and tokenizer."""
        if self._model is None:
            try:
                print(f"Loading model: {MODEL_NAME}...")
                self._tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                self._model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
                self._model.eval()  # Set to evaluation mode
                print("[SUCCESS] Model loaded successfully!")
            except Exception as e:
                print(f"[ERROR] Error loading model: {e}")
                raise e

    def predict_toxicity(self, text: str) -> Dict[str, float]:
        """
        Predict toxicity scores for multiple labels.
        Returns a dictionary of labels and their probabilities.
        """
        self.load_model()
        
        inputs = self._tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512, 
            padding=True
        )
        
        with torch.no_grad():
            outputs = self._model(**inputs)
        
        # Apply sigmoid for multi-label classification
        probabilities = torch.sigmoid(outputs.logits).squeeze().tolist()
        
        # Ensure probabilities is a list even if scalar (single label model)
        if isinstance(probabilities, float):
            probabilities = [probabilities]
            
        labels = self._model.config.id2label
        scores = {}
        
        # Map probabilities to labels
        for idx, prob in enumerate(probabilities):
            label_name = labels.get(idx, f"label_{idx}")
            scores[label_name] = float(prob)
            
        return scores

    def highlight_toxic_words(self, text: str) -> List[Tuple[str, bool]]:
        """
        Identify potential toxic words for highlighting using a pattern-based approach.
        """
        # Basic list of toxic patterns
        toxic_patterns = [
            r"stupid", r"idiot", r"dumb", r"hate", r"kill", r"shut up",
            r"ugly", r"fat", r"bastard", r"fuck", r"suck", r"bad",
            r"terrible", r"horrible", r"worst", r"garbage", r"trash",
            r"useless", r"annoying", r"pathetic", r"disgusting",
            r"crap", r"shit", r"damn", r"bitch", r"fool", r"crazy",
            r"moron", r"weirdo", r"creep", r"liar", r"racist", r"bigot"
        ]
        
        words = text.split()
        highlights = []
        
        for word in words:
            # Simple clean for matching
            clean_word = re.sub(r'[^\w\s]', '', word).lower()
            is_toxic = any(re.search(pattern, clean_word) for pattern in toxic_patterns)
            highlights.append((word + " ", is_toxic))
            
        return highlights

# Global instance
detector = ToxicityDetector()

def analyze_comment(text: str) -> Dict:
    """
    Analyze a comment and return full details including granular scores.
    """
    scores = detector.predict_toxicity(text)
    
    # Calculate main toxicity score (max of all toxic categories or just 'toxic' label)
    # unitary/toxic-bert usually has a 'toxic' label which is the general indicator
    main_score = scores.get('toxic', 0.0)
    
    # Also considering severe_toxic for the main score if higher
    if 'severe_toxic' in scores:
        main_score = max(main_score, scores['severe_toxic'])
        
    # Determine prediction class
    is_toxic = main_score > 0.5
    
    # Get toxic words for UI usage
    highlights = detector.highlight_toxic_words(text)
    toxic_words = [w.strip() for w, t in highlights if t]
    
    return {
        'text': text,
        'toxicity_score': main_score,
        'label_scores': scores,  # All granular scores
        'is_toxic': is_toxic,
        'highlights': highlights,
        'toxic_words': toxic_words
    }
