#!/usr/bin/env python3
"""
Audio Speech Detection using OpenAI API

This script analyzes audio files to determine if they contain speech or other audio content.
It uses OpenAI's speech-to-text API to transcribe audio and analyzes the results to classify
the content as speech or non-speech.
"""

import os
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import argparse
import logging

try:
    import openai
except ImportError:
    print("Error: openai package not found. Install with: pip install openai")
    sys.exit(1)

try:
    import librosa
    import soundfile as sf
except ImportError:
    print("Error: audio processing packages not found. Install with: pip install librosa soundfile")
    sys.exit(1)

class AudioSpeechDetector:
    """Detects speech in audio files using OpenAI's transcription API."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "whisper-1"):
        """Initialize the detector with OpenAI API key."""
        self.client = openai.OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))
        self.model = model
        self.supported_formats = {'.mp3', '.mp4', '.mpeg', '.mpga', '.m4a', '.wav', '.webm'}
        
        # Configure logging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)

    def is_supported_format(self, file_path: Path) -> bool:
        """Check if the audio file format is supported by OpenAI."""
        return file_path.suffix.lower() in self.supported_formats

    def preprocess_audio(self, file_path: Path) -> Optional[Path]:
        """Convert audio to supported format if needed."""
        if self.is_supported_format(file_path):
            return file_path
        
        # Convert to wav format
        try:
            audio, sr = librosa.load(file_path, sr=None)
            output_path = file_path.with_suffix('.wav')
            sf.write(output_path, audio, sr)
            self.logger.info(f"Converted {file_path} to {output_path}")
            return output_path
        except Exception as e:
            self.logger.error(f"Failed to convert {file_path}: {e}")
            return None

    def analyze_transcription(self, transcription: str) -> Dict[str, any]:
        """Analyze transcription to determine if it contains meaningful speech."""
        if not transcription or transcription.strip() == "":
            return {
                "has_speech": False,
                "confidence": 1.0,
                "reason": "No transcription produced"
            }
        
        # Clean transcription
        clean_text = transcription.strip().lower()
        
        # Check for common non-speech indicators
        non_speech_indicators = [
            "no audio",
            "silence",
            "[music]",
            "[noise]",
            "[inaudible]",
            "...",
            "♪",
            "♫",
        ]
        
        for indicator in non_speech_indicators:
            if indicator in clean_text:
                return {
                    "has_speech": False,
                    "confidence": 0.9,
                    "reason": f"Non-speech indicator found: {indicator}"
                }
        
        # Check transcription quality metrics
        word_count = len(clean_text.split())
        char_count = len(clean_text)
        
        # Very short transcriptions might be noise
        if word_count < 3 and char_count < 10:
            return {
                "has_speech": False,
                "confidence": 0.8,
                "reason": "Transcription too short to be meaningful speech"
            }
        
        # Check for repetitive characters (could indicate noise/music)
        unique_chars = len(set(clean_text.replace(" ", "")))
        if unique_chars < 3 and char_count > 10:
            return {
                "has_speech": False,
                "confidence": 0.7,
                "reason": "Transcription appears to be repetitive noise"
            }
        
        # If we get here, likely contains speech
        confidence = min(0.95, 0.5 + (word_count * 0.05))  # Higher confidence with more words
        
        return {
            "has_speech": True,
            "confidence": confidence,
            "reason": f"Meaningful transcription detected ({word_count} words)"
        }

    def detect_speech_in_file(self, file_path: Path) -> Dict[str, any]:
        """Detect speech in a single audio file."""
        self.logger.info(f"Analyzing {file_path}")
        
        result = {
            "file": str(file_path),
            "has_speech": False,
            "confidence": 0.0,
            "transcription": "",
            "error": None,
            "analysis": {}
        }
        
        try:
            # Preprocess audio if needed
            processed_path = self.preprocess_audio(file_path)
            if not processed_path:
                result["error"] = "Failed to preprocess audio file"
                return result
            
            # Check file size (OpenAI has a 25MB limit)
            file_size = processed_path.stat().st_size
            if file_size > 25 * 1024 * 1024:  # 25MB
                result["error"] = f"File too large ({file_size / 1024 / 1024:.1f}MB). OpenAI limit is 25MB"
                return result
            
            # Transcribe audio
            with open(processed_path, 'rb') as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model=self.model,
                    file=audio_file,
                    response_format="text"
                )
            
            result["transcription"] = transcript
            
            # Analyze transcription
            analysis = self.analyze_transcription(transcript)
            result.update(analysis)
            result["analysis"] = analysis
            
            # Clean up temporary converted file if it was created
            if processed_path != file_path and processed_path.exists():
                processed_path.unlink()
            
        except Exception as e:
            result["error"] = str(e)
            self.logger.error(f"Error processing {file_path}: {e}")
        
        return result

    def process_directory(self, directory: Path, recursive: bool = False) -> List[Dict[str, any]]:
        """Process all audio files in a directory."""
        results = []
        
        pattern = "**/*" if recursive else "*"
        for file_path in directory.glob(pattern):
            if file_path.is_file():
                # Check if it's likely an audio file by extension
                if file_path.suffix.lower() in {'.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.wma', '.mp4', '.avi', '.mov'}:
                    result = self.detect_speech_in_file(file_path)
                    results.append(result)
        
        return results

    def save_results(self, results: List[Dict[str, any]], output_file: Path):
        """Save analysis results to a JSON file."""
        summary = {
            "total_files": len(results),
            "speech_files": sum(1 for r in results if r["has_speech"]),
            "non_speech_files": sum(1 for r in results if not r["has_speech"]),
            "error_files": sum(1 for r in results if r["error"]),
            "results": results
        }
        
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        self.logger.info(f"Results saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Detect speech in audio files using OpenAI API")
    parser.add_argument("path", help="Audio file or directory path")
    parser.add_argument("--recursive", "-r", action="store_true", help="Process directories recursively")
    parser.add_argument("--output", "-o", help="Output JSON file path")
    parser.add_argument("--api-key", help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--model", default="whisper-1", help="OpenAI model to use (default: whisper-1)")
    
    args = parser.parse_args()
    
    # Check if API key is provided
    if not args.api_key and not os.getenv('OPENAI_API_KEY'):
        print("Error: OpenAI API key required. Set OPENAI_API_KEY env var or use --api-key")
        sys.exit(1)
    
    detector = AudioSpeechDetector(api_key=args.api_key, model=args.model)
    path = Path(args.path)
    
    if not path.exists():
        print(f"Error: Path {path} does not exist")
        sys.exit(1)
    
    # Process files
    if path.is_file():
        results = [detector.detect_speech_in_file(path)]
    elif path.is_dir():
        results = detector.process_directory(path, args.recursive)
    else:
        print(f"Error: {path} is not a valid file or directory")
        sys.exit(1)
    
    # Display results
    print("\n" + "="*50)
    print("SPEECH DETECTION RESULTS")
    print("="*50)
    
    speech_count = sum(1 for r in results if r["has_speech"])
    non_speech_count = sum(1 for r in results if not r["has_speech"] and not r["error"])
    error_count = sum(1 for r in results if r["error"])
    
    print(f"Total files processed: {len(results)}")
    print(f"Files with speech: {speech_count}")
    print(f"Files without speech: {non_speech_count}")
    print(f"Files with errors: {error_count}")
    print()
    
    for result in results:
        status = "ERROR" if result["error"] else ("SPEECH" if result["has_speech"] else "NON-SPEECH")
        confidence = f" ({result['confidence']:.2f})" if not result["error"] else ""
        print(f"{status}{confidence}: {result['file']}")
        
        if result["error"]:
            print(f"  Error: {result['error']}")
        elif result.get("analysis", {}).get("reason"):
            print(f"  Reason: {result['analysis']['reason']}")
        
        if result["transcription"] and len(result["transcription"]) > 100:
            print(f"  Transcription: {result['transcription'][:100]}...")
        elif result["transcription"]:
            print(f"  Transcription: {result['transcription']}")
        print()
    
    # Save results if output file specified
    if args.output:
        detector.save_results(results, Path(args.output))

if __name__ == "__main__":
    main()