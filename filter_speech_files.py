#!/usr/bin/env python3
"""
Speech File Filter

This script analyzes JSON output from audio_speech_detector and filters
speech files based on a minimum confidence threshold.
"""

import json
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Any


def load_results(json_file: Path) -> Dict[str, Any]:
    """Load analysis results from JSON file."""
    with open(json_file, 'r') as f:
        return json.load(f)


def filter_speech_files(results: Dict[str, Any], min_confidence: float) -> List[Dict[str, Any]]:
    """Filter speech files by minimum confidence threshold."""
    speech_files = []
    
    for result in results.get("results", []):
        if (result.get("has_speech", False) and 
            result.get("confidence", 0) >= min_confidence and 
            not result.get("error")):
            speech_files.append(result)
    
    return speech_files


def print_results(speech_files: List[Dict[str, Any]], min_confidence: float):
    """Print filtered results to stdout."""
    print(f"Speech files with confidence >= {min_confidence}:")
    print("-" * 50)
    
    if not speech_files:
        print("No files meet the confidence threshold.")
        return
    
    for result in speech_files:
        confidence = result.get("confidence", 0)
        file_path = result.get("file", "")
        transcription = result.get("transcription", "").strip()
        
        print(f"File: {file_path}")
        print(f"Confidence: {confidence:.3f}")
        if transcription:
            # Limit transcription display to 100 characters
            display_text = transcription[:100] + "..." if len(transcription) > 100 else transcription
            print(f"Transcription: {display_text}")
        print()


def save_filtered_results(speech_files: List[Dict[str, Any]], output_file: Path, min_confidence: float, list_only: bool = False):
    """Save filtered results to file."""
    if list_only:
        # Save only file paths, one per line
        with open(output_file, 'w') as f:
            for result in speech_files:
                f.write(result.get("file", "") + "\n")
    else:
        # Save full JSON data
        filtered_data = {
            "filter_criteria": {
                "min_confidence": min_confidence
            },
            "total_matching_files": len(speech_files),
            "speech_files": speech_files
        }
        
        with open(output_file, 'w') as f:
            json.dump(filtered_data, f, indent=2)
    
    print(f"Filtered results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Filter speech files by confidence threshold from audio_speech_detector JSON output"
    )
    parser.add_argument(
        "json_file", 
        help="JSON file created by audio_speech_detector"
    )
    parser.add_argument(
        "--threshold", "-t", 
        type=float, 
        default=0.8,
        help="Minimum confidence threshold (default: 0.8)"
    )
    parser.add_argument(
        "--output", "-o", 
        help="Save filtered results to JSON file"
    )
    parser.add_argument(
        "--list-only", "-l",
        action="store_true",
        help="Only output file paths, one per line"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    json_file = Path(args.json_file)
    if not json_file.exists():
        print(f"Error: JSON file {json_file} does not exist")
        sys.exit(1)
    
    if not (0.0 <= args.threshold <= 1.0):
        print("Error: Threshold must be between 0.0 and 1.0")
        sys.exit(1)
    
    try:
        # Load and filter results
        results = load_results(json_file)
        speech_files = filter_speech_files(results, args.threshold)
        
        if args.list_only:
            # Just output file paths
            for result in speech_files:
                print(result.get("file", ""))
        else:
            # Print detailed results
            print_results(speech_files, args.threshold)
        
        # Save filtered results if requested
        if args.output:
            save_filtered_results(speech_files, Path(args.output), args.threshold, args.list_only)
        
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON file - {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()