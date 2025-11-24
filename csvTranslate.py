import os
import sys
import pandas as pd
import argparse
from pathlib import Path
import warnings
import time


import setCache # need to be included before transformers
from transformers import MarianTokenizer, MarianMTModel

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)


# Supported languages can be extended https://huggingface.co/Helsinki-NLP
SUPPORTED_LANGUAGES = ["de", "en", "es", "it", "ro"]

# Model cache and status
MODEL_CACHE = {}
MODEL_STATUS = {}
MISSING_MODELS = set()  # Track missing models to avoid repeated messages

def is_empty(value):
    """Check if value is empty or NaN."""
    return pd.isna(value) or str(value).strip() == ""

def load_model(language_pair, online_mode=False, silent=False):
    """Load translation model from cache or download if online mode is enabled."""
    if language_pair in MODEL_STATUS:
        if MODEL_STATUS[language_pair] == "not available":
            return None

    if language_pair in MODEL_CACHE:
        return MODEL_CACHE[language_pair]

    model_name = f"Helsinki-NLP/opus-mt-{language_pair}"
    mode_str = "online" if online_mode else "cache"
    
    # Only print loading message once per model and if not silent
    if not silent and language_pair not in MISSING_MODELS:
        print(f"Loading model from {mode_str}: {language_pair}")
    
    try:
        tokenizer = MarianTokenizer.from_pretrained(
            model_name,
            local_files_only=not online_mode
        )
        model = MarianMTModel.from_pretrained(
            model_name,
            local_files_only=not online_mode
        )
        MODEL_CACHE[language_pair] = (tokenizer, model)
        MODEL_STATUS[language_pair] = "loaded"
        if not silent:
            print(f"✓ Model {language_pair} loaded successfully.")
        return tokenizer, model
    except Exception as e:
        MODEL_STATUS[language_pair] = "not available"
        
        # Only print error message once per model and if not silent
        if not silent and language_pair not in MISSING_MODELS:
            print(f"✗ Model {language_pair} not found in cache.")
            MISSING_MODELS.add(language_pair)
        
        return None

def translate(text, source_lang, target_lang, online_mode=False):
    """Translate text from source language to target language."""
    language_pair = f"{source_lang}-{target_lang}"
    model_data = load_model(language_pair, online_mode, silent=True)
    
    if model_data is None:
        raise ValueError(f"No model available for {source_lang}→{target_lang}")
    
    tokenizer, model = model_data
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    translated = model.generate(**inputs)
    return tokenizer.decode(translated[0], skip_special_tokens=True)

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Translate CSV file with multiple language columns.'
    )
    parser.add_argument(
        'input_file',
        nargs='?',
        default='in.csv',
        help='Input CSV file (default: in.csv)'
    )
    parser.add_argument(
        '-o', '--online',
        action='store_true',
        help='Enable online mode to download/update models'
    )
    return parser.parse_args()

def validate_input_file(input_file):
    """Validate input file exists and has .csv extension."""
    if not Path(input_file).exists():
        print(f"Error: File '{input_file}' not found!")
        sys.exit(1)
    
    if not input_file.lower().endswith('.csv'):
        print(f"Error: File '{input_file}' does not have .csv extension!")
        sys.exit(1)
    
    return input_file

def get_output_file(input_file):
    """Generate output filename from input filename."""
    path = Path(input_file)
    output_name = path.stem + "_out.csv"
    return str(path.parent / output_name)

def print_progress(current, total, start_time=None, translations=0, failures=0):
    """Print detailed progress bar with statistics."""
    spinner = ['—', '\\', '|', '/']
    spin_char = spinner[current % 4]
    
    # Calculate elapsed time and ETA
    time_info = ""
    if start_time:
        elapsed = time.time() - start_time
        if current > 0:
            avg_time = elapsed / current
            remaining = avg_time * (total - current)
            
            # Format time nicely
            elapsed_str = f"{int(elapsed//60):>2}m {int(elapsed%60):>2}s" if elapsed >= 60 else f"{elapsed:>4.0f}s"
            remaining_str = f"{int(remaining//60):>2}m {int(remaining%60):>2}s" if remaining >= 60 else f"{remaining:>4.0f}s"
            
            time_info = f" | {elapsed_str} | ETA: {remaining_str}"
    
    # Fixed width for row numbers
    total_digits = len(str(total))
    
    # Build progress string
    progress_bar = f"\rRow: {current:>{total_digits}}/{total} {spin_char}{time_info}"
    
    # Add translation stats if provided
    if translations > 0 or failures > 0:
        progress_bar += f" | Trans: {translations:>4} | Fail: {failures:>2}"
    
    # Pad to clear old content
    progress_bar = progress_bar.ljust(100)
    
    sys.stdout.write(progress_bar)
    sys.stdout.flush()

def preload_models(language_columns, online_mode):
    """Preload all required models before starting translation."""
    print("\nPreloading models...")
    
    # Generate all required language pairs
    required_pairs = set()
    for source_lang in language_columns:
        for target_lang in language_columns:
            if source_lang != target_lang:
                required_pairs.add(f"{source_lang}-{target_lang}")
    
    # Load each model
    for pair in sorted(required_pairs):
        load_model(pair, online_mode, silent=False)
    
    print()  # Empty line after model loading

def main():
    """Main program execution."""
    # Parse command line arguments
    args = parse_arguments()
    
    # Set offline mode environment variables if not online
    if not args.online:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        print("Running in OFFLINE mode (use --online to download models)")
    else:
        print("Running in ONLINE mode (downloading/updating models)")
    
    # Validate and get file paths
    input_file = validate_input_file(args.input_file)
    output_file = get_output_file(input_file)
    
    print(f"Input file: {input_file}")
    print(f"Output file: {output_file}")
    
    # Load input file
    df = pd.read_csv(input_file, sep=";")
    total_rows = len(df)
    
    # Detect language columns and set as object type
    language_columns = [col for col in df.columns if col in SUPPORTED_LANGUAGES]
    
    if not language_columns:
        print(f"Warning: No supported language columns found in file!")
        print(f"Supported languages: {', '.join(SUPPORTED_LANGUAGES)}")
        sys.exit(1)
    
    print(f"Found language columns: {', '.join(language_columns)}")
    print(f"Total rows to process: {total_rows}")
    
    for col in language_columns:
        df[col] = df[col].astype('object')
    
    # Preload all models before starting
    preload_models(language_columns, args.online)
    
    # Perform translations with progress tracking
    total_translations = 0
    failed_translations = 0
    start_time = time.time()
    
    for i, row in df.iterrows():
        # Update progress every 10 rows or on first/last row
        if i % 10 == 0 or i == 0 or i == total_rows - 1:
            print_progress(i + 1, total_rows, start_time, total_translations, failed_translations)
        
        for source_lang in language_columns:
            source_text = row[source_lang]
            if is_empty(source_text):
                continue
            
            for target_lang in language_columns:
                if source_lang == target_lang:
                    continue
                
                target_text = row[target_lang]
                if is_empty(target_text):
                    try:
                        df.at[i, target_lang] = translate(
                            source_text, 
                            source_lang, 
                            target_lang,
                            args.online
                        )
                        total_translations += 1
                    except Exception:
                        # Silently increment failure counter
                        failed_translations += 1
    
    # Final progress update
    print_progress(total_rows, total_rows, start_time, total_translations, failed_translations)
    print()  # New line after progress bar
    
    # Save result
    df.to_csv(output_file, sep=";", index=False)
    
    # Print summary
    elapsed_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Translation complete!")
    print(f"Total rows processed: {total_rows}")
    print(f"Total translations: {total_translations}")
    print(f"Failed translations: {failed_translations}")
    
    # Show missing models if any
    if MISSING_MODELS:
        print(f"\nMissing models:")
        for model in sorted(MISSING_MODELS):
            print(f"  - {model}")
        print(f"\nTip: Use --online to download missing models:")
        print(f"     python {os.path.basename(__file__)} {input_file} --online")
    
    print(f"\nTotal time: {elapsed_time:.1f}s ({elapsed_time/60:.1f} minutes)")
    if total_rows > 0:
        print(f"Average time per row: {elapsed_time/total_rows:.2f}s")
    print(f"Output saved as '{output_file}'")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
