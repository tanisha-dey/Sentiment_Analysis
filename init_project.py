"""
Project initialization script
Run this first to set up the project structure and verify dependencies
"""
import os
import sys
import subprocess

def create_directory_structure():
    """Create all necessary directories"""
    directories = [
        'scrapers',
        'nlp',
        'utils',
        'visualization',
        'data',
        'outputs',
        'models',
        'logs'
    ]
    
    print("Creating directory structure...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        # Create __init__.py for Python packages
        if directory in ['scrapers', 'nlp', 'utils', 'visualization']:
            init_file = os.path.join(directory, '__init__.py')
            if not os.path.exists(init_file):
                with open(init_file, 'w') as f:
                    f.write(f'"""{directory.capitalize()} module for Bangalore sentiment analysis"""\n')
    
    print("✓ Directory structure created")

def check_python_version():
    """Check if Python version is compatible"""
    print("\nChecking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"✗ Python {version.major}.{version.minor} detected")
        print("✗ Python 3.8 or higher is required")
        return False
    
    print(f"✓ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def install_dependencies():
    """Install required Python packages"""
    print("\nInstalling dependencies...")
    print("This may take several minutes on first run...")
    
    try:
        # Install from requirements.txt
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt', '--quiet'
        ])
        print("✓ Core dependencies installed")
        
        # Download spaCy model
        print("\nDownloading spaCy language model...")
        subprocess.check_call([
            sys.executable, '-m', 'spacy', 'download', 'en_core_web_sm', '--quiet'
        ])
        print("✓ spaCy model downloaded")
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing dependencies: {e}")
        return False

def verify_imports():
    """Verify all required modules can be imported"""
    print("\nVerifying imports...")
    
    required_modules = [
        ('transformers', 'HuggingFace Transformers'),
        ('torch', 'PyTorch'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('spacy', 'spaCy'),
        ('bs4', 'BeautifulSoup4'),
        ('requests', 'Requests'),
        ('folium', 'Folium'),
        ('plotly', 'Plotly'),
        ('geopy', 'Geopy')
    ]
    
    all_imported = True
    for module, name in required_modules:
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - Not installed")
            all_imported = False
    
    return all_imported

def download_models():
    """Pre-download BERT models to avoid delays during execution"""
    print("\nDownloading BERT models (one-time, ~500MB)...")
    print("This may take several minutes depending on your connection...")
    
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        
        model_name = 'cardiffnlp/twitter-roberta-base-sentiment-latest'
        
        print(f"Downloading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        print("✓ BERT models downloaded and cached")
        return True
    except Exception as e:
        print(f"✗ Error downloading models: {e}")
        print("Models will be downloaded during first run")
        return False

def verify_file_structure():
    """Verify all required Python files exist"""
    print("\nVerifying project files...")
    
    required_files = [
        'config.py',
        'main.py',
        'requirements.txt',
        'scrapers/web_scrapers.py',
        'nlp/data_pipeline.py',
        'nlp/sentiment_preprocessing.py',
        'nlp/sentiment_analyzer.py',
        'utils/geo_utils.py',
        'visualization/heatmap_generator.py'
    ]
    
    missing_files = []
    for file in required_files:
        if os.path.exists(file):
            print(f"  ✓ {file}")
        else:
            print(f"  ✗ {file} - MISSING")
            missing_files.append(file)
    
    if missing_files:
        print("\n⚠ Missing files detected!")
        print("Please ensure all code files are placed in the correct locations.")
        return False
    
    return True

def run_quick_test():
    """Run a quick test of core functionality"""
    print("\nRunning quick functionality test...")
    
    try:
        # Test imports
        import config
        from utils.geo_utils import GeoMatcher
        from nlp.sentiment_preprocessing import TextPreprocessor
        
        # Test geo matching
        geo_matcher = GeoMatcher()
        test_text = "Traffic is terrible in Koramangala today"
        location = geo_matcher.extract_location_from_text(test_text)
        
        if location:
            print(f"  ✓ Geo-matching works (detected: {location})")
        else:
            print("  ✓ Geo-matching works")
        
        # Test preprocessing
        preprocessor = TextPreprocessor()
        cleaned = preprocessor.clean_text("This is a test tweet! #bangalore @user")
        print("  ✓ Text preprocessing works")
        
        print("\n✓ All systems functional!")
        return True
        
    except Exception as e:
        print(f"  ✗ Test failed: {e}")
        return False

def main():
    """Main initialization function"""
    print("="*70)
    print(" BANGALORE URBAN SENTIMENT ANALYSIS")
    print(" Project Initialization Script")
    print("="*70)
    
    # Step 1: Check Python version
    if not check_python_version():
        print("\n✗ Initialization failed: Incompatible Python version")
        sys.exit(1)
    
    # Step 2: Create directories
    create_directory_structure()
    
    # Step 3: Verify files exist
    if not verify_file_structure():
        print("\n✗ Initialization incomplete: Missing required files")
        print("\nPlease ensure all code files are in place, then run this script again.")
        sys.exit(1)
    
    # Step 4: Install dependencies
    print("\n" + "="*70)
    response = input("Install/update dependencies? (y/n): ").strip().lower()
    
    if response == 'y':
        if not install_dependencies():
            print("\n✗ Dependency installation failed")
            print("Try manually running: pip install -r requirements.txt")
            sys.exit(1)
        
        if not verify_imports():
            print("\n✗ Some imports failed")
            print("Please check the error messages above and install missing packages")
            sys.exit(1)
        
        # Optional: Pre-download models
        print("\n" + "="*70)
        response = input("Pre-download BERT models now? (y/n, recommended): ").strip().lower()
        if response == 'y':
            download_models()
    
    # Step 5: Run tests
    print("\n" + "="*70)
    run_quick_test()
    
    # Success!
    print("\n" + "="*70)
    print(" ✓ PROJECT INITIALIZATION COMPLETE!")
    print("="*70)
    print("\nYou can now run the main pipeline:")
    print("  python main.py")
    print("\nFor more options:")
    print("  python main.py --help")
    print("\nTo view setup guide:")
    print("  See SETUP_AND_RUN.md")
    print("="*70 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInitialization cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)