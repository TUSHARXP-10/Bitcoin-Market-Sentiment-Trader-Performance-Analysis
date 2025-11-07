import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import logging

# Plotly imports with error handling
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  Plotly import warning: {e}")
    print("📊 Some interactive visualizations may not be available")
    PLOTLY_AVAILABLE = False
    px = None
    go = None
    make_subplots = None

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for better visualizations
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('seaborn-darkgrid')  # Fallback for older versions
sns.set_palette("husl")

# Configure pandas display options
try:
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.float_format', '{:.4f}'.format)
    logger.info("Pandas display options configured successfully")
except Exception as e:
    logger.warning(f"Could not configure pandas display options: {e}")

# Verify all imports
required_libraries = ['pandas', 'numpy', 'matplotlib', 'seaborn']
if PLOTLY_AVAILABLE:
    required_libraries.append('plotly')

imported_successfully = []

for lib in required_libraries:
    try:
        __import__(lib)
        imported_successfully.append(lib)
    except ImportError as e:
        logger.error(f"Failed to import {lib}: {e}")

logger.info(f"Successfully imported {len(imported_successfully)}/{len(required_libraries)} required libraries")
if not PLOTLY_AVAILABLE:
    logger.warning("Plotly not available - interactive visualizations will use matplotlib fallback")
logger.info("Environment configured for Bitcoin Market Sentiment Analysis")
print("✅ All libraries imported successfully!")
print("🎯 Environment configured for Bitcoin Market Sentiment & Trader Performance Analysis")