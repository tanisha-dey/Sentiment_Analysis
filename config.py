"""
Configuration file for Bangalore Policy-Focused Sentiment Analysis
"""

# Bangalore Geographic Boundaries
BANGALORE_BOUNDS = {
    'lat_min': 12.8340,
    'lat_max': 13.1400,
    'lon_min': 77.4600,
    'lon_max': 77.7840
}

BANGALORE_CENTER = {
    'lat': 12.9716,
    'lon': 77.5946
}

# Key Bangalore neighborhoods and their approximate coordinates
BANGALORE_ZONES = {
    'Koramangala': {'lat': 12.9352, 'lon': 77.6245},
    'Indiranagar': {'lat': 12.9784, 'lon': 77.6408},
    'Whitefield': {'lat': 12.9698, 'lon': 77.7499},
    'Electronic City': {'lat': 12.8458, 'lon': 77.6603},
    'Jayanagar': {'lat': 12.9250, 'lon': 77.5838},
    'Malleshwaram': {'lat': 13.0007, 'lon': 77.5704},
    'BTM Layout': {'lat': 12.9166, 'lon': 77.6101},
    'HSR Layout': {'lat': 12.9082, 'lon': 77.6476},
    'MG Road': {'lat': 12.9750, 'lon': 77.6061},
    'Marathahalli': {'lat': 12.9591, 'lon': 77.7011},
    'Banashankari': {'lat': 12.9250, 'lon': 77.5483},
    'Yelahanka': {'lat': 13.1007, 'lon': 77.5963},
    'Hebbal': {'lat': 13.0358, 'lon': 77.5970},
    'JP Nagar': {'lat': 12.9077, 'lon': 77.5854},
    'Bellandur': {'lat': 12.9259, 'lon': 77.6765},
    'Silk Board': {'lat': 12.9180, 'lon': 77.6227},
    'Outer Ring Road': {'lat': 12.9350, 'lon': 77.6861},
    'Yeshwanthpur': {'lat': 13.0280, 'lon': 77.5467},
    'KR Puram': {'lat': 13.0143, 'lon': 77.6964},
    'Sarjapur': {'lat': 12.8918, 'lon': 77.7366}
}

# POLICY-FOCUSED KEYWORDS (Infrastructure, Water, Urban Planning)
POLICY_KEYWORDS = {
    'infrastructure': [
        'BBMP', 'Bruhat Bengaluru Mahanagara Palike',
        'Brand Bengaluru', 'Peripheral Ring Road', 'PRR',
        'Metro Phase', 'Metro Extension', 'BMRCL',
        'Flyover', 'Underpass', 'Road widening',
        'Property Tax', 'Infrastructure development',
        'Silk Board junction', 'ORR', 'Outer Ring Road'
    ],
    'water': [
        'BWSSB', 'Bangalore Water Supply', 'Cauvery water',
        'Water crisis', 'Borewells', 'Water tanker',
        'Lake restoration', 'Bellandur lake', 'Varthur lake',
        'Rainwater harvesting', 'Water shortage',
        'Groundwater depletion'
    ],
    'urban_planning': [
        'Revised Master Plan', 'RMP 2031', 'BDA',
        'Bangalore Development Authority', 'Zoning',
        'Green space', 'Park development', 'Tree felling',
        'Construction permits', 'Building violations',
        'Smart city', 'Sustainable development',
        'Public transport', 'Pedestrian infrastructure'
    ]
}

# Reddit Search Queries (Policy-Specific)
REDDIT_POLICY_QUERIES = [
    'BBMP',
    'BWSSB',
    'Brand Bengaluru',
    'Peripheral Ring Road',
    'Property Tax Bangalore',
    'Metro Phase Bangalore',
    'Water crisis Bangalore',
    'Lake restoration Bangalore',
    'Infrastructure Bangalore',
    'Urban planning Bangalore',
    'Flyover Bangalore',
    'Road widening Bangalore'
]

# Local News Facebook Pages (for comment scraping)
LOCAL_NEWS_PAGES = [
    'Deccan Herald Bengaluru',
    'The Hindu Bengaluru',
    'Public TV Kannada',
    'Bangalore Mirror',
    'Times of India Bengaluru'
]

# YouTube Channels (for comment sentiment)
LOCAL_NEWS_YOUTUBE = [
    'Deccan Herald',
    'Public TV Kannada',
    'TV9 Kannada',
    'Suvarna News'
]

# Bluesky/Mastodon Hashtags
ALTERNATIVE_SOCIAL_TAGS = [
    '#BengaluruCivic',
    '#SaveBangalore',
    '#NammaBengaluru',
    '#BangaloreInfra',
    '#BangaloreWater'
]

# IISc UVH-26 Dataset
IISC_DATASET = {
    'name': 'UVH-26',
    'source': 'AIM-IISc',
    'url': 'AIM-IISc/UVH-26',  # Hugging Face dataset ID
    'description': '26,000+ infrastructure images'
}

# NLP Model Settings
SENTIMENT_MODEL = 'cardiffnlp/twitter-roberta-base-sentiment-latest'

# Data collection settings
MAX_POSTS_PER_QUERY = 200
DATA_REFRESH_HOURS = 6

# Output directories
DATA_DIR = 'data'
IMAGES_DIR = 'data/images'
MODELS_DIR = 'models'
OUTPUTS_DIR = 'outputs'
LOGS_DIR = 'logs'