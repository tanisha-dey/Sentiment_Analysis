"""
Geographic utility functions for Bangalore sentiment analysis
"""
import re
from typing import Tuple, Optional, Dict
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import config

class GeoMatcher:
    def __init__(self):
        self.geolocator = Nominatim(user_agent="bangalore_sentiment_analyzer")
        self.bangalore_zones = config.BANGALORE_ZONES
        self.bangalore_bounds = config.BANGALORE_BOUNDS
        
    def is_in_bangalore(self, lat: float, lon: float) -> bool:
        """Check if coordinates are within Bangalore bounds"""
        return (self.bangalore_bounds['lat_min'] <= lat <= self.bangalore_bounds['lat_max'] and
                self.bangalore_bounds['lon_min'] <= lon <= self.bangalore_bounds['lon_max'])
    
    def extract_location_from_text(self, text: str) -> Optional[str]:
        """Extract Bangalore location mentions from text"""
        text_lower = text.lower()
        
        # Check for exact zone matches
        for zone in self.bangalore_zones.keys():
            if zone.lower() in text_lower:
                return zone
        
        # Common Bangalore location patterns
        bangalore_patterns = [
            r'\b(koramangala|indiranagar|whitefield|electronic city|jayanagar)\b',
            r'\b(malleshwaram|btm|hsr|mg road|marathahalli|banashankari)\b',
            r'\b(yelahanka|hebbal|jp nagar|bellandur|sarjapur)\b',
            r'\b(silk board|tin factory|kr puram|majestic|yeshwanthpur)\b'
        ]
        
        for pattern in bangalore_patterns:
            match = re.search(pattern, text_lower)
            if match:
                location = match.group(1)
                # Map to standard zone names
                for zone in self.bangalore_zones.keys():
                    if location in zone.lower():
                        return zone
                return location.title()
        
        return None
    
    def get_coordinates_for_location(self, location: str) -> Optional[Tuple[float, float]]:
        """Get coordinates for a Bangalore location"""
        # First check our predefined zones
        if location in self.bangalore_zones:
            zone = self.bangalore_zones[location]
            return (zone['lat'], zone['lon'])
        
        # Try geocoding with Bangalore context
        try:
            full_address = f"{location}, Bangalore, Karnataka, India"
            result = self.geolocator.geocode(full_address, timeout=10)
            
            if result:
                lat, lon = result.latitude, result.longitude
                if self.is_in_bangalore(lat, lon):
                    return (lat, lon)
        except Exception as e:
            print(f"Geocoding error for {location}: {e}")
        
        return None
    
    def find_nearest_zone(self, lat: float, lon: float) -> Tuple[str, float]:
        """Find the nearest predefined zone to given coordinates"""
        min_distance = float('inf')
        nearest_zone = None
        
        point = (lat, lon)
        for zone_name, zone_coords in self.bangalore_zones.items():
            zone_point = (zone_coords['lat'], zone_coords['lon'])
            distance = geodesic(point, zone_point).kilometers
            
            if distance < min_distance:
                min_distance = distance
                nearest_zone = zone_name
        
        return nearest_zone, min_distance
    
    def assign_coordinates(self, text: str, metadata: Dict = None) -> Optional[Tuple[float, float, str]]:
        """
        Assign coordinates to a text post
        Returns: (lat, lon, location_name) or None
        """
        # Try to extract location from text
        location = self.extract_location_from_text(text)
        
        if location:
            coords = self.get_coordinates_for_location(location)
            if coords:
                return (coords[0], coords[1], location)
        
        # If no location found in text, check metadata
        if metadata:
            if 'location' in metadata and metadata['location']:
                coords = self.get_coordinates_for_location(metadata['location'])
                if coords:
                    return (coords[0], coords[1], metadata['location'])
        
        # Default: assign to Bangalore center with low confidence
        return None