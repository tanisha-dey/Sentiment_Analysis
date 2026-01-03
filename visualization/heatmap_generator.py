"""
Generate geo-tagged sentiment heatmaps for Bangalore
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap, MarkerCluster
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import config

class SentimentHeatmapGenerator:
    """
    Generate interactive sentiment heatmaps for Bangalore
    """
    
    def __init__(self):
        self.bangalore_center = [
            config.BANGALORE_CENTER['lat'],
            config.BANGALORE_CENTER['lon']
        ]
        
        # Create output directory
        os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    
    def prepare_heatmap_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare data for heatmap generation
        """
        # Calculate sentiment score (-1 to 1)
        df['sentiment_score'] = df.apply(
            lambda row: self._calculate_sentiment_score(
                row['sentiment_normalized'],
                row['sentiment_confidence']
            ),
            axis=1
        )
        
        # Aggregate by location
        location_sentiment = df.groupby(['location', 'latitude', 'longitude']).agg({
            'sentiment_score': 'mean',
            'sentiment_confidence': 'mean',
            'id': 'count'
        }).reset_index()
        
        location_sentiment.rename(columns={'id': 'post_count'}, inplace=True)
        
        return location_sentiment
    
    def _calculate_sentiment_score(self, sentiment: str, confidence: float) -> float:
        """Convert sentiment to numerical score"""
        if sentiment == 'positive':
            return confidence
        elif sentiment == 'negative':
            return -confidence
        else:
            return 0.0
    
    def create_folium_heatmap(self, df: pd.DataFrame, output_file: str = None) -> folium.Map:
        """
        Create interactive Folium heatmap
        """
        print("\nGenerating Folium heatmap...")
        
        # Create base map
        m = folium.Map(
            location=self.bangalore_center,
            zoom_start=11,
            tiles='OpenStreetMap'
        )
        
        # Prepare heatmap data
        location_data = self.prepare_heatmap_data(df)
        
        # Create separate heatmaps for positive and negative sentiment
        positive_data = location_data[location_data['sentiment_score'] > 0]
        negative_data = location_data[location_data['sentiment_score'] < 0]
        
        # Positive sentiment layer (green)
        if len(positive_data) > 0:
            positive_points = [
                [row['latitude'], row['longitude'], abs(row['sentiment_score'])]
                for _, row in positive_data.iterrows()
            ]
            HeatMap(
                positive_points,
                name='Positive Sentiment',
                gradient={0.0: 'lightgreen', 0.5: 'green', 1.0: 'darkgreen'},
                min_opacity=0.3,
                radius=15,
                blur=20
            ).add_to(m)
        
        # Negative sentiment layer (red)
        if len(negative_data) > 0:
            negative_points = [
                [row['latitude'], row['longitude'], abs(row['sentiment_score'])]
                for _, row in negative_data.iterrows()
            ]
            HeatMap(
                negative_points,
                name='Negative Sentiment',
                gradient={0.0: 'lightyellow', 0.5: 'orange', 1.0: 'darkred'},
                min_opacity=0.3,
                radius=15,
                blur=20
            ).add_to(m)
        
        # Add markers for each location
        marker_cluster = MarkerCluster(name='Location Details').add_to(m)
        
        for _, row in location_data.iterrows():
            sentiment_emoji = '😊' if row['sentiment_score'] > 0.2 else ('😐' if row['sentiment_score'] > -0.2 else '😞')
            
            popup_html = f"""
            <div style="font-family: Arial; width: 200px;">
                <h4>{sentiment_emoji} {row['location']}</h4>
                <p><b>Sentiment Score:</b> {row['sentiment_score']:.2f}</p>
                <p><b>Posts:</b> {row['post_count']}</p>
                <p><b>Confidence:</b> {row['sentiment_confidence']:.2f}</p>
            </div>
            """
            
            # Color based on sentiment
            if row['sentiment_score'] > 0.2:
                color = 'green'
            elif row['sentiment_score'] < -0.2:
                color = 'red'
            else:
                color = 'gray'
            
            folium.Marker(
                location=[row['latitude'], row['longitude']],
                popup=folium.Popup(popup_html, max_width=250),
                icon=folium.Icon(color=color, icon='info-sign')
            ).add_to(marker_cluster)
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        # Add title
        title_html = '''
        <div style="position: fixed; 
                    top: 10px; left: 50px; width: 400px; height: 60px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:16px; padding: 10px">
            <h4 style="margin:0;">Bangalore Urban Sentiment Heatmap</h4>
            <p style="margin:0; font-size:12px;">Green = Positive, Red = Negative</p>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))
        
        # Save map
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(config.OUTPUTS_DIR, f'sentiment_heatmap_{timestamp}.html')
        
        m.save(output_file)
        print(f"Folium heatmap saved to: {output_file}")
        
        return m
    
    def create_plotly_heatmap(self, df: pd.DataFrame, output_file: str = None) -> go.Figure:
        """
        Create Plotly-based heatmap with better interactivity
        """
        print("\nGenerating Plotly heatmap...")
        
        location_data = self.prepare_heatmap_data(df)
        
        # Create scatter plot with size based on post count
        fig = px.scatter_mapbox(
            location_data,
            lat='latitude',
            lon='longitude',
            color='sentiment_score',
            size='post_count',
            hover_name='location',
            hover_data={
                'sentiment_score': ':.2f',
                'post_count': True,
                'sentiment_confidence': ':.2f',
                'latitude': False,
                'longitude': False
            },
            color_continuous_scale=['red', 'yellow', 'green'],
            range_color=[-1, 1],
            zoom=10,
            height=700,
            title='Bangalore Urban Sentiment Heatmap'
        )
        
        fig.update_layout(
            mapbox_style='open-street-map',
            mapbox=dict(
                center=dict(
                    lat=self.bangalore_center[0],
                    lon=self.bangalore_center[1]
                )
            ),
            margin={"r":0,"t":50,"l":0,"b":0}
        )
        
        # Save
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(config.OUTPUTS_DIR, f'sentiment_heatmap_plotly_{timestamp}.html')
        
        fig.write_html(output_file)
        print(f"Plotly heatmap saved to: {output_file}")
        
        return fig
    
    def create_zone_comparison(self, df: pd.DataFrame, output_file: str = None) -> go.Figure:
        """
        Create bar chart comparing sentiment across zones
        """
        print("\nGenerating zone comparison chart...")
        
        location_data = self.prepare_heatmap_data(df)
        
        # Sort by sentiment score
        location_data = location_data.sort_values('sentiment_score')
        
        # Create bar chart
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            y=location_data['location'],
            x=location_data['sentiment_score'],
            orientation='h',
            marker=dict(
                color=location_data['sentiment_score'],
                colorscale=['red', 'yellow', 'green'],
                cmin=-1,
                cmax=1,
                colorbar=dict(title="Sentiment")
            ),
            text=location_data['sentiment_score'].round(2),
            textposition='auto',
            hovertemplate='<b>%{y}</b><br>Sentiment: %{x:.2f}<br>Posts: %{customdata}<extra></extra>',
            customdata=location_data['post_count']
        ))
        
        fig.update_layout(
            title='Sentiment by Bangalore Zone',
            xaxis_title='Sentiment Score (-1 to 1)',
            yaxis_title='Location',
            height=max(400, len(location_data) * 25),
            showlegend=False
        )
        
        # Save
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(config.OUTPUTS_DIR, f'zone_comparison_{timestamp}.html')
        
        fig.write_html(output_file)
        print(f"Zone comparison saved to: {output_file}")
        
        return fig
    
    def generate_sentiment_report(self, df: pd.DataFrame, output_file: str = None):
        """
        Generate comprehensive sentiment report
        """
        print("\n" + "="*60)
        print("SENTIMENT ANALYSIS REPORT")
        print("="*60)
        
        location_data = self.prepare_heatmap_data(df)
        
        # Overall statistics
        print(f"\nOverall Statistics:")
        print(f"Total locations analyzed: {len(location_data)}")
        print(f"Total posts: {df['id'].count()}")
        print(f"Average sentiment score: {location_data['sentiment_score'].mean():.3f}")
        print(f"Average confidence: {location_data['sentiment_confidence'].mean():.3f}")
        
        # Top positive locations
        print(f"\nTop 5 Most Positive Locations:")
        top_positive = location_data.nlargest(5, 'sentiment_score')
        for idx, row in top_positive.iterrows():
            print(f"  {row['location']}: {row['sentiment_score']:.2f} ({row['post_count']} posts)")
        
        # Top negative locations
        print(f"\nTop 5 Most Negative Locations:")
        top_negative = location_data.nsmallest(5, 'sentiment_score')
        for idx, row in top_negative.iterrows():
            print(f"  {row['location']}: {row['sentiment_score']:.2f} ({row['post_count']} posts)")
        
        # Sentiment distribution
        print(f"\nSentiment Distribution:")
        positive_count = len(df[df['sentiment_normalized'] == 'positive'])
        negative_count = len(df[df['sentiment_normalized'] == 'negative'])
        neutral_count = len(df[df['sentiment_normalized'] == 'neutral'])
        
        print(f"  Positive: {positive_count} ({positive_count/len(df)*100:.1f}%)")
        print(f"  Negative: {negative_count} ({negative_count/len(df)*100:.1f}%)")
        print(f"  Neutral: {neutral_count} ({neutral_count/len(df)*100:.1f}%)")
        
        print("="*60)
        
        # Save report to file
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(config.OUTPUTS_DIR, f'sentiment_report_{timestamp}.txt')
        
        with open(output_file, 'w') as f:
            f.write("BANGALORE URBAN SENTIMENT ANALYSIS REPORT\n")
            f.write("="*60 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"Total locations: {len(location_data)}\n")
            f.write(f"Total posts: {df['id'].count()}\n")
            f.write(f"Average sentiment: {location_data['sentiment_score'].mean():.3f}\n\n")
            
            f.write("Top Positive Locations:\n")
            for idx, row in top_positive.iterrows():
                f.write(f"  {row['location']}: {row['sentiment_score']:.2f}\n")
            
            f.write("\nTop Negative Locations:\n")
            for idx, row in top_negative.iterrows():
                f.write(f"  {row['location']}: {row['sentiment_score']:.2f}\n")
        
        print(f"\nReport saved to: {output_file}")


def main():
    """Test heatmap generation"""
    print("="*60)
    print("HEATMAP GENERATOR TEST")
    print("="*60)
    
    # Create sample data
    sample_data = {
        'id': range(20),
        'location': ['Koramangala']*3 + ['Whitefield']*4 + ['Indiranagar']*3 + 
                    ['MG Road']*2 + ['HSR Layout']*3 + ['Electronic City']*2 + 
                    ['Jayanagar']*3,
        'latitude': [12.9352]*3 + [12.9698]*4 + [12.9784]*3 + 
                   [12.9750]*2 + [12.9082]*3 + [12.8458]*2 + [12.9250]*3,
        'longitude': [77.6245]*3 + [77.7499]*4 + [77.6408]*3 + 
                    [77.6061]*2 + [77.6476]*3 + [77.6603]*2 + [77.5838]*3,
        'sentiment_normalized': ['positive', 'positive', 'neutral'] + 
                               ['negative', 'negative', 'negative', 'neutral'] +
                               ['positive', 'positive', 'neutral'] +
                               ['positive', 'neutral'] +
                               ['negative', 'negative', 'neutral'] +
                               ['negative', 'negative'] +
                               ['positive', 'positive', 'positive'],
        'sentiment_confidence': [0.9, 0.85, 0.6] + [0.8, 0.9, 0.75, 0.5] +
                               [0.85, 0.8, 0.6] + [0.9, 0.55] +
                               [0.8, 0.85, 0.6] + [0.75, 0.8] +
                               [0.9, 0.85, 0.88]
    }
    
    df = pd.DataFrame(sample_data)
    
    # Generate visualizations
    generator = SentimentHeatmapGenerator()
    
    generator.create_folium_heatmap(df)
    generator.create_plotly_heatmap(df)
    generator.create_zone_comparison(df)
    generator.generate_sentiment_report(df)
    
    print("\n✓ Heatmap generation test completed!")
    print(f"✓ Check '{config.OUTPUTS_DIR}' directory for generated files")


if __name__ == "__main__":
    main()