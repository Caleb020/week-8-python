Frameworks_Assignment/
├── app.py
├── cord19_analysis.ipynb
├── requirements.txt
├── README.md
└── data/
    └── metadata.csv
  # -*- coding: utf-8 -*-
"""
CORD-19 Data Analysis
COVID-19 Research Metadata Exploration
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from datetime import datetime
import re
from collections import Counter

# Set up visualization style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# 1.1 Load the data
print("Loading CORD-19 metadata...")
df = pd.read_csv('data/metadata.csv', low_memory=False)

# 1.2 Basic exploration
print("Dataset Dimensions:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names and data types:")
print(df.info())

print("\nMissing values by column:")
missing_data = df.isnull().sum().sort_values(ascending=False)
missing_percent = (missing_data / len(df)) * 100
missing_info = pd.DataFrame({
    'Missing Count': missing_data,
    'Missing Percentage': missing_percent
})
print(missing_info.head(20))

print("\nBasic statistics for numerical columns:")
print(df.describe())
  # 2.1 Handle missing data
print("Original dataset shape:", df.shape)

# Identify columns with too many missing values (>90%)
high_missing_cols = missing_info[missing_info['Missing Percentage'] > 90].index
print(f"Columns with >90% missing values: {list(high_missing_cols)}")

# Create a cleaned dataset by keeping important columns
important_cols = [
    'title', 'abstract', 'authors', 'journal', 'publish_time', 
    'source_x', 'doi', 'url', 'cord_uid'
]

# Keep only columns that exist in the dataset
available_cols = [col for col in important_cols if col in df.columns]
df_clean = df[available_cols].copy()

print("Cleaned dataset shape:", df_clean.shape)

# 2.2 Data preparation
# Convert publish_time to datetime
df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')

# Extract year from publication date
df_clean['publication_year'] = df_clean['publish_time'].dt.year

# Create abstract word count
df_clean['abstract_word_count'] = df_clean['abstract'].str.split().str.len()

# Create title word count
df_clean['title_word_count'] = df_clean['title'].str.split().str.len()

print("\nData after cleaning:")
print(df_clean.info())
print(f"Date range: {df_clean['publication_year'].min()} to {df_clean['publication_year'].max()}")
# 3.1 Basic analysis
# Papers by publication year
papers_by_year = df_clean['publication_year'].value_counts().sort_index()

# Top journals
top_journals = df_clean['journal'].value_counts().head(15)

# Most frequent words in titles
def clean_text(text):
    if pd.isna(text):
        return ''
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

# Word frequency analysis
all_titles = ' '.join(df_clean['title'].dropna().apply(clean_text))
title_words = all_titles.split()
word_freq = Counter(title_words)
common_words = word_freq.most_common(20)

print("Papers by year:")
print(papers_by_year)

print("\nTop journals:")
print(top_journals)

print("\nMost common words in titles:")
print(common_words)

# 3.2 Visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Publications over time
axes[0,0].plot(papers_by_year.index, papers_by_year.values, marker='o', linewidth=2)
axes[0,0].set_title('COVID-19 Publications Over Time', fontsize=14, fontweight='bold')
axes[0,0].set_xlabel('Year')
axes[0,0].set_ylabel('Number of Publications')
axes[0,0].grid(True, alpha=0.3)

# Plot 2: Top journals
top_journals_df = top_journals.reset_index()
top_journals_df.columns = ['Journal', 'Count']
axes[0,1].barh(range(len(top_journals_df)), top_journals_df['Count'])
axes[0,1].set_yticks(range(len(top_journals_df)))
axes[0,1].set_yticklabels(top_journals_df['Journal'], fontsize=8)
axes[0,1].set_title('Top Journals Publishing COVID-19 Research', fontsize=14, fontweight='bold')
axes[0,1].set_xlabel('Number of Publications')

# Plot 3: Word cloud
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_titles)
axes[1,0].imshow(wordcloud, interpolation='bilinear')
axes[1,0].set_title('Word Cloud of Paper Titles', fontsize=14, fontweight='bold')
axes[1,0].axis('off')

# Plot 4: Distribution by source
if 'source_x' in df_clean.columns:
    top_sources = df_clean['source_x'].value_counts().head(10)
    axes[1,1].pie(top_sources.values, labels=top_sources.index, autopct='%1.1f%%')
    axes[1,1].set_title('Paper Distribution by Source', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('cord19_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Additional analysis: Abstract length distribution
plt.figure(figsize=(10, 6))
plt.hist(df_clean['abstract_word_count'].dropna(), bins=50, alpha=0.7, edgecolor='black')
plt.title('Distribution of Abstract Word Count', fontsize=14, fontweight='bold')
plt.xlabel('Word Count')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)
plt.show()
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import numpy as np
from datetime import datetime

# Set page configuration
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    try:
        df = pd.read_csv('data/metadata.csv', low_memory=False)
        
        # Basic cleaning
        important_cols = ['title', 'abstract', 'authors', 'journal', 'publish_time', 'source_x', 'doi']
        available_cols = [col for col in important_cols if col in df.columns]
        df_clean = df[available_cols].copy()
        
        # Convert dates and create derived columns
        df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
        df_clean['publication_year'] = df_clean['publish_time'].dt.year
        df_clean['abstract_word_count'] = df_clean['abstract'].str.split().str.len()
        
        return df_clean
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

def main():
    # Header
    st.markdown('<h1 class="main-header">CORD-19 COVID-19 Research Data Explorer</h1>', unsafe_allow_html=True)
    st.write("Explore metadata from COVID-19 research papers in the CORD-19 dataset.")
    
    # Load data
    with st.spinner('Loading data...'):
        df = load_data()
    
    if df.empty:
        st.error("Failed to load data. Please make sure metadata.csv is in the data/ directory.")
        return
    
    # Sidebar
    st.sidebar.title("Filters and Controls")
    st.sidebar.markdown("---")
    
    # Year range selector
    min_year = int(df['publication_year'].min()) if not df['publication_year'].isna().all() else 2019
    max_year = int(df['publication_year'].max()) if not df['publication_year'].isna().all() else 2023
    
    year_range = st.sidebar.slider(
        "Select Publication Year Range",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year)
    )
    
    # Journal filter
    journals = ['All'] + sorted(df['journal'].dropna().unique().tolist()[:50])  # Limit for performance
    selected_journal = st.sidebar.selectbox("Filter by Journal", journals)
    
    # Apply filters
    filtered_df = df.copy()
    filtered_df = filtered_df[
        (filtered_df['publication_year'] >= year_range[0]) & 
        (filtered_df['publication_year'] <= year_range[1])
    ]
    
    if selected_journal != 'All':
        filtered_df = filtered_df[filtered_df['journal'] == selected_journal]
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="section-header">📈 Dataset Overview</div>', unsafe_allow_html=True)
        
        # Key metrics
        total_papers = len(filtered_df)
        papers_with_abstract = filtered_df['abstract'].notna().sum()
        unique_journals = filtered_df['journal'].nunique()
        
        metric1, metric2, metric3 = st.columns(3)
        with metric1:
            st.metric("Total Papers", f"{total_papers:,}")
        with metric2:
            st.metric("Papers with Abstracts", f"{papers_with_abstract:,}")
        with metric3:
            st.metric("Unique Journals", unique_journals)
        
        # Publications over time
        st.markdown('<div class="section-header">📅 Publications Over Time</div>', unsafe_allow_html=True)
        yearly_counts = filtered_df['publication_year'].value_counts().sort_index()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(yearly_counts.index, yearly_counts.values, marker='o', linewidth=2, markersize=6)
        ax.set_xlabel('Year')
        ax.set_ylabel('Number of Publications')
        ax.set_title('COVID-19 Publications Over Time')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    with col2:
        # Top journals
        st.markdown('<div class="section-header">🏥 Top Publishing Journals</div>', unsafe_allow_html=True)
        top_journals = filtered_df['journal'].value_counts().head(10)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        top_journals.plot(kind='barh', ax=ax)
        ax.set_xlabel('Number of Publications')
        ax.set_title('Top 10 Journals by Publication Count')
        st.pyplot(fig)
    
    # Word cloud and data sample
    col3, col4 = st.columns([1, 1])
    
    with col3:
        st.markdown('<div class="section-header">☁️ Title Word Cloud</div>', unsafe_allow_html=True)
        
        # Generate word cloud
        titles = ' '.join(filtered_df['title'].dropna().astype(str))
        if titles.strip():
            wordcloud = WordCloud(width=600, height=400, background_color='white').generate(titles)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            ax.set_title('Most Frequent Words in Titles')
            st.pyplot(fig)
        else:
            st.info("No titles available for the selected filters.")
    
    with col4:
        st.markdown('<div class="section-header">📋 Data Sample</div>', unsafe_allow_html=True)
        st.dataframe(
            filtered_df[['title', 'journal', 'publication_year']].head(10),
            use_container_width=True
        )
    
    # Abstract length distribution
    st.markdown('<div class="section-header">📊 Abstract Length Distribution</div>', unsafe_allow_html=True)
    
    if not filtered_df['abstract_word_count'].isna().all():
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(filtered_df['abstract_word_count'].dropna(), bins=50, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Abstract Word Count')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Abstract Lengths')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    else:
        st.info("No abstract data available for the selected filters.")
    
    # Raw data explorer
    st.markdown('<div class="section-header">🔍 Data Explorer</div>', unsafe_allow_html=True)
    
    if st.checkbox("Show raw data"):
        st.dataframe(filtered_df, use_container_width=True)
    
    # Download filtered data
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="Download filtered data as CSV",
        data=csv,
        file_name=f"cord19_filtered_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )

if __name__ == "__main__":
    main()
