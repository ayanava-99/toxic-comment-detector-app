"""
Toxic Comment Detector - Streamlit App

A modern web interface for detecting toxic comments using a fine-tuned DistilBERT model.
Supports YouTube video comment analysis.
"""

import streamlit as st
import os
import pandas as pd
from typing import List, Dict

# Page config - must be first Streamlit command
st.set_page_config(
    page_title="Toxic Comment Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load custom CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), 'styles.css')
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()


# Initialize session state
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = []
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False


def get_toxicity_color(score: float) -> str:
    """Get color based on toxicity score."""
    if score < 0.3:
        return "#22c55e"  # Green
    elif score < 0.6:
        return "#eab308"  # Yellow
    else:
        return "#ef4444"  # Red


def get_toxicity_label(score: float) -> str:
    """Get label based on toxicity score."""
    if score < 0.3:
        return "Low"
    elif score < 0.6:
        return "Medium"
    else:
        return "High"


def render_toxicity_meter(score: float) -> str:
    """Render a visual toxicity meter."""
    percentage = int(score * 100)
    color = get_toxicity_color(score)
    
    return f'''
<div class="toxicity-meter">
    <div class="meter-label">
        <span>Toxicity Score</span>
        <span style="color: {color}; font-weight: 700;">{percentage}%</span>
    </div>
    <div class="meter-bar">
        <div class="meter-fill" style="width: {percentage}%; background: {color};"></div>
    </div>
</div>
'''


def render_comment_card(result: Dict, username: str = None) -> None:
    """Render a single comment analysis card."""
    score = result['toxicity_score']
    color = get_toxicity_color(score)
    label = get_toxicity_label(score)
    
    # Get toxic words list
    toxic_words = result.get('toxic_words', [])
    toxic_words_html = ""
    
    if toxic_words:
        tags = "".join([f'<span class="toxic-tag" style="background: #ef444420; color: #ef4444; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; margin-right: 4px;">{word}</span>' for word in toxic_words])
        toxic_words_html = f'''
<div style="margin-top: 8px;">
    <span style="font-size: 0.9em; color: #888;">Detected Toxic Words:</span>
    <div style="margin-top: 4px;">{tags}</div>
</div>
'''

    # Build card HTML
    
    # Granular scores HTML
    granular_html = ""
    scores = result.get('label_scores', {})
    if scores:
        relevant_labels = {k: v for k, v in scores.items() if v > 0.01 and k != 'toxic'}
        if relevant_labels:
            badges = []
            for k, v in relevant_labels.items():
                badges.append(f'<div style="display: flex; align-items: center; margin-right: 12px; margin-bottom: 4px;"><span style="font-size: 0.8em; color: #aaa; margin-right: 4px; text-transform: capitalize;">{k.replace("_", " ")}</span><div style="width: 60px; height: 6px; background: rgba(255,255,255,0.1); border-radius: 3px; overflow: hidden;"><div style="width: {int(v*100)}%; height: 100%; background: #ef4444; border-radius: 3px;"></div></div></div>')
            
            granular_html = f'<div style="margin-top: 12px; padding-top: 12px; border-top: 1px solid rgba(255,255,255,0.05);"><div style="font-size: 0.85em; color: #888; margin-bottom: 8px;">Detailed Analysis:</div><div style="display: flex; flex-wrap: wrap;">{"".join(badges)}</div></div>'

    card_html = f'<div class="comment-card"><div class="card-header"><div class="username">👤 {username if username else "Anonymous"}</div><div class="toxicity-badge" style="background: {color}20; color: {color};">{label} Toxicity</div></div><div class="comment-text">{result["text"]}</div>{toxic_words_html}{granular_html}{render_toxicity_meter(score)}</div>'
    
    st.markdown(card_html, unsafe_allow_html=True)


def analyze_youtube_mode():
    """YouTube URL analysis mode."""
    st.markdown('<p class="section-title">📺 Analyze YouTube Comments</p>', unsafe_allow_html=True)
    
    youtube_url = st.text_input(
        "Enter YouTube URL:",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed"
    )
    
    col1, col2 = st.columns([1, 3])
    with col1:
        max_comments = st.number_input(
            "Max Comments",
            min_value=5,
            max_value=100,
            value=20,
            step=5
        )
    
    analyze_btn = st.button("🔍 Fetch & Analyze Comments", type="primary")
    
    if analyze_btn and youtube_url.strip():
        with st.spinner("Fetching comments from YouTube..."):
            try:
                from youtube_fetcher import extract_video_id, fetch_comments, get_video_info
                from toxicity_detector import analyze_comment
                
                # Extract video ID
                video_id = extract_video_id(youtube_url)
                if not video_id:
                    st.error("❌ Invalid YouTube URL. Please check and try again.")
                    return
                
                # Get video info
                try:
                    video_info = get_video_info(video_id)
                    st.markdown(f'''
<div class="video-info">
    <img src="{video_info['thumbnail']}" class="video-thumbnail" />
    <div class="video-details">
        <h3>{video_info['title']}</h3>
        <p>📺 {video_info['channel']} • 👁️ {video_info['view_count']:,} views</p>
    </div>
</div>
''', unsafe_allow_html=True)
                except Exception as e:
                    st.warning(f"Could not fetch video info: {e}")
                
                # Fetch comments
                comments = fetch_comments(video_id, max_results=max_comments)
                
                if not comments:
                    st.warning("No comments found for this video.")
                    return
                
                st.success(f"✅ Fetched {len(comments)} comments. Analyzing...")
                
                # Analyze each comment
                results = []
                progress_bar = st.progress(0)
                
                for i, comment in enumerate(comments):
                    result = analyze_comment(comment['comment_text'])
                    result['username'] = comment['username']
                    results.append(result)
                    progress_bar.progress((i + 1) / len(comments))
                
                progress_bar.empty()
                
                # Sort by toxicity score (most toxic first)
                results.sort(key=lambda x: x['toxicity_score'], reverse=True)
                st.session_state.analysis_results = results
                
            except ValueError as e:
                st.error(f"❌ {e}")
            except PermissionError as e:
                st.error(f"🔑 {e}")
                st.info("Make sure to set your YOUTUBE_API_KEY in the .env file")
            except FileNotFoundError as e:
                st.error(f"⚠️ {e}")
                st.info("Run `python fine_tune.py` to train the model first.")
            except Exception as e:
                st.error(f"Error: {e}")
    
    # Display results
    if st.session_state.analysis_results:
        st.markdown('<p class="section-title">📊 Comment Analysis (Sorted by Toxicity)</p>', unsafe_allow_html=True)
        
        # Statistics
        total = len(st.session_state.analysis_results)
        toxic_count = sum(1 for r in st.session_state.analysis_results if r['is_toxic'])
        
        # Create DataFrame for analysis
        df = pd.DataFrame(st.session_state.analysis_results)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Comments", total)
        with col2:
            st.metric("Toxic Comments", toxic_count)
        with col3:
            st.metric("Toxic Rate", f"{100*toxic_count/total:.1f}%")
        
        st.divider()
        
        # Visualizations Section
        st.markdown('<p class="section-title">📈 Analytics Board</p>', unsafe_allow_html=True)
        vis_col1, vis_col2 = st.columns(2)
        
        with vis_col1:
            # Bar chart: Toxic vs Non-Toxic
            chart_data = pd.DataFrame({
                'Status': ['Toxic', 'Non-Toxic'],
                'Count': [toxic_count, total - toxic_count]
            })
            st.bar_chart(chart_data.set_index('Status'), color=["#ef4444"])
            
        with vis_col2:
            # Histogram of scores
            st.subheader("Toxicity Score Distribution")
            st.bar_chart(df['toxicity_score'])

        # Data Export
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Analysis Report (CSV)",
            data=csv,
            file_name='toxicity_analysis_report.csv',
            mime='text/csv',
            type="primary"
        )
            
        st.divider()
        
        # Filter options
        filter_option = st.radio(
            "Filter:",
            ["All", "Toxic Only", "Non-Toxic Only"],
            horizontal=True
        )
        
        for result in st.session_state.analysis_results:
            if filter_option == "Toxic Only" and not result['is_toxic']:
                continue
            if filter_option == "Non-Toxic Only" and result['is_toxic']:
                continue
            render_comment_card(result, result.get('username'))


def main():
    """Main app entry point."""
    # Header
    st.markdown('''
<div class="app-header">
    <h1>🛡️ Toxic Comment Detector</h1>
    <p>Powered by Fine-tuned DistilBERT • Analyze YouTube comments for toxicity</p>
</div>
''', unsafe_allow_html=True)
    
    st.divider()
    
    # Directly load YouTube mode
    analyze_youtube_mode()
    
    # Footer
    st.markdown('''
<div class="app-footer">
    <div class="developer-credits">
        Developed by <span class="credit-name">Ayanava</span> • <span class="credit-name">Narender</span> • <span class="credit-name">Utkarsh</span> • <span class="credit-name">Akshay</span>
    </div>
</div>
''', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
