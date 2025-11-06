
import streamlit as st
from fake_news_detection import (
    load_and_prepare_data, 
    train_model, 
    predict_news, 
    load_trained_model, 
    preprocess_text, 
    delete_old_models
)
import plotly.graph_objects as go
import time

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .result-box {
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        border: 2px solid;
    }
    .fake-box {
        background-color: #fff5f5;
        border-color: #fc8181;
    }
    .real-box {
        background-color: #f0fff4;
        border-color: #68d391;
    }
    .uncertain-box {
        background-color: #fffaf0;
        border-color: #f6ad55;
    }
    .info-card {
        background: #f7fafc;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #4299e1;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        border: none;
        font-size: 1.1rem;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'model' not in st.session_state:
    st.session_state.model = None
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None
if 'model_accuracy' not in st.session_state:
    st.session_state.model_accuracy = None
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []

def create_probability_gauge(prob_real, prob_fake):
    """Create a visual gauge for probabilities"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob_real * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "REAL News Probability", 'font': {'size': 20}},
        delta={'reference': 50, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 33], 'color': '#ffebee'},
                {'range': [33, 66], 'color': '#fff9c4'},
                {'range': [66, 100], 'color': '#e8f5e9'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig

def create_comparison_bar(prob_real, prob_fake):
    """Create a comparison bar chart"""
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=[prob_real * 100],
        y=['Probability'],
        name='REAL',
        orientation='h',
        marker=dict(color='#48bb78'),
        text=[f'{prob_real*100:.1f}%'],
        textposition='inside',
        textfont=dict(color='white', size=16, family='Arial Black')
    ))
    
    fig.add_trace(go.Bar(
        x=[prob_fake * 100],
        y=['Probability'],
        name='FAKE',
        orientation='h',
        marker=dict(color='#f56565'),
        text=[f'{prob_fake*100:.1f}%'],
        textposition='inside',
        textfont=dict(color='white', size=16, family='Arial Black')
    ))
    
    fig.update_layout(
        barmode='stack',
        height=150,
        margin=dict(l=20, r=20, t=20, b=20),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(range=[0, 100], showticklabels=False),
        yaxis=dict(showticklabels=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Fake News Detector</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI-Powered News Verification System | Gandhinagar University</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/news.png", width=80)
        st.header("⚙️ Settings")
        
        # Model management
        st.subheader("🤖 Model Management")
        
        if st.session_state.model is None:
            st.info("No model loaded. Load or train a model to begin.")
        else:
            st.success("✅ Model loaded and ready!")
            if st.session_state.model_accuracy:
                st.metric("Model Accuracy", f"{st.session_state.model_accuracy*100:.2f}%")
        
        col1, col2 = st.columns(2)
        with col1:
            load_model_btn = st.button("📥 Load Model", use_container_width=True)
        with col2:
            train_model_btn = st.button("🔄 Train New", use_container_width=True)
        
        force_retrain = st.checkbox("🗑️ Delete cached model first")
        
        st.divider()
        
        # Analysis options
        st.subheader("🔧 Analysis Options")
        show_debug = st.checkbox("🐛 Show debug info", value=False)
        show_visualizations = st.checkbox("📊 Show visualizations", value=True)
        enable_heuristic = st.checkbox("🧠 Enable heuristics", value=False, 
                                      help="Apply additional rules for edge cases")
        
        st.divider()
        
        # Statistics
        if st.session_state.predictions_history:
            st.subheader("📈 Session Stats")
            total = len(st.session_state.predictions_history)
            fake_count = sum(1 for p in st.session_state.predictions_history if p == 'FAKE')
            real_count = sum(1 for p in st.session_state.predictions_history if p == 'REAL')
            
            st.metric("Total Predictions", total)
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Real", real_count, delta=f"{real_count/total*100:.0f}%")
            with col2:
                st.metric("Fake", fake_count, delta=f"{fake_count/total*100:.0f}%", delta_color="inverse")
            
            if st.button("🗑️ Clear History"):
                st.session_state.predictions_history = []
                st.rerun()
        
        st.divider()
        
        # About
        with st.expander("ℹ️ About"):
            st.write("""
            **Fake News Detection System**
            
            This AI model uses Natural Language Processing and Machine Learning to detect fake news articles.
            
            **Developer:** Rishank Rawat  
            **Institution:** Gandhinagar University  
            **Department:** AIML
            
            **How it works:**
            1. Text preprocessing
            2. TF-IDF vectorization
            3. Logistic Regression classification
            4. Probability calibration
            """)
    
    # Model loading/training logic
    if load_model_btn or (st.session_state.model is None and not train_model_btn):
        with st.spinner("🔄 Loading model..."):
            if force_retrain:
                delete_old_models()
                st.info("Deleted cached model files.")
            
            loaded = load_trained_model()
            if loaded:
                st.session_state.model, st.session_state.vectorizer = loaded
                st.success("✅ Model loaded successfully!")
            else:
                st.warning("⚠️ No cached model found. Please train a new model.")
    
    if train_model_btn:
        if force_retrain:
            delete_old_models()
        
        with st.spinner("🔄 Training model... This may take a few minutes."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            status_text.text("Loading dataset...")
            progress_bar.progress(20)
            df = load_and_prepare_data()
            
            status_text.text("Training model...")
            progress_bar.progress(50)
            model, vectorizer, accuracy = train_model(df)
            
            progress_bar.progress(100)
            status_text.text("Training complete!")
            
            st.session_state.model = model
            st.session_state.vectorizer = vectorizer
            st.session_state.model_accuracy = accuracy
            
            st.success(f"✅ Model trained successfully! Accuracy: {accuracy*100:.2f}%")
            time.sleep(1)
            st.rerun()
    
    # Main content area
    if st.session_state.model is None:
        st.info("👈 Please load or train a model from the sidebar to get started.")
        
        # Show example usage
        st.subheader("📝 How to Use")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="info-card">
                <h4>1️⃣ Load Model</h4>
                <p>Click "Load Model" in the sidebar to load a pre-trained model.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="info-card">
                <h4>2️⃣ Enter Text</h4>
                <p>Paste a news article in the text area below.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="info-card">
                <h4>3️⃣ Analyze</h4>
                <p>Click "Analyze News" to get the prediction.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Show example inputs
        st.subheader("💡 Example News Articles")
        
        example_tab1, example_tab2 = st.tabs(["📰 Real News Example", "🚨 Fake News Example"])
        
        with example_tab1:
            st.code("""WASHINGTON (Reuters) - The U.S. Senate passed a bipartisan infrastructure bill on Tuesday with a vote of 69-30, marking a significant legislative achievement for the Biden administration. The $1 trillion package includes funding for roads, bridges, broadband internet, and clean water infrastructure.""", language=None)
        
        with example_tab2:
            st.code("""BREAKING: Scientists Discover Cure for All Cancers Overnight! Big Pharma Doesn't Want You to Know This One Simple Trick That Doctors Hate! A grandmother from Ohio found this miracle cure in her backyard and now pharmaceutical companies are trying to shut her down.""", language=None)
    
    else:
        # Input area
        st.subheader("📝 Enter News Article")
        
        # Quick examples
        example_option = st.selectbox(
            "Or load an example:",
            ["-- Select Example --", 
             "Reuters: Senate Bill",
             "Fake: Cancer Cure Clickbait",
             "Short: Trump Statement",
             "BBC: Tech News"]
        )
        
        example_texts = {
            "Reuters: Senate Bill": "WASHINGTON (Reuters) - The U.S. Senate passed a bipartisan infrastructure bill on Tuesday with a vote of 69-30, marking a significant legislative achievement for the Biden administration. The $1 trillion package includes funding for roads, bridges, broadband internet, and clean water infrastructure. The bill now heads to the House of Representatives for consideration.",
            "Fake: Cancer Cure Clickbait": "BREAKING: Scientists Discover Cure for All Cancers Overnight! Big Pharma Doesn't Want You to Know This One Simple Trick That Doctors Hate! A grandmother from Ohio found this miracle cure in her backyard and now pharmaceutical companies are trying to shut her down. Share this before it gets deleted!",
            "Short: Trump Statement": "Donald Trump is the 45th President of the United States.",
            "BBC: Tech News": "LONDON (BBC) - Apple Inc. has announced its latest iPhone model featuring advanced AI capabilities and improved battery life. The device, set to launch next month, includes a new chip designed entirely in-house. Industry analysts predict strong sales despite the premium pricing."
        }
        
        default_text = example_texts.get(example_option, "")
        
        news_text = st.text_area(
            "Paste your news article here:",
            value=default_text,
            height=200,
            placeholder="Enter or paste a news article to analyze...",
            help="For best results, use complete news articles (100+ words) rather than headlines."
        )
        
        # Character count
        char_count = len(news_text)
        word_count = len(news_text.split())
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.caption(f"📊 {char_count} characters | {word_count} words")
        with col2:
            if word_count < 30:
                st.caption("⚠️ Text may be too short")
        with col3:
            pass
        
        # Analyze button
        if st.button("🔍 Analyze News", type="primary"):
            if news_text.strip() == "":
                st.warning("⚠️ Please enter some text to analyze.")
            else:
                with st.spinner("🤔 Analyzing..."):
                    # Predict
                    result = predict_news(
                        news_text, 
                        st.session_state.model, 
                        st.session_state.vectorizer,
                        apply_heuristics=enable_heuristic
                    )
                    
                    if len(result) == 3:
                        prediction, confidence, info = result
                    else:
                        prediction, confidence = result
                        info = None
                    
                    # Store in history
                    st.session_state.predictions_history.append(prediction)
                    
                    # Display results
                    st.markdown("---")
                    st.subheader("📊 Analysis Results")
                    
                    # Main result box
                    if prediction.upper() == "FAKE":
                        st.markdown(f"""
                        <div class="result-box fake-box">
                            <h2 style="color: #c53030; margin: 0;">🚨 FAKE NEWS DETECTED</h2>
                            <h3 style="color: #742a2a; margin-top: 0.5rem;">Confidence: {confidence*100:.1f}%</h3>
                            <p style="color: #742a2a; margin-top: 1rem;">This article shows characteristics commonly associated with fake or misleading news.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    elif prediction.upper() == "UNCERTAIN":
                        st.markdown(f"""
                        <div class="result-box uncertain-box">
                            <h2 style="color: #c05621; margin: 0;">⚠️ UNCERTAIN PREDICTION</h2>
                            <h3 style="color: #7c2d12; margin-top: 0.5rem;">Unable to determine</h3>
                            <p style="color: #7c2d12; margin-top: 1rem;">The model could not confidently classify this text. Try providing more content.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="result-box real-box">
                            <h2 style="color: #2f855a; margin: 0;">✅ APPEARS TO BE REAL</h2>
                            <h3 style="color: #22543d; margin-top: 0.5rem;">Confidence: {confidence*100:.1f}%</h3>
                            <p style="color: #22543d; margin-top: 1rem;">This article shows characteristics of legitimate news reporting.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Visualizations
                    if show_visualizations and info and 'proba' in info:
                        st.markdown("### 📈 Probability Analysis")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Gauge chart
                            fig_gauge = create_probability_gauge(
                                info['proba'].get('REAL', 0),
                                info['proba'].get('FAKE', 0)
                            )
                            st.plotly_chart(fig_gauge, use_container_width=True)
                        
                        with col2:
                            # Bar chart
                            fig_bar = create_comparison_bar(
                                info['proba'].get('REAL', 0),
                                info['proba'].get('FAKE', 0)
                            )
                            st.plotly_chart(fig_bar, use_container_width=True)
                            
                            # Metrics
                            st.metric(
                                "Confidence Margin",
                                f"{abs(info['proba'].get('REAL', 0) - info['proba'].get('FAKE', 0))*100:.1f}%",
                                help="Higher margin indicates more confident prediction"
                            )
                    
                    # Additional info
                    if info:
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Word Count", info.get('word_count', 'N/A'))
                        with col2:
                            st.metric("Processed Words", info.get('processed_word_count', 'N/A'))
                        with col3:
                            st.metric("Vocab Matches", len(info.get('vocab_hits', [])))
                        
                        # Warnings
                        if info.get('short_text_warning'):
                            st.warning(f"⚠️ Short text detected (margin: {info.get('margin', 0):.2f}). Predictions may be less reliable for short texts.")
                        
                        if info.get('low_confidence_reason'):
                            st.info(f"ℹ️ {info['low_confidence_reason']}")
                    
                    # Debug information
                    if show_debug and info:
                        with st.expander("🐛 Debug Information", expanded=False):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown("**Processed Text:**")
                                st.code(info.get('processed_text', 'N/A')[:500], language=None)
                                
                                st.markdown("**Probabilities:**")
                                st.json(info.get('proba', {}))
                            
                            with col2:
                                st.markdown("**Top Features:**")
                                st.write(info.get('top_features', [])[:15])
                                
                                st.markdown("**Vocabulary Hits:**")
                                st.write(info.get('vocab_hits', [])[:20])
                    
                    # Disclaimer
                    st.info("ℹ️ **Disclaimer:** This is an AI model prediction and should not be used as the sole source of news verification. Always cross-reference with multiple trusted sources.")

if __name__ == "__main__":
    main()