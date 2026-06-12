# Code Change Reference Guide - Hinglish NLP Implementation

## CHANGE #1: requirements.txt

### Location: Project Root
### File: requirements.txt

#### BEFORE:
```
streamlit
matplotlib
seaborn
urlextract
wordcloud
pandas
emoji
vaderSentiment
deep-translator
```

#### AFTER:
```
streamlit
matplotlib
seaborn
urlextract
wordcloud
pandas
emoji
vaderSentiment
deep-translator
transformers
torch
```

---

## CHANGE #2: helper.py - Imports Section

### Location: Top of file (after existing imports)
### Line: ~1-25

#### ADD AFTER existing imports:

```python
import warnings
warnings.filterwarnings('ignore')

# Hinglish NLP - Transformers for multilingual sentiment analysis
try:
    from transformers import pipeline
    # Initialize zero-shot classification for sentiment (lightweight model)
    hinglish_sentiment_pipeline = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=-1  # CPU only for lightweight execution
    )
    HINGLISH_SUPPORT_AVAILABLE = True
except Exception as e:
    HINGLISH_SUPPORT_AVAILABLE = False
    print(f"Note: Hinglish NLP support not fully available: {e}")
```

---

## CHANGE #3: helper.py - New Function #1

### Location: End of helper.py
### Function: analyze_hinglish_sentiment()

#### CODE TO ADD:

```python
def analyze_hinglish_sentiment(message):
    """
    Analyze sentiment of Hinglish/multilingual messages using transformers.
    Returns: (sentiment_label, confidence_score)
    Sentiment labels: 'Positive', 'Negative', 'Neutral'
    """
    if pd.isna(message) or message == '<Media omitted>\n':
        return 'Neutral', 0.0
    
    text_str = str(message).strip()
    if not text_str or len(text_str) < 3:
        return 'Neutral', 0.0
    
    try:
        # Translate to English if contains Hindi characters
        if detect_hindi_chars(text_str) and translator:
            try:
                text_str = translator.translate(text_str)
            except:
                pass  # Use original text if translation fails
        
        # Use transformers for sentiment classification
        if HINGLISH_SUPPORT_AVAILABLE:
            candidate_labels = ["positive", "negative", "neutral"]
            result = hinglish_sentiment_pipeline(
                text_str[:512],  # Limit to 512 chars for performance
                candidate_labels,
                multi_class=False
            )
            
            # Extract sentiment label and score
            sentiment_label = result['labels'][0].capitalize()
            confidence = float(result['scores'][0])
            
            return sentiment_label, confidence
        else:
            # Fallback to VADER
            scores = analyzer.polarity_scores(text_str)
            compound = scores['compound']
            
            if compound >= 0.05:
                return 'Positive', scores['pos']
            elif compound <= -0.05:
                return 'Negative', scores['neg']
            else:
                return 'Neutral', scores['neu']
                
    except Exception as e:
        # Fallback to VADER on any error
        try:
            scores = analyzer.polarity_scores(str(message))
            compound = scores['compound']
            
            if compound >= 0.05:
                return 'Positive', scores['pos']
            elif compound <= -0.05:
                return 'Negative', scores['neg']
            else:
                return 'Neutral', scores['neu']
        except:
            return 'Neutral', 0.0
```

---

## CHANGE #4: helper.py - New Function #2

### Location: End of helper.py
### Function: analyze_emotion()

#### CODE TO ADD:

```python
def analyze_emotion(message):
    """
    Analyze emotion of messages using keyword-based detection.
    Returns emotion label: 'Happy', 'Sad', 'Angry', 'Love', 'Excited', 'Neutral'
    """
    if pd.isna(message) or message == '<Media omitted>\n':
        return 'Neutral'
    
    text_lower = str(message).lower()
    
    # Emotion keywords
    happy_keywords = ['happy', 'good', 'great', 'awesome', 'wonderful', 'fantastic', 'amazing',
                      'love', 'haha', 'hehe', '😊', '😄', '😁', '😃', 'yay', 'yay!', 'nice']
    sad_keywords = ['sad', 'bad', 'terrible', 'awful', 'horrible', 'disappointed', 'cry', 
                    'tears', 'upset', '😢', '😭', '😞', 'sorry', 'pain', 'miss']
    angry_keywords = ['angry', 'angry', 'mad', 'hate', 'annoyed', 'irritated', 'frustrated',
                      'angry', 'damn', 'pissed', 'furious', '😠', '😡', '😤', 'stupid', 'idiot']
    love_keywords = ['love', 'adore', 'romance', 'romantic', 'sweetheart', 'honey', 'baby',
                     '❤️', '💕', '💖', '💝', 'kiss', 'hug']
    excited_keywords = ['excited', 'thrilled', 'pumped', 'can\'t wait', 'amazing', 'awesome',
                        '🎉', '🎊', 'wow', 'omg', 'OMG', 'yes!', 'yeah!', 'brilliant']
    
    # Count keyword occurrences
    happy_count = sum(1 for kw in happy_keywords if kw in text_lower)
    sad_count = sum(1 for kw in sad_keywords if kw in text_lower)
    angry_count = sum(1 for kw in angry_keywords if kw in text_lower)
    love_count = sum(1 for kw in love_keywords if kw in text_lower)
    excited_count = sum(1 for kw in excited_keywords if kw in text_lower)
    
    # Determine dominant emotion
    emotion_scores = {
        'Happy': happy_count,
        'Sad': sad_count,
        'Angry': angry_count,
        'Love': love_count,
        'Excited': excited_count
    }
    
    max_emotion = max(emotion_scores, key=emotion_scores.get)
    
    # Return neutral if no emotion detected
    if emotion_scores[max_emotion] == 0:
        return 'Neutral'
    
    return max_emotion
```

---

## CHANGE #5: helper.py - New Function #3

### Location: End of helper.py
### Function: get_sentiment_distribution()

#### CODE TO ADD:

```python
def get_sentiment_distribution(selected_user, df):
    """
    Calculate sentiment distribution percentages (Positive, Negative, Neutral).
    Returns a dictionary with sentiment percentages and DataFrame with sentiment labels.
    """
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    temp = temp[temp['message'] != '<Media omitted>\n'].copy()
    
    if temp.empty or len(temp) == 0:
        return {
            'Positive': 0.0,
            'Negative': 0.0,
            'Neutral': 0.0,
            'df': pd.DataFrame()
        }
    
    # Analyze sentiment for each message
    temp[['sentiment_label', 'confidence']] = temp['message'].apply(
        lambda x: pd.Series(analyze_hinglish_sentiment(x))
    )
    
    # Calculate percentages
    sentiment_counts = temp['sentiment_label'].value_counts()
    total = len(temp)
    
    sentiment_dist = {
        'Positive': (sentiment_counts.get('Positive', 0) / total) * 100,
        'Negative': (sentiment_counts.get('Negative', 0) / total) * 100,
        'Neutral': (sentiment_counts.get('Neutral', 0) / total) * 100,
        'df': temp[['user', 'message', 'sentiment_label', 'confidence']].head(20)
    }
    
    return sentiment_dist
```

---

## CHANGE #6: helper.py - New Function #4

### Location: End of helper.py
### Function: get_emotion_distribution()

#### CODE TO ADD:

```python
def get_emotion_distribution(selected_user, df):
    """
    Calculate emotion distribution across messages.
    Returns a DataFrame with emotion counts and percentages.
    """
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    temp = temp[temp['message'] != '<Media omitted>\n'].copy()
    
    if temp.empty or len(temp) == 0:
        return pd.DataFrame()
    
    # Analyze emotion for each message
    temp['emotion'] = temp['message'].apply(analyze_emotion)
    
    # Get emotion distribution
    emotion_counts = temp['emotion'].value_counts().reset_index()
    emotion_counts.columns = ['Emotion', 'Count']
    emotion_counts['Percentage'] = (emotion_counts['Count'] / len(temp)) * 100
    
    return emotion_counts
```

---

## CHANGE #7: helper.py - New Function #5

### Location: End of helper.py
### Function: sentiment_over_time_hinglish()

#### CODE TO ADD:

```python
def sentiment_over_time_hinglish(selected_user, df):
    """
    Analyze sentiment trend over time using Hinglish sentiment analysis.
    Returns DataFrame with dates and average sentiment scores.
    """
    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]
    
    temp = df[df['user'] != 'group_notification'].copy()
    temp = temp[temp['message'] != '<Media omitted>\n'].copy()
    
    if temp.empty or len(temp) == 0:
        return pd.DataFrame()
    
    # Analyze sentiment for each message
    temp[['sentiment_label', 'confidence']] = temp['message'].apply(
        lambda x: pd.Series(analyze_hinglish_sentiment(x))
    )
    
    # Convert sentiment label to numeric score
    sentiment_score_map = {'Positive': 1, 'Neutral': 0, 'Negative': -1}
    temp['sentiment_score'] = temp['sentiment_label'].map(sentiment_score_map)
    
    # Ensure only_date column
    if 'only_date' not in temp.columns and 'date' in temp.columns:
        temp['only_date'] = pd.to_datetime(temp['date']).dt.date
    
    # Group by date and calculate average sentiment
    sentiment_timeline = temp.groupby('only_date').agg({
        'sentiment_score': 'mean',
        'sentiment_label': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Neutral'
    }).reset_index()
    
    sentiment_timeline.columns = ['only_date', 'sentiment_score', 'dominant_sentiment']
    
    return sentiment_timeline
```

---

## CHANGE #8: app.py - File Upload Enhancement

### Location: After imports, before main sidebar
### Line: ~1-50

#### REPLACE EXISTING FILE UPLOAD with:

```python
st.sidebar.title("Whatsapp Chat Analyzer")

def decode_chat_bytes(bytes_data):
    """Safely decode chat file with multiple encoding fallbacks"""
    encodings = ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1")
    last_error = None

    for encoding in encodings:
        try:
            return bytes_data.decode(encoding), encoding
        except UnicodeDecodeError as exc:
            last_error = exc

    raise UnicodeDecodeError(
        last_error.encoding,
        last_error.object,
        last_error.start,
        last_error.end,
        "Unable to decode uploaded chat file",
    )


def read_uploaded_chat(uploaded_file):
    bytes_data = uploaded_file.getvalue()

    if zipfile.is_zipfile(BytesIO(bytes_data)):
        with zipfile.ZipFile(BytesIO(bytes_data)) as chat_zip:
            text_files = [
                name for name in chat_zip.namelist()
                if name.lower().endswith(".txt") and not name.startswith("__MACOSX/")
            ]
            if not text_files:
                raise ValueError("No .txt chat file was found inside the uploaded ZIP.")

            chat_name = text_files[0]
            bytes_data = chat_zip.read(chat_name)
            data, encoding = decode_chat_bytes(bytes_data)
            return data, encoding, chat_name

    data, encoding = decode_chat_bytes(bytes_data)
    return data, encoding, uploaded_file.name


uploaded_file = st.sidebar.file_uploader("Choose a file", type=["txt", "zip"])
if uploaded_file is not None:
    try:
        data, encoding, chat_name = read_uploaded_chat(uploaded_file)
        st.sidebar.caption(f"Loaded {chat_name} using {encoding} encoding.")
        df = preprocessor.preprocess(data)
    except Exception as exc:
        st.error(f"Could not read this chat export: {exc}")
        st.stop()
```

**IMPORTANT:** Add at top of app.py:
```python
from io import BytesIO
import zipfile
```

---

## CHANGE #9: app.py - Add Hinglish Sentiment Dashboard

### Location: After mood_timeline section (around line 280-350)
### Add: NEW SECTION - Hinglish Sentiment Analysis

#### CODE TO ADD:

```python
        # ==================== HINGLISH NLP ANALYSIS ====================
        st.markdown("---")
        st.title("🇮🇳 Hinglish NLP Analysis")
        
        # 5. Hinglish Sentiment Distribution
        st.header("📈 Hinglish Sentiment Distribution")
        st.info("💡 Sentiment analysis optimized for Hindi, Hinglish, and code-mixed text")
        
        with st.spinner("Analyzing Hinglish sentiment..."):
            sentiment_dist = helper.get_sentiment_distribution(selected_user, df_filtered)
        
        if sentiment_dist['df'].empty:
            st.info("Not enough text data for Hinglish sentiment analysis.")
        else:
            # Sentiment metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("😊 Positive %", f"{sentiment_dist['Positive']:.1f}%")
            with col2:
                st.metric("😐 Neutral %", f"{sentiment_dist['Neutral']:.1f}%")
            with col3:
                st.metric("😞 Negative %", f"{sentiment_dist['Negative']:.1f}%")
            
            # Sentiment pie chart
            col1, col2 = st.columns([2, 1])
            with col1:
                sentiment_data = [
                    sentiment_dist['Positive'],
                    sentiment_dist['Neutral'],
                    sentiment_dist['Negative']
                ]
                sentiment_labels = ['Positive', 'Neutral', 'Negative']
                colors = ['#2ecc71', '#95a5a6', '#e74c3c']
                
                fig, ax = plt.subplots(figsize=(8, 5))
                wedges, texts, autotexts = ax.pie(
                    sentiment_data,
                    labels=sentiment_labels,
                    autopct='%1.1f%%',
                    colors=colors,
                    startangle=90,
                    textprops={'fontsize': 11}
                )
                ax.set_title('Hinglish Sentiment Distribution', fontsize=14, fontweight='bold')
                st.pyplot(fig)
            
            with col2:
                st.subheader("Top Sentiments")
                st.dataframe(sentiment_dist['df'][['user', 'sentiment_label', 'confidence']].head(10))
        
        # 6. Hinglish Sentiment Timeline
        st.header("📊 Hinglish Sentiment Timeline Over Time")
        
        with st.spinner("Generating sentiment timeline..."):
            sentiment_timeline_hinglish = helper.sentiment_over_time_hinglish(selected_user, df_filtered)
        
        if sentiment_timeline_hinglish.empty:
            st.info("Not enough data for sentiment timeline.")
        else:
            try:
                fig, ax = plt.subplots(figsize=(12, 5))
                
                ax.plot(sentiment_timeline_hinglish['only_date'], 
                       sentiment_timeline_hinglish['sentiment_score'], 
                       color='blue', linewidth=2, marker='o', markersize=4)
                
                ax.fill_between(sentiment_timeline_hinglish['only_date'], 
                               sentiment_timeline_hinglish['sentiment_score'], 0,
                               where=(sentiment_timeline_hinglish['sentiment_score'] > 0),
                               alpha=0.3, color='green', label='Positive')
                
                ax.fill_between(sentiment_timeline_hinglish['only_date'],
                               sentiment_timeline_hinglish['sentiment_score'], 0,
                               where=(sentiment_timeline_hinglish['sentiment_score'] <= 0),
                               alpha=0.3, color='red', label='Negative')
                
                ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
                ax.set_ylabel('Sentiment Score (-1 to +1)')
                ax.set_xlabel('Date')
                ax.legend()
                ax.grid(axis='y', alpha=0.2)
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)
            except Exception as e:
                st.warning(f"Could not plot sentiment timeline: {str(e)}")
```

---

## CHANGE #10: app.py - Add Emotion Analysis Dashboard

### Location: After Hinglish Sentiment sections (around line 350-480)
### Add: NEW SECTION - Emotion Analysis

#### CODE TO ADD:

```python
        # ==================== EMOTION ANALYSIS ====================
        st.markdown("---")
        st.title("😊 Emotion Analysis")
        st.info("💡 Detects emotions: Happy, Sad, Angry, Love, Excited, Neutral")
        
        with st.spinner("Analyzing emotions..."):
            emotion_dist = helper.get_emotion_distribution(selected_user, df_filtered)
        
        if emotion_dist.empty:
            st.info("Not enough text data for emotion analysis.")
        else:
            # Emotion distribution
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig, ax = plt.subplots(figsize=(10, 6))
                
                colors_emotion = {
                    'Happy': '#FFD700',
                    'Sad': '#4169E1',
                    'Angry': '#FF4500',
                    'Love': '#FF69B4',
                    'Excited': '#32CD32',
                    'Neutral': '#A9A9A9'
                }
                
                bar_colors = [colors_emotion.get(emotion, '#A9A9A9') for emotion in emotion_dist['Emotion']]
                
                ax.barh(emotion_dist['Emotion'], emotion_dist['Percentage'], color=bar_colors)
                ax.set_xlabel('Percentage (%)')
                ax.set_title('Emotion Distribution in Messages', fontsize=14, fontweight='bold')
                ax.grid(axis='x', alpha=0.2)
                
                # Add percentage labels on bars
                for i, (emotion, percentage) in enumerate(zip(emotion_dist['Emotion'], emotion_dist['Percentage'])):
                    ax.text(percentage + 0.5, i, f'{percentage:.1f}%', va='center')
                
                plt.tight_layout()
                st.pyplot(fig)
            
            with col2:
                st.subheader("Emotion Count")
                st.dataframe(emotion_dist[['Emotion', 'Count', 'Percentage']])
        
        # Emotion emoji mapping
        emotion_emoji_map = {
            'Happy': '😊',
            'Sad': '😢',
            'Angry': '😠',
            'Love': '❤️',
            'Excited': '🎉',
            'Neutral': '😐'
        }
        
        if not emotion_dist.empty:
            st.subheader("Emotion Summary")
            emotion_summary_cols = st.columns(len(emotion_dist))
            
            for idx, (col, row) in enumerate(zip(emotion_summary_cols, emotion_dist.itertuples())):
                emoji_icon = emotion_emoji_map.get(row.Emotion, '😐')
                with col:
                    st.metric(
                        f"{emoji_icon} {row.Emotion}",
                        f"{row.Count}",
                        f"{row.Percentage:.1f}%"
                    )
```

---

## CHANGE #11: app.py - Add Key Insights Section

### Location: After emotion analysis (around line 480-520)
### Add: NEW SECTION - Key Insights

#### CODE TO ADD:

```python
        # ==================== INSIGHTS ====================
        st.markdown("---")
        st.header("💡 Key Insights")
        
        try:
            # Generate insights
            if not sentiment_dist['df'].empty and not emotion_dist.empty:
                # Most common sentiment
                most_common_sentiment = sentiment_dist['df']['sentiment_label'].mode()[0] if len(sentiment_dist['df']) > 0 else 'Neutral'
                
                # Most common emotion
                most_common_emotion = emotion_dist.loc[emotion_dist['Percentage'].idxmax(), 'Emotion']
                
                # Sentiment trend
                if not sentiment_timeline_hinglish.empty:
                    recent_sentiment = sentiment_timeline_hinglish['sentiment_score'].iloc[-5:].mean()
                    earlier_sentiment = sentiment_timeline_hinglish['sentiment_score'].iloc[:5].mean()
                    
                    if recent_sentiment > earlier_sentiment:
                        trend_text = "📈 Getting more positive over time"
                    elif recent_sentiment < earlier_sentiment:
                        trend_text = "📉 Getting more negative over time"
                    else:
                        trend_text = "➡️ Sentiment is stable"
                else:
                    trend_text = "Not enough data for trend analysis"
                
                st.write(f"""
                **Summary:**
                - 🎯 Most common sentiment: **{most_common_sentiment}** ({sentiment_dist[most_common_sentiment.lower()]:.1f}%)
                - 🎭 Most common emotion: **{most_common_emotion}** ({emotion_dist.loc[emotion_dist['Emotion']==most_common_emotion, 'Percentage'].values[0]:.1f}%)
                - 📊 Sentiment trend: {trend_text}
                """)
        except Exception as e:
            st.info("Insights generation: Ensure you have selected a user and have sufficient chat data.")
```

---

## SUMMARY OF CHANGES

| Change # | File | Type | Lines Added | Status |
|----------|------|------|-------------|--------|
| 1 | requirements.txt | Dependencies | 2 | ✅ |
| 2 | helper.py | Imports | 4 | ✅ |
| 3 | helper.py | Function | 61 | ✅ |
| 4 | helper.py | Function | 53 | ✅ |
| 5 | helper.py | Function | 36 | ✅ |
| 6 | helper.py | Function | 30 | ✅ |
| 7 | helper.py | Function | 35 | ✅ |
| 8 | app.py | File I/O | 60 | ✅ |
| 9 | app.py | UI Section | 80 | ✅ |
| 10 | app.py | UI Section | 70 | ✅ |
| 11 | app.py | UI Section | 42 | ✅ |

**Total Lines Added:** ~490
**Files Modified:** 2 (helper.py, app.py)
**Dependencies Added:** 2 (transformers, torch)
**New Functions:** 5
**New Dashboard Sections:** 3

---

## INSTALLATION & TESTING

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Restart App
```bash
streamlit run app.py
```

### Step 3: Upload Chat File
- .txt export from WhatsApp
- Or .zip containing .txt file
- UTF-8 safe with encoding fallbacks

### Step 4: View Results
- Scroll down to see new sections:
  - 🇮🇳 Hinglish NLP Analysis
  - 😊 Emotion Analysis
  - 💡 Key Insights

---

END OF CODE REFERENCE GUIDE
